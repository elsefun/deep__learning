# -*- coding: utf-8 -*-
"""一次性数据清理：把 logs/memory.jsonl 里**已经存在的**逐字重复删掉。

为什么要有它（去重代码上线了，为什么还要一个脚本）：
    `memory_store.append` 里那道去重只管**新写入**，管不了**存量**。
    E3 真机验收跑了第二遍，于是库里躺了两条一模一样的
    「用户的电脑只有 4GB 显存」（第 3 行和第 5 行）。**去重上线不会把它们去掉** ——
    代码是往后管的，文件里那两条得单独清一次。

为什么非清不可（不是"文件难看"）：
    `RECALL_TOP_N = 3`。两条一样的记忆会**同时被注入**，一口吃掉 3 个记忆槽里的 2 个
    —— 重复是**直接挤掉别的记忆**的。

⚠️ 必须先停服务再跑。理由跟 _migrate_uid.py 一样：跑着的进程内存里还是旧的 6 条，
   不重启的话它照样把重复召回出来。顺序：**停服务 → --apply → 起服务**。

⚠️ 判据用的是 `memory_store.norm_key` —— **不许在这再写一份**。
   这个脚本唯一的判断题就是"两句话算不算同一条"，两处各写一份就是两个真相。

跑法：
    ../venv/Scripts/python.exe -X utf8 _dedup_memory.py            # 预演（默认，一个字都不写）
    ../venv/Scripts/python.exe -X utf8 _dedup_memory.py --apply    # 真写（先自动备份）
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import json
import os
import shutil
import socket
import sys
import tempfile
from collections import Counter, OrderedDict
from datetime import datetime
from pathlib import Path

# ★ norm_key 从 memory_store 来（那个模块不加载模型、不连 Milvus），**不在这里重写**
from core.memory_store import MemoryStore, norm_key

BASE = Path(__file__).resolve().parent.parent
LOG_DIR = BASE / "logs"
MEMORY = LOG_DIR / "memory.jsonl"

# ★ 明确写在代码里、用来"手别伸错"的清单
NEVER_TOUCH = ["sessions.jsonl", "turns.jsonl", "app.log"]


# ────────────────────────────────────────────────────────────────────────────
#  读 / 找重复
# ────────────────────────────────────────────────────────────────────────────
def read_lines(path: Path) -> list:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return f.read().splitlines(keepends=True)


def parse(line: str):
    """一行 → dict；坏行返回 None（**不删坏行** —— 这个脚本只删"确认重复的"）。"""
    if not line.strip():
        return None
    try:
        ev = json.loads(line)
    except Exception:
        return None
    if not isinstance(ev, dict) or "text" not in ev:
        return None
    return ev


def dup_groups(lines: list, keyfn) -> "OrderedDict":
    """按 (uid, key) 分组 → {键: [(行号, 记录), ...]}，**只留超过一条的组**。

    ★ 键里必须带 uid：不同人的同样一句话是**两件事**（E3 的归属隔离是硬要求），
      少了 uid 这个分量，去重就会跨人删数据。
    """
    buckets = OrderedDict()
    for i, line in enumerate(lines, 1):
        ev = parse(line)
        if ev is None:
            continue
        buckets.setdefault((ev.get("uid"), keyfn(ev.get("text"))), []).append((i, ev))
    return OrderedDict((k, v) for k, v in buckets.items() if len(v) > 1)


def plan_drops(lines: list) -> tuple:
    """算出"删哪些行" + 那张对照表用的额外数字。返回 (要删的行号集合, 分组, strip 组)。

    ★ **first wins**：一组里留**文件里最靠前**的那条，删后面的。跟 append 的取舍一致
      （先记下来的那条已经是"最先的事实"），而且这个规则是纯粹的"文件顺序"，
      不掺时间戳解析之类会出错的东西。
    """
    groups = dup_groups(lines, norm_key)
    drops = set()
    for rows in groups.values():
        for i, _ev in rows[1:]:
            drops.add(i)
    # 对照：只用 strip() 当键会删几条 —— 两个数**不一样**就说明归一化确实多抓到了东西，
    # 那时要能把"多抓到的是哪几对"摆出来给人看（宁可漏，不可错的最后一道人工闸）。
    strip_groups = dup_groups(lines, lambda t: (t or "").strip())
    strip_drops = set()
    for rows in strip_groups.values():
        for i, _ev in rows[1:]:
            strip_drops.add(i)
    return drops, groups, strip_groups, strip_drops


def describe(ev: dict) -> str:
    txt = " ".join(str(ev.get("text", "")).split())[:44]
    return f"id={ev.get('id', '?'):12s} [{ev.get('kind', '')}] 「{txt}」"


# ────────────────────────────────────────────────────────────────────────────
#  落盘
# ────────────────────────────────────────────────────────────────────────────
def apply_file(path: Path, text: str, stamp: str) -> Path:
    """先备份、再原子写。备份失败就抛出去 —— **什么都不写**。"""
    bak = path.with_name(f"{path.name}.bak-{stamp}")
    shutil.copy2(path, bak)             # ★ 放在最前面：它失败时下面一行都不会执行
    tmp = path.with_name(f"{path.name}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.replace(tmp, path)               # 同 _rewrite 的原子写法：要么旧的全量、要么新的全量
    return bak


def server_still_up(port: int = 8000) -> bool:
    """8000 端口有人应 → 服务可能还开着。只是**提醒**，不是判据（别的程序也可能占 8000）。"""
    s = socket.socket()
    s.settimeout(0.3)
    try:
        s.connect(("127.0.0.1", port))
        return True
    except Exception:
        return False
    finally:
        s.close()


# ────────────────────────────────────────────────────────────────────────────
#  主流程
# ────────────────────────────────────────────────────────────────────────────
def main() -> int:
    apply = "--apply" in sys.argv
    force = "--force" in sys.argv

    print(f"目标：{MEMORY.name}（预估：6 行里有 1 组逐字重复 → 删完 5 行）")
    print(f"绝不改动：{'、'.join(NEVER_TOUCH)}")
    print()

    lines = read_lines(MEMORY)
    if not lines:
        print(f"0 行可处理（{MEMORY.name} 不存在或为空），什么都没写。")
        return 0

    drops, groups, strip_groups, strip_drops = plan_drops(lines)

    # ── 分布表
    uidc = Counter()
    for line in lines:
        ev = parse(line)
        uidc[(ev or {}).get("uid") or "<坏行 / 没有 uid>"] += 1

    print("=" * 72)
    print(f"{MEMORY.name}   总 {len(lines)} 行")
    for u, c in uidc.most_common():
        print(f"    {u}   {c} 行")
    print()

    # ── 重复组
    if not groups:
        print("    （0 组重复）")
    for (uid, key), rows in groups.items():
        print(f"    uid={uid}  归一化后 = 「{key[:40]}」  {len(rows)} 条")
        for n, (i, ev) in enumerate(rows):
            mark = "留下" if n == 0 else "✗ 删"
            print(f"        第 {i:3d} 行  {mark}  {describe(ev)}")
        print()

    # ── 对照：归一化有没有过头（这是给"宁可漏不可错"留的人工闸）
    print("=" * 72)
    print("  对照：换不同的比较键，分别会删几行")
    print(f"    只用 .strip()（最保守）        删 {len(strip_drops)} 行")
    print(f"    用 norm_key（折空白 + 小写）   删 {len(drops)} 行")
    only_norm = drops - strip_drops
    if only_norm:
        print()
        print(f"  ⚠️ 归一化**多删了 {len(only_norm)} 行** —— 逐条看一眼，确认它们真是同一句话：")
        for (uid, key), rows in groups.items():
            hit = [(i, ev) for i, ev in rows if i in only_norm]
            if not hit:
                continue
            print(f"    uid={uid}  归一键 = 「{key[:44]}」")
            for i, ev in rows:
                print(f"        第 {i:3d} 行  「{' '.join(str(ev.get('text', '')).split())[:44]}」")
            print()
        print("  ★ 这里要是看到**两件不同的事**被并成一组，就停下别 apply —— 把上面这行发我。")
    else:
        print("\n    （两个数一样 → 归一化没有多删任何东西，只抹掉了写法差异）")
    print()
    print(f"  ⇒ 要删 {len(drops)} 行，删完剩 {len(lines) - len(drops)} 行")

    # ── 幂等：没得删就直接收工
    if not drops:
        print("0 行需要删，什么都没写。")
        return 0

    # ── 拼出新的文件内容（**先算完再打印再写**）
    new_text = "".join(line for i, line in enumerate(lines, 1) if i not in drops)

    # ── 模拟：拿临时目录里的新内容真 replay 一遍（数行数推不出 store 里的样子）
    tmp = Path(tempfile.mkdtemp(prefix="dedup_memory_"))
    (tmp / "memory.jsonl").write_text(new_text, encoding="utf-8")
    sim_n = len(MemoryStore(path=tmp / "memory.jsonl").list())
    print("=" * 72)
    print(f"删完之后真 replay 一遍，应该是 {sim_n} 条")
    print()

    if not apply:
        print("★ 这是预演（dry-run）：上面这些**一个字都没写**。")
        print("  看一遍对不对 —— 对就加 --apply 重跑。")
        return 0

    # ── 真写
    if server_still_up() and not force:
        print("✗ 端口 8000 有人应 —— 服务很可能还开着（也可能是别的程序占了 8000）。")
        print("  开着跑的话：它的内存里还是旧的条数，照样会把重复召回出来，等于白清。")
        print("  请先 Ctrl+C 停掉服务。（确认 8000 是别人占的，可以加 --force 跳过这一问。）")
        return 3

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    bak = apply_file(MEMORY, new_text, stamp)
    print(f"✓ 写了 {MEMORY.name}（备份：{bak.name}，删了 {len(drops)} 行）")
    print()

    # ── 自己验一遍：**从磁盘重读**
    print("=" * 72)
    print("自检（从磁盘重读，不信内存里的东西）：")
    ok = True
    now_lines = read_lines(MEMORY)
    if len(now_lines) != len(lines) - len(drops):
        ok = False
        print(f"  ✗ 行数不对：预期 {len(lines) - len(drops)}，实际 {len(now_lines)}")
    else:
        print(f"  ✓ 行数 {len(lines)} → {len(now_lines)}，跟预期一致")
    real_n = len(MemoryStore().list())          # 读的是**真文件**
    if real_n != sim_n:
        ok = False
        print(f"  ✗ replay 出来 {real_n} 条，预演时算的是 {sim_n} 条")
    else:
        print(f"  ✓ replay 出来 {real_n} 条，跟预演一致")
    left = plan_drops(now_lines)[0]
    if left:
        ok = False
        print(f"  ✗ 还剩 {len(left)} 行是重复的（没删干净）")
    else:
        print("  ✓ 现在库里没有任何逐字重复（再跑一次本脚本会打印 0 行）")

    if not ok:
        print()
        print("★ 出问题了：什么都别做，把完整输出发我。备份就在 logs/ 里，随时能还原。")
        return 1

    print()
    print("✓ 清理完成。下一步：起服务（带 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
