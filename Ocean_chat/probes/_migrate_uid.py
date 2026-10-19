# -*- coding: utf-8 -*-
"""一次性数据迁移：把旧 uid 的会话/记忆认领到 UID_PINNED 名下。

为什么必须有这个脚本（**不是**"顺手清一下 cookie 就好"）：
    cookie 是按 host 分域的 —— `localhost:8000` / `127.0.0.1:8000` / `192.168.x.x:8000`
    在浏览器眼里是**三个站点、三个 cookie jar**，所以同一个浏览器光换个地址栏写法
    就会拿到三个不同的 uid（实测 sessions.jsonl 里躺着 5 个）。
    代码那边已经钉死了 UID_PINNED（见 session.py），但**磁盘上的旧数据不会自己跟过来**：
    不迁的话，那 37 行会话 + 2 条记忆在网页上等于凭空消失，而且钉死之后**永远不可达**。

⚠️ 必须先停服务再跑。三条理由都追到了代码行：
    1. `MemoryStore.delete` → `_rewrite`（memory_store.py）把**内存里那一整份**写回文件 ——
       服务还开着的话，将来任何一次 delete 都会把迁移结果**整个回退掉**，而且没人会知道。
    2. `session._write` / `memory_store._write_line` 都是**纯追加**：
       跑着的进程下一轮就用**旧** uid 追一行，文件里立刻又多出一个 uid。
    3. 两个 store 的内存只在**启动时** replay —— 跑着的进程**永远看不到**迁移后的文件：
       `history("owner")` 什么都拿不到，而磁盘上明明有。
       改代码本来就要重启，所以顺序只能是：**停服务 → 迁移 → 改代码 → 起服务**。

跑法：
    ../venv/Scripts/python.exe -X utf8 _migrate_uid.py            # 预演（默认，一个字都不写）
    ../venv/Scripts/python.exe -X utf8 _migrate_uid.py --apply    # 真写（先自动备份）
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
from collections import Counter
from datetime import datetime
from pathlib import Path

# ★ 只 import 这两个：session.py 里住着 UID_PINNED（中间件和本脚本必须用**同一个**字符串，
#   各写一份就是等着漂移），而两个模块都**不加载模型、不连 Milvus** —— 所以这个脚本
#   可以在"网页还开着"的时候放心跑。
from core.memory_store import MemoryStore
from core.session import UID_PINNED, SessionStore

BASE = Path(__file__).resolve().parent.parent
LOG_DIR = BASE / "logs"
SESSIONS = LOG_DIR / "sessions.jsonl"
MEMORY = LOG_DIR / "memory.jsonl"

# ★ 只认领**我自己的**这两段（2026-10-13 跑 dry-run 时从文件里读出来的）：
#     53432ca9…  37 行 / 3 段   —— 现在这个身份
#     b73c34b5…   3 行 + 2 条记忆 —— 10-08 那个身份（memory.jsonl 里那两条"孤儿"就是它的）
#   剩下 3 个（9be1e906 / 5bd0f6e1 / 6329293c）是探针脚本打的测试残留，**原样留着、不删**。
#   ★ 钉死之后它们就**永远不可达**了 —— 这正是 dry-run 必须把它们单独列出来的原因：
#     看得见"哪几个身份从此进不来"，才不会过两天问"我那几条怎么没了"。
TARGETS = [
    "53432ca9b2c846328318cd007f364fdc",
    "b73c34b556ea4593841ef041d63b1b7c",
]

# ★ 明确写在代码里、用来"手别伸错"的清单：这两个文件一个字都不许动。
#   turns.jsonl 是**不带归属**的留档（它压根没有 uid 字段），app.log 是运行日志 ——
#   跟 uid 迁移这件事没有任何关系。
NEVER_TOUCH = ["turns.jsonl", "app.log"]


# ────────────────────────────────────────────────────────────────────────────
#  读 / 分类
# ────────────────────────────────────────────────────────────────────────────
def read_lines(path: Path) -> list:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return f.read().splitlines(keepends=True)


def uid_of(line: str):
    """取这一行的 uid；不是合法 JSON / 不是 dict / 没有 uid → None（当坏行处理）。"""
    try:
        ev = json.loads(line)
    except Exception:
        return None
    if not isinstance(ev, dict):
        return None
    return ev.get("uid")


def dist(lines: list) -> Counter:
    """按 uid 数行 —— dry-run 那两张表就是它出的。"""
    c = Counter()
    for line in lines:
        if not line.strip():
            continue
        c[uid_of(line) or "<坏行 / 没有 uid>"] += 1
    return c


def describe(line: str) -> str:
    """把一行说成人话，给 dry-run 逐行打印用（不然只能看见一串 uid，等于没打印）。

    ★ 正文里的换行**必须压掉**：一条消息的 content 本身就带 \n，不压的话一行日志会
      在终端上炸成好几行，那份"改了什么"的清单就没法一行一行核了。
    """
    try:
        ev = json.loads(line)
    except Exception:
        return "<坏行>"
    sid = str(ev.get("sid", ""))[:8]
    if "role" in ev:                                   # 会话里的一条消息
        txt = " ".join(str(ev.get("content", "")).split())[:36]
        return f"sid={sid}  {ev['role']:9s} 「{txt}」"
    if ev.get("event") == "new_session":
        return f"sid={sid}  开新会话"
    if "text" in ev:                                   # 记忆里的一条
        txt = " ".join(str(ev.get("text", "")).split())[:36]
        return f"id={ev.get('id', '')}  [{ev.get('kind', '')}] 「{txt}」"
    return f"sid={sid}"


# ────────────────────────────────────────────────────────────────────────────
#  改写（**只动 uid 那一处**）
# ────────────────────────────────────────────────────────────────────────────
def rewrite(lines: list, old_uid: str) -> list:
    """逐行只替换 uid 那一处，返回新行列表（**不落盘**）。

    ★ 为什么不用 `json.loads` 再 `json.dumps` 回去：那会重排键序、重排空格格式，
      diff 里全是噪声 —— 真正改了什么反而看不出来。而这个迁移的全部价值就在于
      "能一眼看清改了什么"。
    ★ 为什么返回值是列表、落盘是另一个函数：**先算完、再打印、最后才写**。
      但凡中间发现一行对不上（下面那个 check），就能保证"一个字都还没写"。
    """
    out = []
    for i, line in enumerate(lines, 1):
        if line.strip() and uid_of(line) == old_uid:
            new = line.replace(f'"uid": "{old_uid}"', f'"uid": "{UID_PINNED}"', 1)
            # ★ 替换没生效 = 这一行的写法跟预期不一样（多了空格 / uid 排在别的键后面…）。
            #   这时**必须**停下：否则我们会"报告迁移成功"，而文件里一个 uid 都没变，
            #   然后你按报告去验收，看到的是一堆查不出原因的怪现象。
            if new == line:
                print(f"  ✗ {REF.name}:{i} 的 'uid' 写法和预期不一样，替换没生效。")
                print(f"    原文：{line.strip()[:120]}")
                print("    本轮一个字都没写。请把这一行的原文发给我，不要自己动手改。")
                sys.exit(2)
            out.append(new)
        else:
            out.append(line)
    return out


def changed_records(lines: list, old_uid: str) -> list:
    return [(i, line) for i, line in enumerate(lines, 1)
            if line.strip() and uid_of(line) == old_uid]


# ────────────────────────────────────────────────────────────────────────────
#  模拟：用真 store 跑一遍迁移后的内容，拿到"迁移后到底有几段几条"
# ────────────────────────────────────────────────────────────────────────────
def simulate(sessions_text: str, memory_text: str) -> dict:
    """把迁移后的内容写进**临时目录**，用真的 SessionStore / MemoryStore replay 一遍。

    ★ 为什么不自己数行数：会话文件里一行 = 一条消息**或**一次"开新会话"事件，
      行数根本推不出"几段"。要靠真 replay 才敢说"迁移后应该是 3 段 37 条"。
    ★ 为什么在 dry-run 里也要跑：这个数就是**验收标准** —— 预演的时候就得看见它，
      否则"真写"就成了盲写。
    """
    tmp = Path(tempfile.mkdtemp(prefix="migrate_uid_"))
    (tmp / "sessions.jsonl").write_text(sessions_text, encoding="utf-8")
    (tmp / "memory.jsonl").write_text(memory_text, encoding="utf-8")
    ss = SessionStore(path=tmp / "sessions.jsonl")
    ms = MemoryStore(path=tmp / "memory.jsonl")
    segs = ss.list_sessions(UID_PINNED, limit=10000)
    return {
        "segments": len(segs),
        "msgs": sum(s["n_msgs"] for s in segs),
        "memories": len(ms.list(UID_PINNED)),
        "titles": [s["title"] for s in segs],
    }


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
REF = SESSIONS          # describe/rewrite 里打印用；每次处理一个文件前会改


def main() -> int:
    global REF
    apply = "--apply" in sys.argv
    force = "--force" in sys.argv

    # ── 先做两个"自伤检查"：配置错了就一个字都别写
    if not UID_PINNED:
        print("✗ session.UID_PINNED 是空的 —— 说明你现在要的是『每个访客一个身份』，")
        print("  那就没有『把所有数据认领到一个人名下』这回事。先想清楚再跑。")
        return 2
    if UID_PINNED in TARGETS:
        print(f"✗ UID_PINNED（{UID_PINNED}）就在旧 uid 列表里 —— 等于迁给自己。拒绝执行。")
        return 2

    print(f"目标身份 UID_PINNED = {UID_PINNED!r}")
    print(f"要认领的旧 uid：{'、'.join(u[:8] for u in TARGETS)}")
    print(f"绝不改动：{'、'.join(NEVER_TOUCH)}")
    print()

    files = [(SESSIONS, "会话"), (MEMORY, "记忆")]
    plans = {}                      # path -> {"lines", "new_lines", "changes", "text"}
    total_changes = 0

    for path, kind in files:
        REF = path
        lines = read_lines(path)
        before = dist(lines)
        new_lines = rewrite(lines, TARGETS[0])
        for old in TARGETS[1:]:
            new_lines = rewrite(new_lines, old)
        # 上面的 rewrite 是按"当前旧 uid"匹配的，所以第二次会在新行列表上找第二个旧 uid ——
        # 两个旧 uid 互不相同，顺序不影响结果。
        new_text = "".join(new_lines)

        changes = []
        for old in TARGETS:
            changes += [(old, i, line) for i, line in changed_records(lines, old)]
        changes.sort(key=lambda c: c[1])        # 按行号排 —— 两个旧 uid 的改动要混在一起看

        print("=" * 72)
        print(f"{kind}：{path.name}   总 {sum(before.values())} 行")
        for u, c in before.most_common():
            mark = "  ← 要认领" if u in TARGETS else ""
            print(f"    迁移前  {u}  {c} 行{mark}")
        print()
        if not changes:
            print("    （0 行需要改）")
        for old, i, line in changes:
            print(f"    第 {i:3d} 行  {describe(line)}   {old[:8]} → {UID_PINNED}")
        print()
        # 迁移后的分布表（**算出来的**，不是手写的）
        after = Counter()
        for line in new_lines:
            if line.strip():
                after[uid_of(line) or "<坏行 / 没有 uid>"] += 1
        for u, c in after.most_common():
            print(f"    迁移后  {u}  {c} 行")
        print()

        plans[path] = {"lines": lines, "new_text": new_text, "changes": changes,
                       "before": before, "after": after}
        total_changes += len(changes)

    # ── 幂等：一行都不用改 → 直接收工
    if total_changes == 0:
        print("0 行需要改，什么都没写。")
        return 0

    # ── 模拟：迁移后 owner 名下应该是什么样（这就是验收标准）
    sim = simulate(plans[SESSIONS]["new_text"], plans[MEMORY]["new_text"])
    print("=" * 72)
    print(f"迁移后 {UID_PINNED!r} 名下应该是：")
    print(f"    会话 {sim['segments']} 段 / {sim['msgs']} 条消息")
    for t in sim["titles"]:
        print(f"        · {t}")
    print(f"    记忆 {sim['memories']} 条")
    print()

    if not apply:
        print("★ 这是预演（dry-run）：上面这些**一个字都没写**。")
        print("  看一遍数字对不对 —— 对就加 --apply 重跑。")
        return 0

    # ── 真写
    if server_still_up() and not force:
        print("✗ 端口 8000 有人应 —— 服务很可能还开着（也可能是别的程序占了 8000）。")
        print("  开着跑的话：delete 会把迁移结果整个回退、跑着的进程还会用旧 uid 追新行、")
        print("  而且它的内存里永远看不到迁移后的数据。请先 Ctrl+C 停掉服务。")
        print("  （确认 8000 是别人占的，可以加 --force 跳过这一问。）")
        return 3

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for path, _ in files:
        if plans[path]["changes"]:
            bak = apply_file(path, plans[path]["new_text"], stamp)
            print(f"✓ 写了 {path.name}（备份：{bak.name}，{len(plans[path]['changes'])} 行）")
    print()

    # ── 自己验一遍：**从磁盘重读**，跟预期逐项对
    print("=" * 72)
    print("自检（从磁盘重读，不信内存里的东西）：")
    ok = True
    for path, kind in files:
        now_lines = read_lines(path)
        now = dist(now_lines)
        want = plans[path]["after"]
        if now != want:
            ok = False
            print(f"  ✗ {path.name} 的 uid 分布跟预期不一样")
            print(f"      预期 {dict(want)}")
            print(f"      实际 {dict(now)}")
        else:
            print(f"  ✓ {path.name} 共 {sum(now.values())} 行，分布跟预期一致")
        if len(now_lines) != len(plans[path]["lines"]):
            ok = False
            print(f"  ✗ {path.name} 的行数变了（{len(plans[path]['lines'])} → {len(now_lines)}）")
            print("     迁移只该改 uid，不该增删任何一行。请用备份还原：.bak-" + stamp)

    # 真实 replay 一次（这次读的是**真文件**，不是临时目录）
    ss = SessionStore()
    ms = MemoryStore()
    segs = ss.list_sessions(UID_PINNED, limit=10000)
    real = {"segments": len(segs), "msgs": sum(s["n_msgs"] for s in segs),
            "memories": len(ms.list(UID_PINNED))}
    print(f"  {UID_PINNED!r} 名下现在：{real['segments']} 段 / {real['msgs']} 条消息 / "
          f"{real['memories']} 条记忆")
    if real != {"segments": sim["segments"], "msgs": sim["msgs"], "memories": sim["memories"]}:
        ok = False
        print("  ✗ 跟预演时算出来的数对不上 —— 别急着起服务，先把上面两行发我。")

    if not ok:
        print()
        print("★ 出问题了：什么都别做，把完整输出发我。备份就在 logs/ 里，随时能还原。")
        return 1

    print()
    print("✓ 迁移完成。下一步：起服务 → 刷新页面，你那 3 段老会话 + 10-08 那一段都该在。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
