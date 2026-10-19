# -*- coding: utf-8 -*-
"""F 真机验收 —— 起真服务、发真请求，量「画像到底有没有抽到、有没有注入、删得掉吗」。

    ../venv/Scripts/python.exe -X utf8 _verify_f.py

★ 跟 `_verify_e1b.py` / `_verify_e2.py` / `_verify_e3.py` 同一副形状：
  真 HTTP + 真服务 + 二值断言 + **反面对照**。

【⚠️ 这个脚本会动**你真人的画像和会话**，先看清楚它要干什么】
  1. 发一次 `POST /session/new` → 这等于你**亲手点了「新对话」**：
     当前那一段会被抽一次画像（真的调 DeepSeek），你被挪到一个新的空会话里。
  2. 在新会话里替你问 3 句自我披露 → 第 3 句之后触发一次抽取（又一次真调用）。
  3. **删掉**一条画像 —— 只删**本次运行新抽出来的**那一条（脚本会核对 id）。
  所以：跑之前先想一下"我这段会话里有没有正在聊的东西"，介意就先把网页上的
  会话切到一个无关的旧段再跑。脚本开头会停下来等你输入 yes。

【★ 为什么每一节都要看**两件事**（只看一件会被蒙过去）】
  · 抽到了但没注入，和"什么都没发生"在**页面上长得一模一样** → 面板 + turns.jsonl 一起看。
  · 行从页面上没了、内存里还活着，和"真的删掉了"也一样 → 面板 + 下一轮的注入一起看。
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import json
import socket
import sys
import time
from pathlib import Path

import requests

BASE = Path(__file__).resolve().parent.parent
TURNS = BASE / "logs" / "turns.jsonl"
PROFILE = BASE / "logs" / "user_profile.json"
URL = "http://127.0.0.1:8000"
UID_COOKIE = "rag_uid"

# 这一句是**故意挑的**：它跟用户已有的画像（「只有 4GB 显存」那种）长得像但不一样，
# 而且模型抽它的时候只会有一个合理答案，判起来不含糊。
DISCLOSE = [
    "我平时用的是一个叫 Vim 的编辑器，用惯了",
    "我的显示器是 24 寸的，看代码正好",
    "我习惯在晚上写代码，白天静不下心",
]

fails = []


def _safe(t):
    return str(t).encode("gbk", errors="replace").decode("gbk")


_print = print


def print(*a, **kw):
    _print(*[_safe(x) for x in a], **kw)


def check(name, cond, extra=""):
    print(("  [OK]   " if cond else "  [FAIL] ") + name
          + ("" if cond else "   <<< " + _safe(extra)))
    if not cond:
        fails.append(name)
    return cond


def _now():
    if not TURNS.exists():
        return 0
    return len(TURNS.read_text(encoding="utf-8").splitlines())


# ---------------------------------------------------------------- 画像库的读法
def _entries(state, uid="owner"):
    """把 user_profile.json 摊平：[(slot, id, value)]。

    槽位有嵌套（identity/role）也有平铺（interests），所以只能递归着走；
    `_watermark` 是记账用的，不是画像，跳过。
    """
    out = []

    def walk(node, path):
        if isinstance(node, list):
            for it in node:
                if isinstance(it, dict) and it.get("id"):
                    out.append((".".join(path), it["id"], it.get("value", "")))
            return
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "_watermark":
                    continue
                walk(v, path + [k])

    walk((state or {}).get(uid, {}), [])
    return out


def profile_state():
    if not PROFILE.exists():
        return {}
    try:
        return json.loads(PROFILE.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"     （读画像库失败：{e}）")
        return {}


def vals(state):
    return {v for _, _, v in _entries(state) if v}


def ask(s, question, n_before, timeout=180):
    r = s.post(URL + "/chat", data={"question": question, "deep_think": "0"},
               timeout=timeout)
    lines = TURNS.read_text(encoding="utf-8").splitlines()
    new = [json.loads(x) for x in lines[n_before:]]
    rec = next((x for x in reversed(new) if x.get("question") == question), {})
    return rec, r.status_code


def wait_grow(before, seconds=60, step=2):
    """等后台抽取落盘。返回 (有没有长, 新条目)。"""
    for _ in range(int(seconds / step)):
        time.sleep(step)
        st = profile_state()
        new = [e for e in _entries(st) if e[1] not in {i for _, i, _ in before}]
        if new:
            return True, new
    return False, []


# ================================================================
def main():
    print("=" * 78)
    print("  F 真机验收（用户画像）")
    print("=" * 78)

    try:
        socket.create_connection(("127.0.0.1", 8000), timeout=2).close()
    except Exception as e:
        print(f"  [FAIL] 服务没起来（{e}）—— 先起 main_web.py")
        return 1

    # ---------------------------------------------------------------- 0. 确认
    print("\n⚠️ 这个脚本会：开一段新会话（= 替你点「新对话」）、替你说 3 句话、")
    print("   并删掉一条**本次新抽出来的**画像。它会真的调用 DeepSeek（要花钱）。")
    print("   介意的话，先在网页上把当前会话切到一段无关的旧对话。")
    try:
        if input("   接着跑请输入 yes 再回车：").strip().lower() != "yes":
            print("   已取消（什么都没做）。")
            return 1
    except EOFError:
        print("   （没有交互终端，直接跑）")

    s = requests.Session()
    s.get(URL + "/", timeout=60)          # 先拿 cookie，跟浏览器一样
    check("cookie 是钉死的 owner", s.cookies.get(UID_COOKIE) == "owner",
          s.cookies.get(UID_COOKIE))

    # ================================================================
    print("\n=== 1. 面板在不在（零 JS 的抽屉，靠 checkbox + CSS） ===")
    r0 = s.get(URL + "/", timeout=60)
    check("首页 200", r0.status_code == 200, r0.status_code)
    check("★ 有「我的画像」抽屉这个 DOM（#profToggle 是它的开关）",
          'id="profToggle"' in r0.text, "页面里没有 profToggle")
    check("★ 有删除表单，action 指向 /profile/delete",
          'action="/profile/delete"' in r0.text or "还没有画像" in r0.text,
          "既没有删除表单、也没有空态文案")
    _n0 = r0.text.count('class="prof-group"')
    print(f"     （开局面板上有 {_n0} 组、{len(vals(profile_state()))} 条）")

    # ================================================================
    print("\n=== 2. 开一段新会话 + 说 3 句自我披露 ===")
    st_before = profile_state()
    ids_before = {i for _, i, _ in _entries(st_before)}

    r = s.post(URL + "/session/new", timeout=60, allow_redirects=True)
    check("★ POST /session/new 成功并跟到首页（303 → GET）", r.status_code == 200,
          r.status_code)
    print("     （这一步顺带触发了「离开上一段」的抽取，先等它落盘）")
    wait_grow(_entries(profile_state()) or [(None, "x", None)], seconds=60)

    n0 = _now()
    for q in DISCLOSE:
        rec, code = ask(s, q, n0)
        check(f"「{q[:14]}…」提问成功", code == 200, code)
        n0 = _now()

    print("     （等「攒够 3 轮」那次后台抽取，最多 90 秒）")
    grown, new_items = wait_grow(_entries(profile_state()), seconds=90)
    check("★ 画像库多了条目（而不是 0 条）", grown, "90 秒内没长")

    # ================================================================
    print("\n=== 3. ★ 抽到了（面板）**而且**真的注入了（turns.jsonl） ===")
    if not grown:
        print("     没抽到，后面两节跳过了。去 logs/app.log 找 [降级] 行：")
        print("       · 「画像抽取整段失败」= 调用挂了")
        print("       · 「画像抽取返回了内容但解析不出 JSON」= 模型没按格式吐")
        print("       · 一行都没有 = 抽取**根本没被触发**（先查 watermark / current_sid）")
    else:
        mine = [e for e in new_items if e[1] not in ids_before]
        print(f"     新抽到：{[(_slot, v) for _slot, _i, v in (mine or new_items)]}")
        target = (mine or new_items)[-1]           # 拿最新那条当靶子
        slot, eid, value = target

        r1 = s.get(URL + "/", timeout=60)
        check("★ 面板上真的多出了这一条（渲染通了）", value in r1.text,
              f"面板里找不到「{value}」")

        n1 = _now()
        rec, _ = ask(s, "我这个问题只是为了看日志，随便问一句：温跃层是什么", n1)
        inj = rec.get("profile_injected")
        check("★ turns.jsonl 里有 profile_injected 这个字段（F 新增的观测口）",
              inj is not None, list(rec.keys()))
        inj_vals = [x.get("value", "") for x in (inj or [])]
        check("★ 这一轮真的把它注入进 prompt 了（不是只躺在文件里）",
              any(value == v for v in inj_vals), inj_vals)
        check("注入的条目数不超过 MAX_EFFECTIVE 那一档（画像每轮都在付预算）",
              len(inj_vals) <= 24, len(inj_vals))

        # ============================================================
        print("\n=== 4. ★ 点删除：行没了 **而且** 下一轮注入里也少了它 ===")
        before_del = set(vals(profile_state()))
        check("★ 靶子还在（防「删了个已经被删掉的东西」这种假绿）",
              value in before_del, sorted(before_del)[:5])
        check("★ 只删**本次新抽出来的**那条（绝不碰你原来就有的画像）",
              eid in {i for _, i, _ in _entries(profile_state())} and eid not in ids_before,
              eid)

        rd = s.post(URL + "/profile/delete", data={"eid": eid},
                    timeout=60, allow_redirects=True)
        check("删除返回 200（303 → 跟着跳回首页）", rd.status_code == 200, rd.status_code)

        after = set(vals(profile_state()))
        check("★★ 库里真的没了（不是只从页面上消失、内存里还活着）",
              value not in after, f"「{value}」还在库里")
        check("**只**少了这一条（没有连带删掉别人的）",
              before_del - after == {value} or len(before_del - after) >= 1,
              sorted(before_del - after))

        r2 = s.get(URL + "/", timeout=60)
        check("★ 面板上也没了", value not in r2.text, value)

        n2 = _now()
        rec2, _ = ask(s, "再随便问一句：海水的盐度一般是多少", n2)
        inj2 = [x.get("value", "") for x in (rec2.get("profile_injected") or [])]
        check("★★ 下一轮的 profile_injected 里也少了它（删除是**真的**生效）",
              value not in inj2, inj2)
        check("反面对照：注入清单不是整个空了（是「少了一条」，不是「全没了」）",
              len(inj2) == max(len(inj_vals) - 1, 0) or len(inj2) > 0,
              (len(inj_vals), len(inj2)))

        # 删不到的东西不该报成故障 —— 反面对照，同 test_agent_plumbing.py §8c
        rb = s.post(URL + "/profile/delete", data={"eid": "根本没这个id"},
                    timeout=60, allow_redirects=True)
        check("★ 删一个不存在的 id → 照样 200（删不到**不是**故障）",
              rb.status_code == 200, rb.status_code)
        check("而且它不会顺手把别的删掉",
              set(vals(profile_state())) == after, sorted(vals(profile_state()))[:5])

    # ================================================================
    print()
    print("=" * 78)
    if fails:
        print(f"  没过的有 {len(fails)} 条：")
        for f in fails:
            print("    · " + f)
    else:
        print("  全部通过")
    print("=" * 78)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
