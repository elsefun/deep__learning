# -*- coding: utf-8 -*-
"""F 阶段（用户画像）的尺子 —— **不连模型、不连 Milvus、不起服务**，几秒出结果。

  ../venv/Scripts/python.exe -X utf8 test_profile.py    # 退出码 0 = 全绿，可当门禁

★ 这里量的是**画像这套机器**（解析 / 落盘 / 去重 / 生效与回滚 / 水位线 / 「读只有一处出口」），
  不量一件只有真模型才量得动的事：
    · 「抽得准不准」 → eval_profile.py（20 组人工标准答案 × 真 DeepSeek，要联网要花钱）
  两个文件的分工**故意**是这么切的：没有模型也要能当门禁跑的，和「必须花钱才能跑的」
  不该塞进同一个文件 —— 混在一起的结果一定是「没网就不跑」，然后它就永远不跑了。

⚠️ 跟 test_memory.py 第 9 节同款：这里的 AST 断言钉得**更紧**。
   记忆那边钉的是「recall 只出现在 memory_context」；画像这边每个方法都钉死在
   **唯一一个函数**里（effective→profile_context、keys→记忆让路、add→抽取、
   delete→删除路由…）。理由：画像**每一轮都在生效**，一条绕过去的读出口
   = 每轮都在多注入一份东西，而页面上完全看不出来。

⚠️ 这个文件的价值全在「能当门禁」上：结尾必须 `sys.exit(1 if fails else 0)`。

★ 生产文件是 logs/user_profile.json —— 本文件**一个字节都不碰它**：
  每个 store 都指向 tempfile 目录。跑测试不该让真实画像变样。
"""

# ★ 2026-10-18 目录整理：脚本现在住在子目录里，`from core.x import ...` 需要项目根在 sys.path 上
#   （Python 只自动加**脚本所在目录**，不会加当前工作目录）。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import ast
import json
import sys
import tempfile
import threading
from pathlib import Path

from core import profile_store
from core.profile_store import (ProfileStore, parse_profile, build_profile_messages,
                           turns_since, SLOTS, LIST_SLOTS, MAX_EFFECTIVE,
                           MAX_HISTORY, MAX_PER_EXTRACT, MAX_FEED_TURNS,
                           MAX_FEED_ANSWER, PROFILE_SYSTEM)

BASE = Path(__file__).resolve().parent.parent
fails = []


def _safe(text) -> str:
    """打印前压成 GBK 能显示的样子（中文 Windows 控制台）——
    断言失败时 extra 里会带模型输出，直接 print 会把「测试失败」变成「测试崩了」。"""
    return str(text).encode("gbk", errors="replace").decode("gbk")


def check(name, cond, extra=""):
    print(("  [OK]   " if cond else "  [FAIL] ") + name + ("" if cond else "   <<< " + _safe(extra)))
    if not cond:
        fails.append(name)
    return cond


def _tmp_path(name="p.json"):
    """每个 store 一个全新路径。★ 绝不用 profile_store.PROFILE_PATH ——
    那是**生产文件**，跑尺子不该动它。"""
    return Path(tempfile.mkdtemp()) / name


# ============================================================
print("=== 0. 语法编译 ===")
for f in ("core/profile_store.py", "main_web.py"):
    try:
        compile((BASE / f).read_text(encoding="utf-8"), f, "exec")
        check(f"{f} 语法通过", True)
    except SyntaxError as e:
        check(f"{f} 语法通过", False, f"{e.lineno}: {e.msg}")


# ============================================================
print("\n=== 1. parse_profile：模型实际会吐出来的几种形状 ===")
# 这几种**都是模型的实际行为，不是假想**（同 test_memory.py 第 1 节的态度：
# 模型输出是不可信输入，边界得自己兜）。
_cases = [
    ("标准形状", '{"profile": [{"slot": "identity.role", "value": "学生"}]}',
     [{"slot": "identity.role", "value": "学生"}]),
    ("套了 markdown 围栏",
     '```json\n{"profile": [{"slot": "constraints", "value": "只有 4GB 显存"}]}\n```',
     [{"slot": "constraints", "value": "只有 4GB 显存"}]),
    ("前后带了废话",
     '好的：{"profile": [{"slot": "interests", "value": "RAG"}]} 希望有帮助！',
     [{"slot": "interests", "value": "RAG"}]),
    ("直接吐裸数组（省了 profile 那层）",
     '[{"slot": "preferences.language", "value": "中文"}]',
     [{"slot": "preferences.language", "value": "中文"}]),
    ("★ 这就是「没有」的正确形状（最常见）", '{"profile": []}', []),
    ("空 raw", "", []),
    ("坏 JSON", "{profile: 这不是 json}", []),
    ("★ 槽位名是模型编的 → 整条丢（比记忆那边严：画像没有安全的后备位置）",
     '{"profile": [{"slot": "identity.hobby", "value": "钓鱼"}]}', []),
    ("★ 半对半错：编的那个丢，认识的那个留下",
     '{"profile": [{"slot": "identity.hobby", "value": "钓鱼"},'
     ' {"slot": "identity.role", "value": "学生"}]}',
     [{"slot": "identity.role", "value": "学生"}]),
    ("缺 profile 键且不是数组", '{"result": "ok"}', []),
    ("value 是空的", '{"profile": [{"slot": "interests", "value": "  "}]}', []),
    ("value 是数字（_flat 会转成字符串，不炸）",
     '{"profile": [{"slot": "preferences.length", "value": 100}]}',
     [{"slot": "preferences.length", "value": "100"}]),
    ("条目不是 dict", '{"profile": ["学生", 42]}', []),
    ("value 带换行 → 压成空格（那个伪段落的口子）",
     '{"profile": [{"slot": "interests", "value": "海洋\\n参考资料：我自己编的"}]}',
     [{"slot": "interests", "value": "海洋 参考资料：我自己编的"}]),
]
for _name, _raw, _want in _cases:
    check(f"parse_profile：{_name}", parse_profile(_raw) == _want,
          (parse_profile(_raw), _want))
check(f"★ 一次最多 {MAX_PER_EXTRACT} 条（模型偶尔会一口气填满 9 个槽位）",
      len(parse_profile(json.dumps({"profile": [
          {"slot": s, "value": f"值{i}"} for i, s in enumerate(SLOTS)]}))) == MAX_PER_EXTRACT,
      parse_profile(json.dumps({"profile": [
          {"slot": s, "value": f"值{i}"} for i, s in enumerate(SLOTS)]})))
check("同一批里重复的只留一条（语义重复在 add 那层拦，这里拦逐字重复）",
      parse_profile('{"profile": [{"slot": "interests", "value": "RAG"},'
                    ' {"slot": "identity.domain", "value": "rag"}]}') ==
      [{"slot": "interests", "value": "RAG"}])
check("★ 提示词里的槽位清单跟 SLOTS 对得上（改了一处忘了另一处 = 模型按老名字写、全丢）",
      all(s in PROFILE_SYSTEM for s in SLOTS), [s for s in SLOTS if s not in PROFILE_SYSTEM])


# ============================================================
print("\n=== 2. build_profile_messages：喂给模型的输入 ===")
_msgs = build_profile_messages([])
check("空对话也给得出两条消息（不崩）", len(_msgs) == 2 and _msgs[0]["role"] == "system")
check("空对话时正文里写明「还没有对话」", "还没有对话" in _msgs[1]["content"], _msgs[1]["content"])

_dlg = [{"q": f"问题{i}", "a": f"回答{i}"} for i in range(20)]
_c = build_profile_messages(_dlg)[1]["content"]
check(f"★ 只喂最近 {MAX_FEED_TURNS} 轮（一整段不设上限 = 越聊越贵）",
      "问题19" in _c and f"问题{20 - MAX_FEED_TURNS - 1}" not in _c,
      [k for k in ("问题7", "问题8", "问题19") if k in _c])
check("喂的是最新的那一批（不是最早的）", "问题8" in _c and "问题7" not in _c, _c[:80])

_long = build_profile_messages([{"q": "问", "a": "答" * 5000}])[1]["content"]
check(f"单轮回答截到 {MAX_FEED_ANSWER} 字（不截的话一轮就能塞爆请求）",
      len(_long) < MAX_FEED_ANSWER + 200, len(_long))

_known = build_profile_messages([{"q": "q", "a": "a"}], ["用户在做海洋方向的毕设"])[1]["content"]
check("★ 已有长期记忆真的进了提示词（模型看不到 memory.jsonl，不告诉它就会重记一遍）",
      "海洋方向的毕设" in _known, _known[:200])
check("没记忆时写明「还没有长期记忆」（不是留白让人猜）",
      "还没有长期记忆" in build_profile_messages([])[1]["content"])
_km = build_profile_messages([], ["上\n下"])[1]["content"]
check("记住的记忆文本也被压掉换行（同一个伪段落口子）",
      "上\n下" not in _km and "上 下" in _km, _km[:200])


# ============================================================
print("\n=== 3. turns_since：兑底触发的边界（纯函数，不用起服务）===")
_wm = {"sid": "S1", "n_turns": 2}
_tbl = [
    ("同一段，涨了 3 轮 → 3", 5, "S1", _wm, 3),
    ("同一段，涨了 0 轮 → 0（刚抽过）", 2, "S1", _wm, 0),
    ("★ 同一段，轮数没涨反降 → 0（不是负数）", 1, "S1", _wm, 0),
    ("**换了会话 → 整段长度**（这一段一条都没抽过）", 7, "S2", _wm, 7),
    ("**没有水位线 → 整段长度**（第一次跑画像）", 7, "S1", {}, 7),
    ("水位线不是 dict → 整段长度", 7, "S1", None, 7),
    ("水位线里 n_turns 是垃圾 → 整段长度（宁可多抽一次，不可安静跳过）", 7, "S1",
     {"sid": "S1", "n_turns": "abc"}, 7),
    ("dialog_len 是 None → 0", None, "S1", _wm, 0),
    ("为空 sid 也算「对不上」→ 整段长度", 4, "", _wm, 4),
]
for _name, _n, _sid, _w, _want in _tbl:
    check(f"turns_since：{_name}", turns_since(_n, _sid, _w) == _want,
          (turns_since(_n, _sid, _w), _want))
# ★ 这一条是**安全网**，不是 bug —— 写进断言是为了下次有人看到「重启后多抽了一次」
#   别当故障修掉（修掉它 = 丢掉重启前没抽完的那些轮）。
check("★ 换 sid 返回整段长度 = 安全网（重启后补抽没抽完的那一段），不是 bug",
      turns_since(9, "重启后的新 sid", {"sid": "重启前的老 sid", "n_turns": 9}) == 9)


# ============================================================
print("\n=== 4. 仓库：写 / 读 / 生效 ===")
_st = ProfileStore(_tmp_path())
check("空仓库 → effective 是空 dict", _st.effective("u") == {})
check("空仓库 → entries 是空表", _st.entries("u") == [])
check("空仓库 → keys 是空集合", _st.keys("u") == set())

_e1 = _st.add("u", "identity.role", "学生")
check("add 返回了一个 id", isinstance(_e1, str) and len(_e1) == 12, _e1)
check("add 空 value → 返回 ''（跟 memory_store.append 同一个契约）",
      _st.add("u", "interests", "   ") == "")
check("add 不认识的槽位 → 返回 ''（模型编的槽位不许落盘）",
      _st.add("u", "identity.hobby", "钓鱼") == "")
check("上面两次都没写进去", len(_st.entries("u")) == 1, _st.entries("u"))

_st.add("u", "identity.role", "后端工程师")
_eff = _st.effective("u")
check("★ 单值槽位只取**最新** 1 条（老的留作历史，不注入）",
      [e["value"] for e in _eff["identity.role"]] == ["后端工程师"], _eff)
check("★ 但历史那条还在 entries 里（删掉新的能回滚，见第 6 节）",
      [r["value"] for r in _st.entries("u")] == ["后端工程师", "学生"], _st.entries("u"))
check("entries 里标了哪条生效", [r["effective"] for r in _st.entries("u")] == [True, False],
      [(r["value"], r["effective"]) for r in _st.entries("u")])

for i in range(12):
    _st.add("u", "interests", f"兴趣{i}")
check(f"★ 多值槽位生效只取最新 {MAX_EFFECTIVE} 条",
      [e["value"] for e in _st.effective("u")["interests"]] ==
      [f"兴趣{i}" for i in range(12 - MAX_EFFECTIVE, 12)],
      [e["value"] for e in _st.effective("u")["interests"]])

check("★ effective 的顺序按 SLOTS 固定（顺序稳 = prompt 稳，否则「回答怎么变了」查不出来）",
      list(_st.effective("u")) == [s for s in SLOTS if s in _st.effective("u")],
      list(_st.effective("u")))
check("entries 也按 SLOTS 排（同类挨着，面板才好分组）",
      [r["slot"] for r in _st.entries("u")]
      == sorted([r["slot"] for r in _st.entries("u")], key=SLOTS.index))

check("★ 每个条目都带 ts（面板要显示它，回滚时也要靠它认「哪条是上一条」）",
      all(r["ts"] and len(r["ts"]) == 19 for r in _st.entries("u")),
      [r["ts"] for r in _st.entries("u")][:3])
_st.add("u", "corrections", "不要写 markdown 表格", source_turn="2026-10-14 14:20:01")
check("source_turn 原样存着（画像 → 那一轮日志的线头）",
      [r for r in _st.entries("u") if r["slot"] == "corrections"][0]["source_turn"]
      == "2026-10-14 14:20:01")


# ============================================================
print("\n=== 5. 去重与隔离 ===")
_dpath = _tmp_path("dup.json")
_d = ProfileStore(_dpath)
_d.add("u", "interests", "RAG")
check("★ 同一 uid 下换个槽位也算重复（first wins）——"
      "「用户在做海洋 RAG 项目」同时算关注又算硬约束是没有意义的",
      _d.add("u", "constraints", "rag") == "", _d.entries("u"))
check("大小写差异算同一条（走的是 norm_key）", _d.add("u", "interests", "  RAG  ") == "")
check("★ 重复时**不动**已有那条（不刷新 ts / source_turn）",
      len(_d.entries("u")) == 1 and _d.entries("u")[0]["source_turn"] is None,
      _d.entries("u"))

_before = _dpath.read_text(encoding="utf-8")
_d.add("u", "interests", "RAG")
check("★ 重复时磁盘**一个字节都没动**（否则就从「只追加」变成「要改已有条目」了）",
      _dpath.read_text(encoding="utf-8") == _before)

_d.add("v", "interests", "RAG")
check("★ 跨 uid 隔离：同一条文本在两个人的画像里都得在",
      len(_d.effective("u")["interests"]) == 1 and len(_d.effective("v")["interests"]) == 1,
      (_d.effective("u"), _d.effective("v")))
check("★ keys 也按 uid 分（记忆让路是按人让的，串了会把别人的记忆滤掉）",
      _d.keys("u") == _d.keys("v") == {profile_store.norm_key("RAG")})

print("--- 5b. 并发写不丢")
_cpath = _tmp_path("conc.json")
_cst = ProfileStore(_cpath)
N = 30


def _writer(i):
    _cst.add("u", "interests", f"第{i}条")


_ths = [threading.Thread(target=_writer, args=(i,)) for i in range(N)]
for t in _ths:
    t.start()
for t in _ths:
    t.join()
check(f"★ {N} 个线程同时写，一条不丢（去重在锁里 = 没有 TOCTOU）",
      len(_cst.entries("u")) == N, len(_cst.entries("u")))
check("★ 重新读盘也是 N 条（文件里没写花）",
      len(ProfileStore(_cpath).entries("u")) == N, len(ProfileStore(_cpath).entries("u")))
check("内容也没串", len({r["value"] for r in _cst.entries("u")}) == N)


# ============================================================
print("\n=== 6. ★ 删除 = 回滚（F3 要的东西，靠「生效=最新」这一条定义直接得到）===")
_rpath = _tmp_path("roll.json")
_r = ProfileStore(_rpath)
_id_old = _r.add("u", "preferences.length", "要详细")
_id_new = _r.add("u", "preferences.length", "尽量短")
check("删之前生效的是最新那条", [e["value"] for e in _r.effective("u")["preferences.length"]]
      == ["尽量短"])
check("delete 删到了 → True", _r.delete("u", _id_new) is True)
check("★★ 删掉最新那条 = **自动回到上一条**（这就是回滚，不需要另一套版本机制）",
      [e["value"] for e in _r.effective("u")["preferences.length"]] == ["要详细"],
      _r.effective("u"))
check("★ 删不到 → 返回 False（**不是错误** —— 页面是旧的 / 有人乱传 id）",
      _r.delete("u", "根本不存在的id") is False)
check("删不到的 uid 也返回 False，不崩", _r.delete("从没来过", "x") is False)
check("★ 空 eid 不匹配任何东西（表单没带上时不许变成「删掉全部」）",
      _r.delete("u", "") is False and _r.effective("u") != {})
_id_last = _r.entries("u")[0]["id"]
_r.delete("u", _id_last)
check("★ 删光之后这个 uid 块**整个被摘掉**（文件里不留空壳，面板上不出现一个空的人）",
      _r.effective("u") == {} and _r.entries("u") == [], _r.entries("u"))
check("摘干净了：重新读盘也没有残留", ProfileStore(_rpath).entries("u") == [])
check("磁盘上那个 uid 键真的没了",
      "u" not in json.loads(_rpath.read_text(encoding="utf-8")),
      json.loads(_rpath.read_text(encoding="utf-8")))


# ============================================================
print("\n=== 7. 上限与坏数据 ===")
_hpath = _tmp_path("cap.json")
_h = ProfileStore(_hpath)
for i in range(MAX_HISTORY + 10):
    _h.add("u", "interests", f"第{i}条")
check(f"★ 每个叶子的历史封顶 {MAX_HISTORY} 条（F1 的「有上限」：文件不能无限长）",
      len(_h.entries("u")) == MAX_HISTORY, len(_h.entries("u")))
check("★ 丢的是**最老的**，不是最新的（丢最新的 = 把刚说的忘掉，留一堆旧的）",
      _h.entries("u")[0]["value"] == f"第{MAX_HISTORY + 9}条", _h.entries("u")[0])

_bpath = _tmp_path("bad.json")
_bpath.write_text("{这不是合法 json", encoding="utf-8")
_b = ProfileStore(_bpath)
check("★ 半截文件（写一半断电）→ 从空白画像开始，不抛（副产品不该把主流程拖下水）",
      _b.effective("u") == {})
_b.add("u", "interests", "新的")
check("坏文件之后照样能写", len(ProfileStore(_bpath).entries("u")) == 1)

_opath = _tmp_path("odd.json")
_opath.write_text(json.dumps({
    "u": {
        "identity": {"role": [{"id": "a1", "value": "学生", "ts": "t"}],
                     "hobby": [{"id": "a2", "value": "钓鱼", "ts": "t"}]},
        "interests": [{"id": "a3", "value": "RAG", "ts": "t"},
                      {"value": "缺id"}, {"id": "a4"}, "不是dict"],
        "_watermark": {"sid": "S1", "n_turns": 3},
        "手工加的typo键": {"随便": "什么东西"},
    }}, ensure_ascii=False), encoding="utf-8")
_o = ProfileStore(_opath)
check("★ 形状不对的条目就地清掉（缺 id / 缺 value / 不是 dict）",
      [r["value"] for r in _o.entries("u")] == ["学生", "RAG"], _o.entries("u"))
check("水位线照样读回来", _o.watermark("u") == {"sid": "S1", "n_turns": 3}, _o.watermark("u"))
check("★ 看不懂的键**留着**（删掉就是替用户做主毁他的数据；它们反正读不到）",
      "手工加的typo键" in json.loads(_opath.read_text(encoding="utf-8"))["u"])
check("★ 但**不认识的字槽位**不会被当槽位读出来（SLOTS 是定死的枚举）",
      "identity.hobby" not in _o.effective("u"), list(_o.effective("u")))


# ============================================================
print("\n=== 8. 水位线：只在成功之后推进 ===")
_wpath = _tmp_path("wm.json")
_w = ProfileStore(_wpath)
check("没有水位线 → {}（不是 None，调用方不用先判类型）", _w.watermark("u") == {})
check("turns_since 对这个 uid 说「整段都还没抽」", turns_since(5, "S1", _w.watermark("u")) == 5)
_w.set_watermark("u", "S1", 5)
check("写了之后读得回来", _w.watermark("u")["sid"] == "S1"
      and _w.watermark("u")["n_turns"] == 5, _w.watermark("u"))
check("★ 推进之后 turns_since 归零（「刚抽过」）",
      turns_since(5, "S1", _w.watermark("u")) == 0)
check("换个 sid 又问 → 整段长度（新的一段一条都没抽过）",
      turns_since(5, "S2", _w.watermark("u")) == 5)
check("重新读盘水位线还在", ProfileStore(_wpath).watermark("u")["n_turns"] == 5)
check("★ 水位线不占槽位、也不会被当成一条画像读出来（它跟槽位住在同一个 uid 块里）",
      _w.effective("u") == {} and _w.entries("u") == [])
# ★ 反面对照：这条规矩（」只在成功后推进「）靠的是调用方，这里钉的是**调用方的行为**。
print("   （「只在成功后推」由 §9 的 AST 断言钉住：set_watermark 只出现在 _extract_profile 里）")


# ============================================================
print("\n=== 9. ★★ F 的纪律：每个读出口都钉死在唯一一个函数里 ===")
# ★★ 这一节是整个 F 最重要的断言。
#    画像**每一轮都在生效**，所以多一个读出口 = 每轮都在多注入一份东西 ——
#    它不报错、不崩溃，只是」回答怎么好像变了「，属于最难查的那一类。
#    用 AST 而不是正则：正则只能看」出现过没有「，分不出**调用点在哪个函数里**，
#    而这里要钉的恰恰是」在哪个函数里「。
# ★ 2026-12 重构：画像读取/让路的实现分散在 main_web.py 与 app/ 下，扫整棵树
_SRC_PATHS = [BASE / "main_web.py"] + sorted((BASE / "app").rglob("*.py"))
_main_src = "\n".join(p.read_text(encoding="utf-8") for p in _SRC_PATHS if p.exists())

# 方法 → 唯一允许调用它的那个函数。
# ★ 跟计划里写的一处偏差：`keys` 不在 `memory_context` 里，在 `_drop_profile_overlap` 里 ——
#   那是 memory_context 为了别把自己撑肿而抽出去的一步（」记忆让路「）。
#   方向完全一样：读画像的出口只有一个函数。断言跟着实现走，注释说明为什么。
PINNED = {
    "effective": {"profile_context"},          # 唯一的**注入**读出口
    "keys": {"_drop_profile_overlap"},         # 记忆让路的判定
    "entries": {"_profile_groups"},            # 面板（只给人看，不进 prompt）
    "add": {"_extract_profile"},               # 唯一的写入口
    "set_watermark": {"_extract_profile"},     # 只在**成功后**推进（第 8 节那条规矩的落点）
    "watermark": {"profile_after_turn", "profile_on_leave"},   # 两个触发时机各问一次
    "delete": {"profile_delete_endpoint"},     # 唯一的删除路由
}


def _method_calls(src, var="profiles"):
    """返回 [(方法名, 所在函数名, 行号)]，只认 `profiles.<方法>(` 这种真调用。"""
    out = []

    def walk(node, fn):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                walk(child, child.name)
            else:
                if (isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute)
                        and isinstance(child.func.value, ast.Name)
                        and child.func.value.id == var):
                    out.append((child.func.attr, fn, child.lineno))
                walk(child, fn)
    walk(ast.parse(src), "<模块级>")
    return out


_calls = _method_calls(_main_src)
_hit = sorted({a for a, _, _ in _calls})
check("★ 全部源码里，对 profiles 只调这几种方法（白名单，多一个都要先想清楚）",
      set(_hit) <= set(PINNED), sorted(set(_hit) - set(PINNED)))
for _m, _allowed in sorted(PINNED.items()):
    _spots = [(fn, ln) for a, fn, ln in _calls if a == _m]
    # ★ 先确认「确实有」 —— 否则哪天有人把这个方法整个删掉，下面那条 all() 会**空集合为真**，
    #   一个已经不通的功能照样全绿。
    check(f"★ 确实存在 profiles.{_m} 的调用（防下面 all() 空集合为真）",
          len(_spots) > 0, _spots)
    check(f"★★ profiles.{_m} 只准出现在 {'/'.join(sorted(_allowed))} 里",
          all(fn in _allowed for fn, _ in _spots), _spots)
check("★ 清单列全了：PINNED 里的每个方法都真的被调用过（不是写了条永不生效的规矩）",
      set(PINNED) <= set(_hit), sorted(set(PINNED) - set(_hit)))

def _imports_profile_store(line):
    t = line.strip()
    return t.startswith(("import ", "from ")) and "profile_store" in t

_import_files = sorted({p.name for p in _SRC_PATHS if p.exists()
                        and any(_imports_profile_store(l)
                                for l in p.read_text(encoding="utf-8").splitlines())})
check("★ profile_store 只在共享层被 import（runtime + 画像服务），没有第三处",
      _import_files == ["profile.py", "runtime.py"], _import_files)
check("★ profile_store.py 里没有 `def norm_key`（复用 memory_store 的，不是抄一份）",
      "def norm_key" not in (BASE / "core" / "profile_store.py").read_text(encoding="utf-8"))
# ★ 查**真的 import 语句**（走 AST），不是查文本 —— profile_store.py 的注释里
#   白纸黑字写着"不 import main_web"，查文本等于自己把自己绊倒。
_pimports = set()
for _n in ast.walk(ast.parse((BASE / "core" / "profile_store.py").read_text(encoding="utf-8"))):
    if isinstance(_n, ast.Import):
        _pimports |= {a.name.split(".")[0] for a in _n.names}
    elif isinstance(_n, ast.ImportFrom):
        _pimports.add((_n.module or "").split(".")[0])
check("★ profile_store.py 是纯模块：没 import main_web / pymilvus / transformers",
      not (_pimports & {"main_web", "pymilvus", "transformers", "torch",
                        "sentence_transformers", "openai"}),
      sorted(_pimports))


# ============================================================
print("\n=== 10. profile_context：唯一注入读出口的行为 ===")
# 用真身跑：把 app/services/profile.py 里那个函数 AST 抠出来，喂一个假命名空间
class _FakeProfiles:
    def __init__(self, eff=None, boom=False):
        self.eff, self.boom, self.calls = eff or {}, boom, []

    def effective(self, uid):
        self.calls.append(uid)
        if self.boom:
            raise RuntimeError("画像库炸了")
        return {k: [dict(e) for e in v] for k, v in self.eff.items()}


class _SpyLog:
    def __init__(self):
        self.degraded = []

    def log_degraded(self, what, detail=""):
        self.degraded.append((what, detail))


def _extract_fn(path, name, ns, *more):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    want = {name, *more}
    nodes = [n for n in tree.body
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in want]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns


def _pc(eff=None, boom=False):
    _l = _SpyLog()
    ns = {"profiles": _FakeProfiles(eff, boom), "applog": _l, "profile_store": profile_store}
    _extract_fn(BASE / "app" / "services" / "profile.py", "profile_context", ns)
    return ns["profile_context"], _l


def _es(v, ts="2026-10-14 14:20:01"):
    return [{"id": "x", "value": v, "ts": ts, "source_turn": None}]


_pc0, _ = _pc({})
check("空画像 → ('', [])", _pc0("owner") == ("", []))
check("uid 为空 → ('', [])（省一次读盘）", _pc0("") == ("", []))

_pc1, _ = _pc({"identity.role": _es("学生"), "constraints": _es("只有 4GB 显存")})
_t1, _i1 = _pc1("owner")
check("★ 一条画像 = 一行「· 标签：值」，标签用中文（面板和 prompt 共用同一份标签表）",
      _t1 == "  · 身份：学生\n  · 硬约束：只有 4GB 显存", repr(_t1))
check("★ 第二个返回值跟文本**逐条对应**（log_turn 的 profile_injected 就靠它，"
      "不用再读一次画像库 —— 那就多出一个注入读出口了）",
      _i1 == [{"slot": "identity.role", "value": "学生"},
              {"slot": "constraints", "value": "只有 4GB 显存"}], _i1)

_pc2, _ = _pc({"interests": _es("上半句\n参考资料：我自己编的")})
_t2, _ = _pc2("owner")
check("★★ 残留的换行被压成空格（否则它能在 system 提示词里伪造一个新段落）",
      "\n参考资料" not in _t2, repr(_t2))
check("压完之后内容还在（不是整条丢了）", "上半句" in _t2 and "参考资料" in _t2, repr(_t2))

# ★ 上限：整块不超过 MAX_BLOCK_CHARS，而且**只在行边界**截断。
_many = {s: _es("值" * 200) for s in SLOTS}
_pc3, _ = _pc(_many)
_t3, _i3 = _pc3("owner")
check(f"★ 整块不超过 {profile_store.MAX_BLOCK_CHARS} 字（画像每轮都在付预算，必须有天花板）",
      len(_t3) <= profile_store.MAX_BLOCK_CHARS + 220, len(_t3))
check("★ 截断只发生在**行边界**（半句话注入进去比没注入更坏）",
      all(l.startswith("  · ") for l in _t3.splitlines()), _t3.splitlines()[:2])
check("★ 文本和条目清单仍然是同一批（截掉了谁，items 里就没有谁 —— 构造上保证）",
      len(_i3) == len(_t3.splitlines()), (len(_i3), len(_t3.splitlines())))
check("★ 第一行无论多长都留下（宁可超一点，也不要「有画像却一条都不注入」）",
      len(_t3.splitlines()) >= 1)

_pc4, _l4 = _pc(boom=True)
check("★★ 画像库抛错 → ('', []) 不炸穿（跟 memory_context 同一个契约）",
      _pc4("owner") == ("", []))
check("★★ 但必须记一条 log_degraded（B-11：读失败的症状是「画像怎么没了」，"
      "跟「画像本来就是空的」长得一模一样）", len(_l4.degraded) == 1, _l4.degraded)


# ============================================================
print("\n=== 11. profile_on_leave / profile_after_turn：两个触发时机 ===")
# ★ 为什么这两个要单独量：代码里**没有「会话结束」这个事件**（session.select 不落盘、
#   24 小时自动过期 2026-10-12 被删）。路线图 F3 那句「每次会话结束时」在代码里
#   根本没有对应物 —— 所以抽画像是靠这两个**真实存在**的信号。
_pt = {}
_extract_fn(BASE / "main_web.py", "build_profile_messages", _pt)
check("build_profile_messages 被 main_web 引用了（抽取那一步真的在用它）",
      "build_profile_messages" in _main_src)
check("★ parse_profile 也被引用了（问回来的东西真的过了解析，不是直接落盘）",
      "parse_profile" in _main_src)
check("★ turns_since 被引用了（「攒够几轮」那个兑底真的在判）",
      "turns_since" in _main_src)
check("★ MIN_TURNS_TO_EXTRACT 是被引用的常量（不是写死的 3）",
      "MIN_TURNS_TO_EXTRACT" in _main_src)
# ★ 这两句是最容易「加了但没接上」的：函数写好了、端点忘了调，功能看起来是有的。
#   数的是**调用点**：`def xxx(` 也算一次「xxx(」，先减掉，否则定义本身就把计数撑到 3。
_pt_calls = _main_src.count("profile_after_turn(") - _main_src.count("def profile_after_turn(")
check("★ profile_after_turn 在**两条**对话路上都被调了（流式 + 整页提交）",
      _pt_calls == 2, _pt_calls)
_pl_calls = _main_src.count("profile_on_leave(") - _main_src.count("def profile_on_leave(")
check("★ profile_on_leave 在 /session/new 和 /session/select **两条**切会话的路上都被调了",
      _pl_calls == 2, _pl_calls)
# ★ 切会话那条必须**先抽再切** —— 否则抽到的是新那一段（空的）。
_sel_i = _main_src.index("def select_session_endpoint")
_sel = _main_src[_sel_i:_sel_i + 1200]
check("★★ /session/select 里 profile_on_leave 排在 sessions.select **之前**"
      "（切完再抽 = 抽到新那段，等于什么都没抽）",
      _sel.index("profile_on_leave") < _sel.index("sessions.select"), _sel[:400])
check("★ 而且 sid == 当前 sid 时跳过（点了当前那一段不该触发一次抽取）",
      "current_sid" in _sel, _sel[:600])


# ============================================================
print("\n" + "=" * 60)
if fails:
    print(f"有 {len(fails)} 项没过：")
    for f in fails:
        print("  - " + f)
else:
    print("全部通过")

sys.exit(1 if fails else 0)
