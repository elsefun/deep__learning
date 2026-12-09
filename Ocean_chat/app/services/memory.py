# -*- coding: utf-8 -*-
"""长期记忆：抽（写）、召回（读）、让路（跟画像去重）。

两条纪律贯穿全文：
  · **宁可漏记，不可记错** —— 错记忆会污染之后每一次回答，而答案看起来完全正常。
  · **兜底必须自报家门** —— 抽取/召回失败和"这一轮本来就没什么"在文件里长得一样，
    不留痕就整个观察期都查不出来（B-11）。
"""
import threading

from app import runtime
from app.config import MEMORY_ENABLED
from app.services.generation import chat     # 抽取用；模块级 import 才能被尺子替换成假货
from core import applog, memory_store

# ★ 这两个是**绑定对象**（进程内单例，从不重新赋值），所以 import 时就绑死没问题。
#   编码器 my_embedding 是启动期才有的，故走 runtime.my_embedding（延迟到调用时取）。
memories = runtime.memories
profiles = runtime.profiles


def _mem_encode(texts):
    """把一串文本编成归一化向量。抽成一个模块级函数是为了留一个"注入点" ——
    尺子要能塞一个确定性的假编码器进来（不然测一次召回要等模型加载几秒）。

    ★ 跟知识库检索用的是**同一种**编码方式（get_batch_embedding，不加 query 前缀）——
      两边前缀不一样的话，分数就不可比了。
    """
    from ingest.OREantest import get_batch_embedding   # 懒 import：别让本模块拖进 torch
    return get_batch_embedding(list(texts), runtime.my_embedding)


def _extract_memories(question, answer, uid, source_turn):
    """真的去问一次模型、把结果落盘。**同步函数**（后台线程里跑的就是它）。

    ★ 整个函数体套 try：它在**后台线程**里跑，线程里抛的异常直接打到 stderr，
      **进不了 app.log**。症状会是"某天起一条记忆都不记了，而日志干干净净"——
      跟"这一轮本来就没什么可记的"一模一样。
    """
    try:
        raw = chat(memory_store.build_extract_messages(question, answer),
                   temperature=0, max_tokens=300)
        items = memory_store.parse_extraction(raw)
        for it in items:
            # append 返回 "" = 什么都没存（这条路上只可能是重复）。
            # ★ 用 log_event（INFO）不是 log_degraded：重复是正常事，报成降级 = 假警报。
            if not memories.append(uid, it["text"], it["kind"], source_turn=source_turn):
                applog.log_event(f"记忆重复，跳过：{it['text'][:40]}")
        # 静默失败也要留痕：模型吐了东西、但连 memories 这个词都没有。
        # 正常的 {"memories": []} 含这个词，所以不会误报。
        if not items and raw and "memories" not in raw:
            applog.log_degraded("记忆抽取返回了内容但解析不出 JSON（这一轮不记）", raw[:200])
        return items
    except Exception as e:
        # 返回值故意还是 [] —— 失败时"不记"永远是对的，区分靠上面那行日志。
        applog.log_degraded("记忆抽取整段失败（这一轮不记）",
                            f"{type(e).__name__}: {e}")
        return []


def remember_turn(question, answer, uid, source_turn):
    """端点调这个：把抽取**丢到后台**，不等它。

    ⚠️ answer 是**最终回答**（错误文案也算）—— 答砸了这一轮同样可能装着有用信息
      （用户那句"不对，我说的 X 是 Y"就在 question 里）。
    """
    if not MEMORY_ENABLED:
        return
    try:
        threading.Thread(
            target=_extract_memories,
            args=(question, answer, uid, source_turn),
            daemon=True,                       # 进程退出时不用等它
        ).start()
    except Exception as e:
        # 起不了线程不该影响这一轮 —— 跟 log_turn 同一条规矩
        applog.log_degraded("长期记忆抽取线程起不来（这一轮不记）", repr(e))


def memory_context(uid, question):
    """取这一轮该注入的长期记忆 → (文本, 命中清单)；取不到就是 ("", [])。

    ★ 取不到返回**空串**，不写"（没有相关记忆）"：否则模型会把"我记得没有"
      本身当成一个事实去回答。
    ★ 吞异常但必须记日志：编码器挂掉的表现只是"它怎么不记得了"，
      跟"这一轮本来就没相关记忆"长得一模一样。
    """
    if not uid or not (question or "").strip():
        return "", []
    try:
        hits = memories.recall(uid, question, encode=_mem_encode)
    except Exception as e:
        applog.log_degraded("长期记忆召回失败（这一轮不注入记忆）",
                            f"{type(e).__name__}: {e}")
        return "", []
    if not hits:
        return "", []
    hits = _drop_profile_overlap(uid, hits)
    if not hits:
        return "", []
    # 只回传**数据**（一行一条）；护栏措辞是引擎里 _memory_block 的活。
    # ★ 每条压掉换行：记忆是从用户输入抽出来的文本（不可信输入），
    #   带 \n 就能在 system 提示词里伪造出一个新段落。
    return "\n".join("  · " + h["text"].replace("\n", " ") for h in hits), hits


def _drop_profile_overlap(uid, hits):
    """把**已经在画像里生效**的那几条从召回结果里剔掉 —— 「记忆让路」。

    ★ 为什么是记忆让路、不是画像让路：属性/偏好/硬约束每轮都该知道；
      让画像让路 = 它继续受 0.50 阈值管，问偏一点就一句都不注入。
    ★ 失败时**原样返回**（不过滤）：重复注入一句真话无害，
      而"因为过滤挂了所以连记忆都没了"有害 —— 出错时选无害的方向。
    """
    try:
        pkeys = profiles.keys(uid)
        if not pkeys:
            return hits
        return [h for h in hits if memory_store.norm_key(h["text"]) not in pkeys]
    except Exception as e:
        applog.log_degraded("画像/记忆去重失败（这一轮不过滤，可能重复注入）", repr(e))
        return hits
