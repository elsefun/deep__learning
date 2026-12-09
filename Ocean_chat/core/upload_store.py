# -*- coding: utf-8 -*-
"""upload_store.py —— "这一段会话挂了哪些上传文件"。

为什么单独一个模块、不塞进 session.py：
  · session 管的是**对话**（user/assistant 消息、sid、分析），它的文件格式
    （sessions.jsonl 一行一条）已经定型，往里加"文件"要么改格式、要么加一种
    事件类型，两条都会动到已有的尺子。
  · 文件卡是**另一种东西**：它有生命周期（清空/删除）、有大小、要按 sid 隔离。
    混进对话历史会让 trim_history / pair_turns 这些纯函数开始处理"不是消息的消息"。

存哪：data/uploads/<uid>/<sid>.json，一个会话一个文件。
为什么不上数据库：单人 demo，一个 sid 最多挂几个文件；引一个依赖 = 引一个故障面
（项目里 Milvus-Lite 的单进程锁已经坑过好几次）。

上限：一个会话最多 5 个文件。多了不是"更好"，是每一轮 prompt 都要多付几百 token，
而且模型会开始挑错文件。
"""
import json
import threading
from pathlib import Path

try:
    from bigdata import file_reader
except ImportError:                                     # 被当脚本直接跑时
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from bigdata import file_reader

ROOT = Path(__file__).resolve().parent.parent
STORE_ROOT = ROOT / "data" / "uploads"
MAX_FILES = 5

_LOCK = threading.Lock()


def _safe(name: str) -> str:
    """uid/sid 都是服务端生成的，但落盘前仍然过一遍 —— 这条函数的成本是零。"""
    return "".join(ch for ch in str(name) if ch.isalnum() or ch in "-_")[:64] or "x"


def _path(uid: str, sid: str) -> Path:
    return STORE_ROOT / _safe(uid) / (_safe(sid) + ".json")


def _load(uid: str, sid: str):
    p = _path(uid, sid)
    if not p.exists():
        return []
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save(uid: str, sid: str, cards) -> None:
    p = _path(uid, sid)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cards, ensure_ascii=False, indent=1), encoding="utf-8")


def add(uid: str, sid: str, card: dict) -> None:
    """挂一个文件。同一个 file_id 不会重复；超过 MAX_FILES 抛 ValueError。"""
    with _LOCK:
        cards = [c for c in _load(uid, sid) if c.get("file_id") != card.get("file_id")]
        if len(cards) >= MAX_FILES:
            raise ValueError("这一段会话最多挂 %d 个文件，先删掉一个再传" % MAX_FILES)
        cards.append(card)
        _save(uid, sid, cards)


def list_cards(uid: str, sid: str):
    return _load(uid, sid)


def remove(uid: str, sid: str, file_id: str) -> bool:
    with _LOCK:
        cards = _load(uid, sid)
        left = [c for c in cards if c.get("file_id") != file_id]
        if len(left) == len(cards):
            return False
        _save(uid, sid, left)
        return True


def clear(uid: str, sid: str) -> None:
    with _LOCK:
        _save(uid, sid, [])


def render(uid: str, sid: str) -> str:
    """拼成进 system prompt 的一段。没有文件 → 空串（跟 _memory_block 同款约定）。"""
    cards = _load(uid, sid)
    if not cards:
        return ""
    return "\n\n".join(file_reader.render_card(c) for c in cards)


def brief(uid: str, sid: str) -> str:
    """给前端/日志看的一行摘要，不含正文。"""
    cards = _load(uid, sid)
    if not cards:
        return ""
    return "；".join("file_id=%s ｜ %s ｜ %s 行 × %s 列"
                    % (c.get("file_id"), c.get("name"), c.get("rows", "?"), c.get("cols", "?"))
                    for c in cards)

def find_card(file_id: str):
    """按 file_id 找卡片。

    为什么要扫目录、而不是把 uid/sid 传进来：
      · PURE_TOOLS 的调用约定是 `fn(**args)` —— 工具层拿不到 uid，这是那条设计
        （"加一个工具只要在表里加一行"）的代价；
      · 反过来把 uid 塞进 tool 参数，等于让模型有机会指定"读谁的文件"。
    单用户 + 12 位随机 id，扫一遍几十个 json 的成本可以忽略。
    """
    fid = str(file_id or "").strip()
    if not fid:
        return None
    for p in STORE_ROOT.glob("*/*.json"):
        try:
            for c in json.loads(p.read_text(encoding="utf-8")):
                if c.get("file_id") == fid:
                    return c
        except Exception:
            continue
    return None


def _card_or_raise(file_id):
    card = find_card(file_id)
    if card is None:
        raise ValueError(
            "没有这个 file_id：%s。只能读这次会话里上传过的文件，"
            "id 要照抄文件卡上『file_id：』后面那串（不是文件名）。" % file_id)
    return card


def read_slice(file_id, offset=0, limit=50) -> str:
    """工具的入口：file_id → 卡片 → 那一段行。"""
    return file_reader.read_slice(_card_or_raise(file_id), offset, limit)


def filter_rows(file_id, column, value, limit=50) -> str:
    """工具的入口：按某一列的值筛行。"""
    return file_reader.filter_rows(_card_or_raise(file_id), column, value, limit)