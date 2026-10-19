# -*- coding: utf-8 -*-
"""
运维日志 —— 给【人】看的、出问题时去翻的那个文件。

    ../venv/Scripts/python.exe applog.py      # 自检（不加载任何模型，1 秒）

================================ 它和 logs/turns.jsonl 的分工 ================================
两个文件，两种读者，**不要合并**：

    logs/turns.jsonl   业务数据。一轮问答一条，字段规整（question/answer/chunks/timings）。
                       读者是**程序**（将来 build_sft_data.py 拿去蒸 SFT 数据）。
                       所以它只在"走完了一轮"时写，且**成功失败长得一样**。
    logs/app.log       运维事件。启动、降级、异常堆栈、耗时。
                       读者是**人**（半夜出问题了打开看）。
                       所以它按事件写，且**好坏分开得很明显**（WARNING / ERROR）。

============================ 三条硬约束（每条都有现成的反面教材）============================

① **日志自己绝不能抛。** 这条已经栽过一次：main_web.py:389 那行注释写着
   "注意：这行别放 emoji —— 中文 Windows 的 PowerShell 控制台是 GBK，打 emoji 会抛
   UnicodeEncodeError，**兜底日志自己把请求搞挂，比不兜底还糟**"。
   ⇒ 本模块所有出口都套 try，且 handleError 被重写成静默（见 _QuietFileHandler）。

② **不挂 StreamHandler —— 只写文件。** 这一条同时解决三件事：
   · 控制台 GBK 的破事**根本不存在了**：文件固定 utf-8，emoji 随便写。
     （编码问题是**控制台**的，不是日志的 —— 分清这一点，问题小一半。）
   · 不和 main_web 现有的 print + _console_safe 那套打架：那是给人看**实时进度**的，
     照旧；这里是给事后翻账的，两回事。
   · stdout 交还给业务，日志不再污染它。

③ **写日志失败也不许改变程序行为。** 照抄 main_web.log_turn 的思路
   （"日志是副产品，不该把主流程拖下水"），但做得更彻底：
   log_turn 只管"打开文件失败"，这里连"**写进去的过程中**失败"也管
   —— 磁盘满、文件被删、句柄失效，全都不许往上冒。
"""
import logging
import traceback
from pathlib import Path

# 日志文件。跟 main_web.LOG_DIR 同一个目录，但**另一个文件**（见文件头注释）。
ROOT = Path(__file__).resolve().parent.parent          # ★ 项目根（本文件住在 core/ 里）
LOG_PATH = ROOT / "logs" / "app.log"

_LOGGER_NAME = "ocean"
_logger = None          # 懒建：第一次真要写的时候才开文件


class _QuietFileHandler(logging.FileHandler):
    """写不进去就闭嘴。

    标准库的 FileHandler 在 emit 失败时走 logging.Handler.handleError：
    它**不会往上抛**，但默认会往 stderr 打一段 "--- Logging error ---" 加堆栈。
    对"本地单人跑、控制台就是日志窗口"的项目来说，那行噪音本身就很坑 ——
    它看着像程序出错了，其实只是日志写不进去。

    把 handleError 改成 no-op：**日志坏掉这件事，不该在业务的控制台上装成业务错误。**
    """

    def handleError(self, record):      # noqa: N802  （标准库的驼峰命名，照抄）
        pass


def _build(path: Path):
    """建/重建这个 logger。建不出来也要返回一个能用的（什么都不做的）logger。"""
    lg = logging.getLogger(_LOGGER_NAME)
    lg.setLevel(logging.INFO)
    # 别往 root logger 传：root 没人配 handler，传上去会走 lastResort 打到 stderr
    lg.propagate = False
    for h in list(lg.handlers):
        h.close()
        lg.removeHandler(h)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        h = _QuietFileHandler(path, encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s",
                                         datefmt="%Y-%m-%d %H:%M:%S"))
        lg.addHandler(h)
    except Exception:
        # 目录建不出来 / 文件开不了（权限、盘不存在）→ 装一个黑洞 handler。
        # 关键：**不抛**。调用方该干嘛干嘛，只是这次日志没落下来而已。
        lg.addHandler(logging.NullHandler())
    return lg


def configure(path=None):
    """换一个日志文件并重建 handler。默认按 LOG_PATH。

    存在的理由：测试要往临时目录写，不想污染 logs/app.log。
    （顺带一提，这也是"日志路径可注入"的最小实现 —— 将来要按天分文件也动这里。）
    """
    global LOG_PATH, _logger
    if path is not None:
        LOG_PATH = Path(path)
    _logger = _build(LOG_PATH)
    return LOG_PATH


def _get():
    global _logger
    if _logger is None:
        _logger = _build(LOG_PATH)
    return _logger


def _emit(level, msg):
    """本模块唯一的出口。**任何失败都咽下去**（约束①）。"""
    try:
        _get().log(level, msg)
    except Exception:
        pass


def log_event(msg: str):
    """一条普通事件：启动、关停、某次问答的总耗时。"""
    _emit(logging.INFO, msg)


def log_degraded(what: str, detail: str = ""):
    """★ 记一条【降级】事件 —— 系统没走最好的那条路，退而求其次了。

    为什么单独开一个函数、而不是随便 log_event 一句：
      降级最大的危险是**伪装成正常**。rerank 挂了回退 RRF，检索质量从 hit@1 96%
      掉到 76%，但答出来的东西看着完全一样 —— 用户看不出来，日志里也查不到，
      于是"这几天的回答质量怎么下降了"变成一个查不出原因的问题。
      ⇒ 专门一个函数，保证每条降级都有**统一形状**，好 grep、好统计：

          grep 降级 logs/app.log        # 这个月降了几次？
          grep 降级 logs/app.log | wc -l

    :param what:   谁降的、降成了什么（"rerank 失败 → 回退双路 RRF"）
    :param detail: 为什么降（异常原文）
    """
    _emit(logging.WARNING, f"[降级] {what}" + (f" | {detail}" if detail else ""))


def log_exception(what: str, exc=None):
    """★ 记一条【异常】—— 带上完整堆栈。

    这条补的正是项目里最要命的缺口：main_web.py:642 那个顶层 catch-all 只把
    `repr(e)` 拼进页面文本，**堆栈全丢了**。于是页面上写着 "RuntimeError('xx')"，
    但"哪一行抛的、调用链是什么"无从得知 —— 排查等于从零开始。

    两种用法：
        try: ...
        except Exception as e:
            log_exception("执行工具失败")        # 在 except 里，堆栈自动取

        log_exception("启动失败", exc=e)          # 不在 except 里，把异常对象传进来
    """
    tb = traceback.format_exc()
    if "NoneType: None" in tb:          # 说明不是在 except 块里调的
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)) if exc else ""
    _emit(logging.ERROR, f"[异常] {what}\n{tb.rstrip()}")


# ============================================================================
#  自检：只验本模块，不加载任何模型、不碰 Milvus、不联网
#  跑法：../venv/Scripts/python.exe applog.py
# ============================================================================
def selftest():
    import tempfile

    fails = []

    def check(name, ok, extra=""):
        print(("  [OK]   " if ok else "  [FAIL] ") + name + ("" if ok else "  " + str(extra)))
        if not ok:
            fails.append(name)

    tmp = Path(tempfile.mkdtemp())
    target = tmp / "app.log"
    configure(target)

    # --- ① 正常写：中文 + emoji 都得原样落盘 ---
    log_degraded("rerank 失败 → 回退双路 RRF", "显存不足 🌊")
    check("中文没被转义成 \\uXXXX", "回退双路 RRF" in target.read_text(encoding="utf-8"),
          target.read_text(encoding="utf-8")[-120:])
    check("emoji 原样落盘", "🌊" in target.read_text(encoding="utf-8"))
    check("降级带统一标记，好 grep", "[降级]" in target.read_text(encoding="utf-8"))

    # --- ② 目录不可写：咽下去，绝不往上抛 ---
    configure(tmp / "不存在的盘" / ".." / "sub" / "deep" / "app.log")
    try:
        log_degraded("写不进去也要活着")
        check("目录建不出来时，写日志不抛", True)
    except Exception as e:
        check("目录建不出来时，写日志不抛", False, repr(e))

    # --- ③ 不可编码字符：这是最容易让"兜底日志搞挂业务"的一种输入 ---
    configure(tmp / "app2.log")
    try:
        log_degraded("半个代理对", "\ud800 打不出来")
        check("含不可编码字符也不抛", True)
    except Exception as e:
        check("含不可编码字符也不抛", False, repr(e))

    # --- ④ 堆栈要真的记下来 ---
    configure(tmp / "app3.log")
    try:
        raise ValueError("假装炸了")
    except Exception:
        log_exception("自检里故意抛一个")
    body = (tmp / "app3.log").read_text(encoding="utf-8")
    check("异常记下了堆栈", "Traceback" in body, body[-200:])
    check("异常记下了异常类型", "ValueError" in body)
    check("异常带统一标记", "[异常]" in body)

    # --- ⑤ 不挂 StreamHandler（否则控制台 GBK 的破事又回来了）---
    check("只写文件，不挂 StreamHandler",
          not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
                  for h in _get().handlers),
          [type(h).__name__ for h in _get().handlers])
    check("不往 root logger 传（免得走 lastResort 打到 stderr）", _get().propagate is False)

    # --- ⑥ 写不进去时不留噪音（handleError 被静默了）---
    check("FileHandler 的报错被静默", _QuietFileHandler.__mro__[0].handleError.__qualname__
          .startswith("_QuietFileHandler"), _QuietFileHandler.handleError.__qualname__)

    print("\n" + ("全部通过" if not fails else f"失败：{fails}"))
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(selftest())
