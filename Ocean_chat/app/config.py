# -*- coding: utf-8 -*-
"""全局常量：引擎开关、路径、预算、agent 旋钮。

★ 这个文件**只放常量**，不 import 任何重模块（torch / Milvus / langchain）。
  理由：启动、尺子、探针都要能安全 import 它；一旦这里拖进 bge，
  "只想读个数"的地方就会替你把模型加载一遍。

★ 顺序有意义：下面的派生常量（LOOP_TOOLS、AGENT_LOOP…）引用上面的基础常量，
  而尺子是按**文件内出现顺序**抽常量执行的 —— 别随手重排。
"""
from pathlib import Path

# ---------------------------------------------------------------- 路径
BASE_DIR = Path(__file__).resolve().parent.parent      # Ocean_chat/
WEB_DIR = BASE_DIR / "web"
LOG_DIR = BASE_DIR / "logs"

# ---------------------------------------------------------------- 引擎开关
# ENGINE = "online" → DeepSeek 云端：检索仍本地，但不加载本地 Qwen（显存腾出来）
# ENGINE = "local"  → 本地 Qwen2.5-1.5B（老行为）
# 改完保存、重启服务生效。真正的 import 在 main_web.py 里（这里只管字符串）。
ENGINE = "online"

# 记忆 / 画像的抽取各要一次**真模型调用**，本地 1.5B 撑不住 → 只在云端开。
# 记忆抽取还丢在后台线程里（不占用户等待路径），见 services/memory.py。
MEMORY_ENABLED = (ENGINE == "online")
PROFILE_ENABLED = MEMORY_ENABLED

# ---------------------------------------------------------------- 历史预算
# 按字符（≈token）而不是按轮数裁：一轮的体积能差几十倍。
HISTORY_MAX_CHARS = 6000    # 历史总预算
HISTORY_KEEP_TURNS = 2      # 最近 2 轮（4 条消息）无论如何都留着

# ---------------------------------------------------------------- 工具名
# ★ 只放**名字**。工具说明书（TOOLS）和实现（PURE_TOOLS）在 agent/tools/ 里。
TOOL_SEARCH = "search_knowledge"
TOOL_READ = "read_document"
TOOL_TOPICS = "list_topics"
TOOL_ASK = "ask_user"
TOOL_DIRECT = "direct_answer"
TOOL_CONVERT = "convert_units"
TOOL_CALCULATE = "calculate"
TOOL_OCEAN = "ocean_metric"
TOOL_VM = "vm_status"
TOOL_UPLOAD = "read_upload"
TOOL_FILTER = "filter_upload"
TOOL_CHART = "chart_metric"
TOOL_BIGDATA_PROCESS = "bigdata_process"
TOOL_BIGDATA_STATUS = "bigdata_status"
TOOL_BIGDATA_RESULT = "bigdata_result"

# ---------------------------------------------------------------- 关键词兜底
# 只在模型**没吐出合法 JSON** 时用，不是主路由。
# ★ 判定词要够长，千万别放单个"海"字 —— "上海天气"会撞上，把闲聊误判成检索。
OCEAN_HINTS = ("海洋", "海水", "海浪", "波浪", "潮汐", "海啸", "海底", "海岸", "洋流",
               "珊瑚", "鲸", "海豚", "渔业", "盐度", "温跃层", "深海", "海冰", "海平面")
# 单独 "ads" 不能放进来：用户问"广告设置"也会撞上（同上）。
BIGDATA_HINTS = ("大数据", "四层", "入仓", "数仓", "数据仓库", "ods", "dwd", "dws",
                 "数据集", "跑完", "任务进度", "处理进度", "这个文件跑", "跑一遍这个文件")

# ---------------------------------------------------------------- 给模型看的短历史
# 追问场景（"那它的深度呢"）只看这一句必然判错，所以喂最近几轮；
# 但每条只留开头一小段 —— 这两个调用要的是"话题"，不是"细节"。
ROUTER_HISTORY_TURNS = 2      # 看最近几轮
ROUTER_HISTORY_CHARS = 200    # 每条历史只留开头这么多字
ROUTER_MAX_TOKENS = 400       # 路由输出上限；为什么不是 200 见 agent/router.py

# ask_user 额度：一段会话最多反问一次（按会话记账，存在 SessionStore.take_ask）
ASK_USER_PER_SESSION = 1

# ---------------------------------------------------------------- agent 循环
# 本地不开循环：Qwen2.5-1.5B 的 JSON 服从性撑不住，多花一次本地推理换回的多半是兜底结果。
# ★ False ⇒ 与 G1 之前的行为**逐字等价**（尺子钉着这条不变式）。
AGENT_LOOP = (ENGINE == "online")
MAX_STEPS = 2              # 最多"取数"几步
GATHER_TOOLS = (TOOL_SEARCH, TOOL_READ)
# ★ 判据不是"取不取数"，是「执行完还能不能继续」：
#   ask_user / list_topics 也不取数，但它们自己会出答案 → 仍是终止。
ACTION_TOOLS = (TOOL_CALCULATE, TOOL_CONVERT, TOOL_UPLOAD, TOOL_FILTER,
                TOOL_BIGDATA_PROCESS, TOOL_BIGDATA_STATUS, TOOL_BIGDATA_RESULT)
LOOP_TOOLS = GATHER_TOOLS + ACTION_TOOLS
MAX_ACTION_STEPS = 2       # 动作步上限（不占取数步数）
OBS_MAX_CHARS = 1200       # 回灌给**路由器**的观测总长（不是给生成的）
OBS_ITEM_CHARS = 200       # 单份资料的摘要截断

# ---------------------------------------------------------------- 深度思考
THINK_MAX_CHARS = 500         # 目标篇幅（写进提示词，模型照这个数写）
THINK_MAX_TOKENS = 1000       # 硬天花板（正常碰不到）
