# -*- coding: utf-8 -*-
"""工具注册表：说明书（TOOLS）与实现（PURE_TOOLS）。

★ 单一数据源：路由提示词由 TOOLS 自动生成，所以"表格"和"提示词"永远不会对不上。
★ 加一个工具 = 这里加一条说明书 + 在 runner.run_tool 里接一个分支。
"""
from bigdata import jobs as bigdata_jobs
from core import agent_tools, upload_store
from engines import ocean_charts, ocean_db, vm_ops

from app.config import *   # 工具名常量（TOOL_*）只此一份


TOOLS = {
    TOOL_SEARCH: {
        "desc": "在本地海洋知识库检索资料。凡是海洋、海水、海洋生物、海洋地质、"
                "海洋环境、海洋工程这类问题，一律用它，不要自己凭记忆答。"
                "top_k 可选：想要几份资料，不填默认 8，最多 20。",
        "args": '{"query": "检索用的关键词", "top_k": 8}',
    },
    # ★ read_document：跟 search_knowledge 一样要查库，但给的东西**不是一回事** ——
    #   检索给的是【片段】（top-8 份资料，每份几块，全加起来仍是全库的零头），
    #   精读给的是【一整篇】。它是多跳的前提：没有"读全一篇"这一步，
    #   以后循环里每一步都只是在重新检索片段 —— 问四次同一件事。
    #   ★ 描述里必须写清"标题从哪来"：模型手上唯一有的标题，就是资料卡片上
    #     「出自问题：XXX」后面那串字。不告诉它，它会自己编一个标题。
    TOOL_READ: {
        "desc": "把某一份资料**整篇**读回来（不是片段）。『标题』就是资料卡片上"
                "「出自问题：」后面那串字，照抄。当用户说『把这篇展开讲讲』"
                "『那篇的完整内容』『刚才那份资料再详细点』，或者检索回来的片段"
                "明显不够用时，用它。",
        "args": '{"title": "资料卡片上「出自问题：」后面的那串字"}',
    },
    # ★ list_topics：不查库、不调模型，读的是一张**离线生成**的目录。
    #   它挡的是"编造" —— 用户问「你这儿都有哪些资料」时，模型现在只能编一个假清单，
    #   而"库里有什么"本该是最硬的事实来源（「知识库 > 记忆 > 模型」）。
    #   ★ 描述里必须点明"这是目录、不是资料"：不写清的话模型会以为拿到了一批资料，
    #     直接拿方向名当知识回答（它会很自然地写成"关于深海矿产，我了解到…"）。
    TOOL_TOPICS: {
        "desc": "列出知识库里有哪些**方向**的资料（一张目录：方向名 + 各有多少个问题）。"
                "★ 这**不是**资料本身，只有方向名，没有正文。**只在用户问『整个知识库』"
                "覆盖哪些方面**时用它（『你都能查哪些方面』『你的知识库覆盖什么』）。"
                "★ 反过来 —— 用户问**某个具体题目**有没有资料（『有没有关于黑碳的资料』），"
                "那是问**真内容**，一律用 search_knowledge：拿方向名去回具体题目，"
                "会让用户以为库里没有（目录里只有 30 个粗方向，没列出来 ≠ 没有）。",
        "args": '{}',
    },
    # ★ ask_user：全工具箱里**唯一一个不查任何东西**的工具 —— 它不产生 observation，
    #   而是**产生一个新的 user turn**（B 档）。它补的是"问题本身就缺信息"那个真空：
    #   用户问「它的深度呢」时，"它"指谁既不在库里、也不在记忆里 ——
    #   检索只能瞎猜（拿"它 深度"去搜），闲聊更糟（会顺着编一个具体的它出来）。
    #   用户 2026-10-15 拍板："反问用户确实可以有"。
    #   ★ 描述里必须把"能查到的就先去查"写死：不写的话小模型会把反问当省事的路子，
    #     每遇到一个含糊的说法就问回去 —— 那正是"限量"要压住的病。
    TOOL_ASK: {
        "desc": "【反问用户】用户这句话**缺了关键信息、不问他一句就没法答**时用它。"
                "典型场景：他说『它的深度呢』但『它』指谁说不清（上一轮聊过好几个"
                "不同的东西）；或者句子短到根本看不出在问什么。"
                "★ 这是**最后手段**：只要资料里可能查得到，一律用 search_knowledge，"
                "查不到再反问 —— 反问他一句，是把活推回给他，能自己查就别推。"
                "★ 一段会话里最多反问一次，额度用完了会自动降级成检索。",
        "args": '{"message": "要原样念给用户听的那句话，完整的一句反问"}',
    },
    TOOL_DIRECT: {
        "desc": "不查资料，直接回答。用于打招呼、闲聊，以及和海洋无关的通用问题。",
        "args": '{}',
    },
    # 下面两个是"纯函数工具"：不查库、不调模型，进去一个参数出来一个结果。
    # 它们的价值不在"能做模型做不到的事"，而在【把模型爱编的那部分事实挪出来】——
    # 让 1.5B 记住"1 节 = 1.852 km/h"就是让它在编（它会给你一个很像真的错数）。
    TOOL_CONVERT: {
        "desc": "把数值从一个单位换算成另一个单位。用户问『X 相当于多少 Y』"
                "『换算一下』这类问题时用它，不要自己背换算系数。支持长度、速度、"
                "质量、温度、时间、面积、体积、压力、比例、角度；单位写中文"
                "（节、海里、摄氏度）或英文缩写（kn、nmi、C）都行。",
        "args": '{"value": 20, "from_unit": "节", "to_unit": "km/h"}',
    },
    TOOL_OCEAN: {
        "desc": "查询海洋数仓的分析结果（ADS 层）。凡是问海洋温度、盐度、渔船数量、"
                "渔船类型、船旗国、温度/盐度剖面的**统计数字或趋势**，一律用它，不要凭记忆编。"
                "metric 只能取：temperature（海温年度趋势）、vessel_size（渔船规模年度变化）、"
                "vessel_type（渔船类型分布）、flag（船旗国前 20）、temp_profile（温度剖面分层）、"
                "salinity_profile（盐度剖面分层）。"
                "start_year/end_year 只对 temperature 和 vessel_size 有效，可省略。",
        "args": '{"metric": "temperature", "start_year": 2018, "end_year": 2022}',
    },
    TOOL_VM: {
        "desc": "查 hadoop1 虚拟机本身的状态（会真的 SSH 连进去执行一条只读命令）。"
                "凡是问『虚拟机开了吗』『机器还剩多少内存/磁盘』『Hadoop 进程在不在』"
                "『HDFS 用了多少』，一律用它，不要凭印象编。"
                "section 只能取：overview（总览，默认）、memory（内存）、disk（磁盘）、"
                "services（Hadoop 进程）、hdfs（HDFS 用量）。它只能看，不能改任何东西。",
        "args": '{"section": "overview"}',
    },
    TOOL_UPLOAD: {
        "desc": "读取用户上传文件的**某一段行**（分页）。只在这个文件行数很多、"
                "而用户问的内容在预览那 5 行之外时才用它。"
                "★ file_id 是文件卡上『file_id：』后面那串 12 位十六进制，**不是文件名**"
                "（写文件名一定失败）；也不要把路径写进去。"
                "offset 从 0 开始（第 1 行是 offset=0），limit 是一次读几行，默认 50、最多 200。"
                "只能读这次会话里上传过的文件。一次读不完就再读下一段，最多再读两次。",
        "args": '{"file_id": "文件卡上的 file_id", "offset": 0, "limit": 50}',
    },
    TOOL_FILTER: {
        "desc": "在用户上传的文件里**按某一列的值筛行**（比如『所有青岛的航次』）。"
                "★ file_id 用法同 read_upload（文件卡上那串，不是文件名）；"
                "column 必须是文件卡『列：』里的列名原文；value 是要找的值。"
                "数字列按数值相等比（4500 能命中 4500.0），文字列按包含比。"
                "limit 默认 50、最多 200；结果里带行号，想看上下文再用 read_upload 翻到那一行之后。",
        "args": '{"file_id": "文件卡上的 file_id", "column": "港口", "value": "青岛", "limit": 50}',
    },
    TOOL_CHART: {
        "desc": "把海洋 ADS 指标画成一张图（前端会在回答下方显示图表）。"
                "用户说『画个图』『画一张趋势图』『可视化一下』『用图看』时用它。"
                "metric 只能取：temperature（海温年度趋势）、vessel_size（渔船规模变化）、"
                "vessel_type（渔船类型分布）、flag（船旗国 Top20）、"
                "temp_profile（温度剖面分层）、salinity_profile（盐度剖面分层）。"
                "★ 它自己会取数，不需要先 search_knowledge；一次回答只画一张。",
        "args": '{"metric": "temperature"}',
    },
    TOOL_CALCULATE: {
        "desc": "算一个纯数字的算式（支持 + - * / // % ** 和括号）。涉及多位数的"
                "乘除、百分比、几次方时用它，不要心算。只能算数字，不能带单位或文字。",
        "args": '{"expression": "3.6e8 * 3.8"}',
    },
    TOOL_BIGDATA_PROCESS: {
        "desc": "把**这次上传的表格文件**提交到大数据仓库，后台执行 "
                "ODS -> DWD -> DWS -> ADS 四层处理。它**立即返回 job_id**，不会等十几分钟。"
                "用户说『把这个文件跑一遍』『入仓』『跑大数据流程』『做四层处理』时用它。"
                "file_id 必须用文件卡上的那串；一次只处理一个工作表，多工作表会被拒绝。"
                "任务失败后用户说『重试』时传 retry=true；排队/执行中的任务不会被重复提交。",
        "args": '{"file_id": "文件卡上的 file_id", "dataset_id": "可选，不填自动生成 upload_<file_id>", "retry": false}',
    },
    TOOL_BIGDATA_STATUS: {
        "desc": "查大数据任务的真实进度：排队 / 注册 / ODS / DWD / DWS / ADS / 完成 / 失败。"
                "用户问『跑完了吗』『进度如何』『刚才那个任务呢』时用它。"
                "job_id 来自 bigdata_process；记不住就传 file_id 或 dataset_id。"
                "任务完成后，返回里会直接带 ADS 摘要，不必再查一次。",
        "args": '{"job_id": "bg_开头的任务号（可选）", "file_id": "文件卡上的 file_id（可选）", "dataset_id": "upload_xxx（可选）"}',
    },
    TOOL_BIGDATA_RESULT: {
        "desc": "查一个**已经处理完成**的数据集的 ADS 结果。默认 section=digest，"
                "返回 900 字内的分析摘要（行数/列数/空值率/异常列/前 3 列画像/每列 Top3），"
                "足够直接下结论。需要更细时再分次取：section=quality（列质量前 10）、"
                "section=top（每列 Top 值）、section=column 且给 column=<列名>（单列统计+Top 值）。"
                "column 必须用文件卡『列：』里的列名原文。"
                "dataset_id 来自 bigdata_process 或 bigdata_status；没跑完会拒绝。",
        "args": '{"dataset_id": "upload_xxxxxx", "section": "digest", "column": "可选，仅 section=column 时用"}',
    },
}


PURE_TOOLS = {
    TOOL_OCEAN: ocean_db.ocean_metric,
    TOOL_VM: vm_ops.vm_status,
    TOOL_UPLOAD: upload_store.read_slice,
    TOOL_FILTER: upload_store.filter_rows,
    TOOL_CHART: ocean_charts.metric_chart_text,
    TOOL_CONVERT: agent_tools.convert_units,
    TOOL_CALCULATE: agent_tools.calculate,
    TOOL_BIGDATA_PROCESS: bigdata_jobs.process_upload,
    TOOL_BIGDATA_STATUS: bigdata_jobs.job_status,
    TOOL_BIGDATA_RESULT: bigdata_jobs.dataset_result,
}

