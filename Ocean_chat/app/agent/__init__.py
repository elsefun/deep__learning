# -*- coding: utf-8 -*-
"""agent 层：路由、工具、循环。

    router.py       工具说明书 → 提示词；一次模型调用 → 决策
    history.py      给模型看的"短历史"（两条路：消息列表 / 压平文本）
    observation.py  循环里的观察摘要、合并、动作块渲染
    tools/          工具注册表与实现
    loop.py         ReAct 循环本体
"""
