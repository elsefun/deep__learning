# -*- coding: utf-8 -*-
"""Ocean_chat 应用包（2026-12 重构后的骨架）。

    app/
      config.py          全局常量（只 import pathlib，谁都能安全 import）
      runtime.py         进程级单例：会话 / 记忆 / 画像 + 启动期绑定的 client/embedding
      templates.py       Jinja2 环境（唯一一份）
      web.py             ndjson 编码 / 卡片渲染 / 开关解析 / uid
      api_deps.py        端点共用依赖（routers 只写端点本身）

      middleware/
        uid.py           认人（cookie → request.state.uid）

      agent/
        router.py        工具说明书 → 提示词；一次模型调用 → 决策（校验/兜底/留痕）
        history.py       给模型看的短历史（消息列表 / 压平文本）
        observation.py   观察摘要、多步合并、动作块渲染
        guard.py         ask_user 额度守卫
        loop.py          ReAct 循环本体（十个 exit）
        tools/
          registry.py    TOOLS + PURE_TOOLS（单一数据源）
          runner.py      run_tool / run_tool_sync（含 gather_only 短路）

      services/
        generation.py    调模型、打日志、深度思考、收尾
        retrieval.py     rag_pipeline（双路 + BM25 补料 + 精排 + 拼份 + 裁剪）
        memory.py        长期记忆：抽 / 召回 / 让路
        profile.py       用户画像：抽 / 注入 / 面板分组
        turns.py         轮次落盘 + 历史裁剪

      routers/
        pages.py chat.py think.py session.py profile.py upload.py bigdata.py charts.py

依赖方向是单向的：routers → services / agent → core / ingest / engines。
任何一层都不许反向 import main_web（入口只做装配）。
"""
