# -*- coding: utf-8 -*-
"""Jinja2 模板环境 —— 指向 web/（index.html + _frag_*.html）。

★ 启动目录不同不该导致 500，所以目录用绝对路径（来自 config.WEB_DIR）。
"""
from fastapi.templating import Jinja2Templates

from app.config import WEB_DIR

templates = Jinja2Templates(directory=str(WEB_DIR))
