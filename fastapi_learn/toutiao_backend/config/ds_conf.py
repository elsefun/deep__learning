import os

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")   # 系统变量里已有，直接读
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")