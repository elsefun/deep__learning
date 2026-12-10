import bcrypt


# 密码加密
def get_password_hash(password: str) -> str:
    # bcrypt 只处理前 72 字节，超长部分先截断，避免报错
    return bcrypt.hashpw(password.encode("utf-8")[:72], bcrypt.gensalt()).decode("utf-8")


# 密码校验（登录时会用到）
def verify_password(plain_password: str, hashed_password: str) -> bool:
    return bcrypt.checkpw(plain_password.encode("utf-8")[:72], hashed_password.encode("utf-8"))
