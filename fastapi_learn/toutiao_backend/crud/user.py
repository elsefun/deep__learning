from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update, delete
from models.user import User, UserToken
from sqlalchemy import func
from schemas.user import UserRequest, UserUpdateRequest
from utils.security import get_password_hash, verify_password
import uuid
from datetime import datetime, timedelta
from fastapi import HTTPException


# 根据用户名查询数据库
async def get_user_by_username(db: AsyncSession, username: str):
    result = await db.execute(select(User).where(User.username == username))
    return result.scalar_one_or_none()

# 创建用户
async def create_user(db: AsyncSession, user_data: UserRequest):
    # 加密密码
    hashed_password = get_password_hash(user_data.password)
    db_user = User(username=user_data.username, password=hashed_password)
    db.add(db_user)
    await db.commit()
    await db.refresh(db_user)
    return db_user

# 生成用户token
async def create_user_token(db: AsyncSession, user_id: int):
    # 生成token + 设置过期时间 -- 查询数据库当前是否有token
    token = str(uuid.uuid4())
    # 设置过期时间
    expires_at = datetime.now() + timedelta(days=7)
    # 检查当前用户是否有token
    result = await db.execute(select(UserToken).where(UserToken.user_id == user_id))
    user_token = result.scalar_one_or_none()
    if user_token:
        # 更新token
        await db.execute(update(UserToken).where(UserToken.user_id == user_id).values(token=token, expires_at=expires_at))
    else:
        # 创建token
        db_token = UserToken(user_id=user_id, token=token, expires_at=expires_at)
        db.add(db_token)
    await db.commit()

    return token

# 验证用户
async def authenticate_user(db: AsyncSession, username: str, password: str):
    user = await get_user_by_username(db, username)
    # 用户不存在
    if not user:
        return None
    # 用户存在，密码错误
    if not verify_password(password, user.password):
        return None
    return user

# 获取当前用户信息
async def get_user_by_token(db: AsyncSession, token: str):
    result_token = await db.execute(select(UserToken).where(UserToken.token == token))
    db_user_token = result_token.scalar_one_or_none()

    if not db_user_token or db_user_token.expires_at < datetime.now():
        return None

    # 按照id继续查
    result_id = await db.execute(select(User).where(User.id == db_user_token.user_id))
    return result_id.scalar_one_or_none()

# 修改用户信息：验证token -- 更新（用户信息） -- 请求体参数 -- 定义pydantic模型 -- 响应结果
async def update_user(db: AsyncSession, user_name: str, user_data: UserUpdateRequest):
    result = await db.execute(update(User).where(User.username == user_name).values(**user_data.model_dump(
        exclude_unset=True,  # 排除未设置的字段
        exclude_none=True   # 排除空值字段
    )))
    await db.commit()

    # 检查更新
    if result.rowcount == 0:
        raise HTTPException(status_code=404, detail="更新请求失败")

    # 获取更新后的用户信息
    updated_user = await get_user_by_username(db, user_name)
    return updated_user

# 修改密码:验证旧密码 -- 新密码加密 -- 更新密码
async def update_password(db: AsyncSession, user:User, old_password: str, new_password: str):
    # 验证旧密码
    if not verify_password(old_password, user.password):
        raise HTTPException(status_code=400, detail="旧密码错误")

    # 新密码加密
    hashed_new_password = get_password_hash(new_password)
    user.password = hashed_new_password
    # 由sqlalchemy更新密码
    db.add(user)
    await db.commit()
    await db.refresh(user)
    return user



