from fastapi import Depends, Header, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from config.db_conf import get_db
from crud import user
from starlette import status


# 整合，根据token查需用户
async def get_current_user(
        authorization: str = Header(..., alias="Authorization"),  # Bearer token
        db: AsyncSession = Depends(get_db)
):
    # 兼容 "Bearer xxx" 和裸 token 两种传法
    scheme, _, maybe_token = authorization.partition(" ")
    token = maybe_token.strip() if scheme.lower() == "bearer" else authorization.strip()

    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="缺少令牌",
            headers={"WWW-Authenticate": "Bearer"},
        )

    usr = await user.get_user_by_token(db, token)
    if not usr:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="无效的令牌或令牌已过期")

    return usr
