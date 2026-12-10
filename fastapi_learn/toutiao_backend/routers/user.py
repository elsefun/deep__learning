from fastapi import HTTPException
from fastapi import APIRouter
from sqlalchemy.ext.asyncio import AsyncSession
from config.db_conf import get_db
from fastapi import Depends
from schemas.user import UserRequest
from crud import user
from starlette import status
from utils.response import success_response
from schemas.user import UserInfoBase,UserRequest,UserAuthResponse,UserInfoResponse, UserUpdateRequest, UserPasswordUpdateRequest
from utils import auth
from models.user import User




router = APIRouter(prefix="/api/user", tags=["user"])


@router.post("/register")
# 注册逻辑：验证用户是否存在 -- 创建用户 -- 生成 token -- 响应结果
async def register(user_data: UserRequest, db: AsyncSession = Depends(get_db)):
    # 验证用户是否存在（传的是用户名字符串，不能把整个 UserRequest 对象传进去）
    existing_user = await user.get_user_by_username(db, user_data.username)
    if existing_user:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="用户已存在")
    # 创建用户
    created_user = await user.create_user(db, user_data)
    # 生成 token
    token = await user.create_user_token(db, created_user.id)

    # return {
    #     "code": 200,
    #     "message": "用户注册成功",
    #     "data": {
    #         "token": token,
    #         "userInfo": {
    #             "id": created_user.id,
    #             "username": created_user.username,
    #             "bio": created_user.bio,
    #             "avatar": created_user.avatar
    #         }
    #     }
    # }
    response_data = UserAuthResponse(token=token, userInfo=UserInfoResponse.model_validate(created_user))
    return success_response(message="用户注册成功", data=response_data)


@router.post("/login")
# 登录逻辑：验证用户存在 -- 验证密码 -- 生成 token -- 响应结果
async def login(user_data: UserRequest, db: AsyncSession = Depends(get_db)):
    # 验证用户（注意别用 user 当变量名，会把 crud 的 user 模块遮蔽掉）
    found_user = await user.authenticate_user(db, user_data.username, user_data.password)
    if not found_user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="用户不存在或密码错误")
    # 生成 token
    token = await user.create_user_token(db, found_user.id)

    response_data = UserAuthResponse(token=token, userInfo=UserInfoResponse.model_validate(found_user))
    return success_response(message="用户登录成功", data=response_data)

# 获取用户信息
@router.get("/info")
# 查token查用户 -- 封装crud -- 功能整合成一个工具 -- 响应结果
async def get_user_info(user: User = Depends(auth.get_current_user)):
    # 获取用户信息

    return success_response(message="获取用户信息成功", data=UserInfoResponse.model_validate(user))


# 修改用户信息
@router.put("/update")
async def update_user_profile(
        UserUpdate: UserUpdateRequest,
        User_update: User = Depends(auth.get_current_user),
        db: AsyncSession = Depends(get_db)
):
    result = await user.update_user(db, User_update.username, UserUpdate)

    return success_response(message="用户信息更新成功", data=UserInfoResponse.model_validate(result))

# 修改密码
@router.put("/password")
async def update_user_password(
        password_data: UserPasswordUpdateRequest,
        user_update: User = Depends(auth.get_current_user),
        db: AsyncSession = Depends(get_db)
):
    result = await user.update_password(db, user_update, password_data.old_password, password_data.new_password)

    return success_response(message="用户密码更新成功", data=UserInfoResponse.model_validate(result))


