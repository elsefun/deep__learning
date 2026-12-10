import traceback

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from starlette import status
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import Request

# 开发模式：返回详细错误信息
# 生产模式：返回简化错误信息
DEBUG_MODE = True  # 教学项目保持开启


async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    """
    处理 HTTPException 异常
    """
    # HTTPException 通常是业务逻辑主动抛出的，data 保持 None
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "code": exc.status_code,
            "message": exc.detail,
            "data": None
        },
        headers=getattr(exc, "headers", None),
    )


async def integrity_error_handler(request: Request, exc: IntegrityError):
    """
    处理数据库完整性约束错误
    """
    error_msg = str(exc.orig)

    # 判断具体的约束错误类型
    if "for key 'user.username'" in error_msg:
        detail = "用户名已存在"
    elif "for key 'user.phone'" in error_msg:
        detail = "手机号已注册"
    elif "FOREIGN KEY" in error_msg:
        detail = "关联数据不存在"
    elif "cannot be null" in error_msg:
        detail = "必填字段不能为空"
    else:
        detail = "数据约束冲突，请检查输入"

    # 开发模式下返回详细错误信息
    error_data = None
    if DEBUG_MODE:
        error_data = {
            "error_type": "IntegrityError",
            "error_detail": error_msg,
            "path": str(request.url)
        }

    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={
            "code": 400,
            "message": detail,
            "data": error_data
        }
    )


async def sqlalchemy_error_handler(request: Request, exc: SQLAlchemyError):
    """
    处理 SQLAlchemy 数据库错误
    """
    # 开发模式下返回详细错误信息
    error_data = None
    if DEBUG_MODE:
        error_data = {
            "error_type": type(exc).__name__,
            "error_detail": str(exc),
            # 格式化异常信息为字符串，方便日志记录和调试
            "traceback": traceback.format_exc(),
            "path": str(request.url)
        }

    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "code": 500,
            "message": "数据库操作失败，请稍后重试",
            "data": error_data
        }
    )


async def general_exception_handler(request: Request, exc: Exception):
    """
    处理所有未捕获的异常
    """
    # 开发模式下返回详细错误信息
    error_data = None
    if DEBUG_MODE:
        error_data = {
            "error_type": type(exc).__name__,
            "error_detail": str(exc),
            # 格式化异常信息为字符串，方便日志记录和调试
            "traceback": traceback.format_exc(),
            "path": str(request.url)
        }

    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "code": 500,
            "message": "服务器内部错误",
            "data": error_data
        }
    )


async def validation_error_handler(request: Request, exc: RequestValidationError):
    """
    处理参数校验失败（422）
    """
    errors = exc.errors()
    # 压成一句人话：username: Field required
    messages = []
    for err in errors:
        loc = " -> ".join(str(item) for item in err.get("loc", []) if item != "body")
        messages.append(f"{loc}: {err.get('msg')}" if loc else str(err.get("msg")))
    detail = "; ".join(messages) if messages else "参数校验失败"

    error_data = None
    if DEBUG_MODE:
        # 只保留可序列化的字段，丢掉 ctx（里面可能是异常对象）
        error_data = {
            "errors": [
                {
                    "type": err.get("type"),
                    "loc": list(err.get("loc", [])),
                    "msg": err.get("msg"),
                    "input": err.get("input"),
                }
                for err in errors
            ],
            "path": str(request.url)
        }

    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={
            "code": status.HTTP_422_UNPROCESSABLE_CONTENT,
            "message": detail,
            "data": error_data
        }
    )


def register_exception_handlers(app):
    """
    注册异常处理
    :param app: FastAPI 应用实例
    :return: None
    """
    # 注册 HTTPException 异常处理（用 starlette 的父类，才能覆盖框架自己抛的 404/405）
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    # 注册参数校验失败（422）异常处理
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    # 注册 IntegrityError 异常处理
    app.add_exception_handler(IntegrityError, integrity_error_handler)
    # 注册 SQLAlchemyError 异常处理
    app.add_exception_handler(SQLAlchemyError, sqlalchemy_error_handler)
    # 注册一般异常处理
    app.add_exception_handler(Exception, general_exception_handler)
