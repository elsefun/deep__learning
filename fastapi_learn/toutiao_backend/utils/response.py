from fastapi.responses import  JSONResponse
from fastapi.encoders import jsonable_encoder

def success_response(data = None, message: str = "响应成功"):
    content = {
        "code": 200,
        "message": message,
        "data": data
    }
    # 目标：把任何的Fastapi、Pydantic、ORm对象都要正常响应 -- code, message, data
    return JSONResponse(content=jsonable_encoder(content))
