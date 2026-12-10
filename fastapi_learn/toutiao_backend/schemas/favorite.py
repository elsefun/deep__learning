from pydantic import BaseModel, Field, ConfigDict
from typing import Optional
from schemas.base import NewsItemBase
from datetime import datetime


class FavoriteCheckRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)  # 允许用字段名 is_favorite 构造，输出仍走 alias
    is_favorite: bool = Field(..., alias="isFavorite")



class FavoriteAddRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)  # 允许用字段名 news_id 构造，输出仍走 alias
    news_id: int = Field(..., alias="newsId")


class FavoriteNewsItemResponse(NewsItemBase):
    favorite_id: int = Field(alias="favoriteId")
    favorite_time: datetime = Field(alias="favoriteTime")

    model_config = ConfigDict(populate_by_name=True, from_attributes=True)


class FavoriteListResponse(BaseModel):
    list: list[FavoriteNewsItemResponse]
    total: int = Field(..., alias="total")
    has_more:bool = Field(..., alias="hasMore")
    model_config = ConfigDict(populate_by_name=True, from_attributes=True)
