# models/ai_chat.py
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy import Integer, Text, ForeignKey
from models.news import Base
from models.user import User
from datetime import datetime
from sqlalchemy import DateTime


class AIChat(Base):
    __tablename__ = "ai_chat"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey(User.id), index=True)
    message: Mapped[str] = mapped_column(Text, comment="用户提问")
    response: Mapped[str] = mapped_column(Text, comment="AI回答")
    created_at: Mapped[datetime] = mapped_column(DateTime, comment="创建时间", default=datetime.now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, comment="更新时间", default=datetime.now, onupdate=datetime.now)

