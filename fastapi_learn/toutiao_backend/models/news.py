from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from datetime import datetime
from sqlalchemy import DateTime
from sqlalchemy import Integer, String, Text
from sqlalchemy import Index
from typing import Optional
from sqlalchemy import ForeignKey



# 基础模型类
class Base(DeclarativeBase):
    # 创建时间
    created_at: Mapped[datetime] = mapped_column(
        DateTime,             # 数据类型
        default=datetime.now, # 默认值
        comment="创建时间"     # 注释
    )
    # 更新时间
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,             # 数据类型
        default=datetime.now, # 默认值
        onupdate=datetime.now,# 更新时的值
        comment="更新时间"     # 注释
    )


# 分类模型类
class Category(Base):
    __tablename__ = "news_category"

    # 分类ID
    id: Mapped[int] = mapped_column(
        Integer,              # 数据类型(整形)
        primary_key=True,     # 主键
        autoincrement=True,   # 自增
        comment="分类ID"       # 注释
    )
    # 分类名称
    name: Mapped[str] = mapped_column(
        String(50),           # 数据类型(字符串，长度为50)
        nullable=False,       # 不允许为空
        unique=True,          # 唯一
        comment="分类名称"     # 注释
    )
    # 排序顺序
    sort_order: Mapped[int] = mapped_column(
        Integer,              # 数据类型(整型)
        default=0,            # 默认值
        nullable=False,       # 不允许为空
        comment="排序顺序"     # 注释
    )
    # 字符串表示
    def __repr__(self) -> str:
        return f"<Category(id={self.id}, name={self.name}, sort_order={self.sort_order})>"

# 新闻模型类
class News(Base):
    __tablename__ = "news"

    # 创建索引：提升查询速度
    __table_args__ = (
        # 创建索引：提升查询速度
        Index("fk_news_category_id", "category_id"),
        Index("idx_publish_time", "publish_time"),
    )

    # 新闻ID
    id: Mapped[int] = mapped_column(
        Integer,              # 数据类型(整型)
        primary_key=True,     # 主键
        autoincrement=True,   # 自增
        comment="新闻ID"       # 注释
    )
    # 标题
    title: Mapped[str] = mapped_column(
        String(255),          # 数据类型(字符串，长度为100)
        nullable=False,       # 不允许为空
        comment="标题"         # 注释
    )
    # 简介
    description: Mapped[Optional[str]] = mapped_column(
        String(500),          # 数据类型(字符串，长度为500 )
        # nullable=False,       # 不允许为空
        comment="简介"         # 注释
    )
    # 新闻内容
    content: Mapped[str] = mapped_column(
        Text,         # 数据类型(字符串，长度为5000)
        nullable=False,       # 不允许为空
        comment="新闻内容"     # 注释
    )
    # 封面图片URl
    image: Mapped[Optional[str]] = mapped_column(
        String(255),          # 数据类型(字符串，长度为255)
        # nullable=False,       # 不允许为空
        comment="封面图片URl"  # 注释
    )
    # 作者
    author: Mapped[Optional[str]] = mapped_column(
        String(50),           # 数据类型(字符串，长度为50)
        # nullable=False,       # 不允许为空
        comment="作者"         # 注释
    )
    # 分类id
    category_id: Mapped[int] = mapped_column(
        Integer,              # 数据类型(整型)
        ForeignKey("news_category.id"),  # 外键
        nullable=False,       # 不允许为空
        comment="分类id"       # 注释
    )
    # 浏览量
    views: Mapped[int] = mapped_column(
        Integer,              # 数据类型(整型)
        default=0,            # 默认值
        nullable=False,       # 不允许为空
        comment="浏览量"       # 注释
    )
    # 发布时间
    publish_time: Mapped[datetime] = mapped_column(
        DateTime,             # 数据类型
        default=datetime.now, # 默认值
        comment="发布时间"     # 注释
    )

    def __repr__(self) -> str:
        return f"<News(id={self.id}, title={self.title}, views={self.views})>"


