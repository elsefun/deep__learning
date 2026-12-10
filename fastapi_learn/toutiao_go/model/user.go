package model

import (
	"encoding/json"
	"time"
)

// User 对应 user 表
// 表结构（节选，看 SHOW CREATE TABLE 的结果）：
//
//	id          int unsigned  PK AI
//	username    varchar(50)   UNIQUE
//	password    varchar(255)  bcrypt 哈希，$2b$12$ 开头，60 字符
//	nickname    varchar(50)   NULL
//	avatar      varchar(255)  NULL
//	gender      enum('male','female','unknown') DEFAULT 'unknown'
//	bio         varchar(500)  NULL
//	phone       varchar(20)   UNIQUE
//	created_at  timestamp
//	updated_at  timestamp
//
// ★ 两个设计要点：
//  1. Password 打 `json:"-"` —— 序列化时永远跳过这个字段。
//     不这么做，任何一个返回 User 的接口都会把密码哈希吐给前端。
//     （哈希本身不可逆，但泄露了就能被离线爆破，绝对不能出网关）
//  2. 表里允许 NULL 的列（nickname / avatar / bio / phone）这里用 string 接。
//     手写 SQL 时用 COALESCE(col,'') 把 NULL 转成空串，和 handler/news.go 里
//     处理 description / image / author 的做法保持一致。
//     如果直接 SELECT 出 NULL 再 Scan 进 string，会报
//     "converting NULL to string is unsupported"。
type User struct {
	ID        int       `json:"id"`
	Username  string    `json:"username"`
	Password  string    `json:"-"` // ★ 永不输出
	Nickname  string    `json:"nickname"`
	Avatar    string    `json:"avatar"`
	Gender    string    `json:"gender"` // 表里是 enum，Go 侧用 string 接
	Bio       string    `json:"bio"`
	Phone     string    `json:"phone"`
	CreatedAt time.Time `json:"created_at"`
	UpdatedAt time.Time `json:"updated_at"`
}

// MarshalJSON 把两个时间从 RFC3339（2024-01-01T08:00:00+08:00）
// 改成 2024-01-01 08:00，和 News 的处理方式一致。
//
// 套路和 model/news.go 完全一样：先起 Alias 防止无限递归，
// 再用外层同名字段遮蔽内嵌 Alias 里的 time.Time 字段。
func (u User) MarshalJSON() ([]byte, error) {
	type Alias User
	return json.Marshal(struct {
		Alias
		CreatedAt string `json:"created_at"`
		UpdatedAt string `json:"updated_at"`
	}{
		Alias:     Alias(u),
		CreatedAt: u.CreatedAt.Format("2006-01-02 15:04"),
		UpdatedAt: u.UpdatedAt.Format("2006-01-02 15:04"),
	})
}

// UserToken 对应 user_token 表
//
//	id          int unsigned PK AI
//	user_id     int unsigned FK → user.id（ON DELETE CASCADE）
//	token       varchar(255) UNIQUE
//	expires_at  timestamp
//	created_at  timestamp
//
// 这张表说明登录走的是「有状态 token」：
//	登录 → 随机生成一串 token 存库 → 返回给前端
//	每次请求 → 拿 token 查这张表 → 判断存在 + 没过期 → 放行
//
// 好处：能主动踢人（删记录就立刻失效）
// 代价：每次请求多一次 DB 查询
//
// 对比 JWT：JWT 是"签名票据"，服务端不存，验签即可，但没法主动失效。
// 在单实例项目里，有状态 token 更简单也够用。
type UserToken struct {
	ID        int       `json:"id"`
	UserID    int       `json:"user_id"`
	Token     string    `json:"token"`
	ExpiresAt time.Time `json:"expires_at"`
	CreatedAt time.Time `json:"created_at"`
}

// MarshalJSON 同上，统一时间格式
func (t UserToken) MarshalJSON() ([]byte, error) {
	type Alias UserToken
	return json.Marshal(struct {
		Alias
		ExpiresAt string `json:"expires_at"`
		CreatedAt string `json:"created_at"`
	}{
		Alias:     Alias(t),
		ExpiresAt: t.ExpiresAt.Format("2006-01-02 15:04"),
		CreatedAt: t.CreatedAt.Format("2006-01-02 15:04"),
	})
}
