package model

import (
	"encoding/json"
	"time"
)

// News 对应 news 表
// 注意：结构体字段首字母必须大写，否则 json 包读不到（= 导不出）
type News struct {
	ID          int       `json:"id"`
	Title       string    `json:"title"`
	Description string    `json:"description"`
	Content     string    `json:"content,omitempty"` // 列表接口一般不带正文，omitempty 空值就不输出
	Image       string    `json:"image"`
	Author      string    `json:"author"`
	CategoryID  int       `json:"category_id"`
	Views       int       `json:"views"`
	PublishTime time.Time `json:"publish_time"`
}

// MarshalJSON 覆盖默认序列化，把 publish_time 从 RFC3339
// （2024-01-01T08:00:00+08:00）改成 2024-01-01 08:00
// 加了这个方法后，任何地方直接输出 model.News（包括 []model.News）都会走它
func (n News) MarshalJSON() ([]byte, error) {
	// 先起个别名 Alias。如果方法里直接 json.Marshal(n)，
	// 会再次调用 MarshalJSON 自己，无限递归爆栈
	type Alias News
	return json.Marshal(struct {
		Alias
		// 外层这个同名字段会遮蔽内嵌 Alias 里那个 time.Time 类型的 PublishTime，
		// 序列化时优先用外层这个 string
		PublishTime string `json:"publish_time"`
	}{
		Alias:       Alias(n),
		PublishTime: n.PublishTime.Format("2006-01-02 15:04"),
	})
}
