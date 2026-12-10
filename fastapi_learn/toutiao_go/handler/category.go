package handler

import (
	"net/http" // 为了用 http.StatusOK / http.StatusInternalServerError，比裸写 200/500 可读

	"github.com/gin-gonic/gin"

	"toutiao_go/db"    // 你的 module 名是 toutiao_go，所以路径是 模块名/目录名
	"toutiao_go/model" // 用 model.Category
)

// GetCategories GET /api/news/categories —— 留给你写
//
// 需求：查出 news_category 全部记录，按 id 升序，拼成 JSON 返回
//
// 会用到的 API（都是 Go 标准库 database/sql 的）：
//
//	db.Conn.Query("SELECT id, name FROM news_category ORDER BY id")
//	    返回两个值：rows（结果集）和 err。Go 里必须两个都接，不能只接一个
//	defer rows.Close()
//	    函数结束时关闭结果集，漏了会把连接池占满
//	rows.Next()
//	    游标往下走一行，还有数据返回 true，走完了返回 false
//	rows.Scan(&item.ID, &item.Name)
//	    把当前行第 1、2 列的值写进结构体。必须传指针，否则写不进去
//	循环结束后最好再检查一次 rows.Err()，判断是不是中途出错了
//
// 返回体（和 Python 后端保持一致）：
//
//	{"code":200, "message":"ok", "data":[{"id":1,"name":"头条"}, ...]}
//
// 出错时（http.StatusInternalServerError 就是 500）：
//
//	c.JSON(http.StatusInternalServerError, gin.H{"code":500, "message":err.Error()})
//
// 容易踩的坑：
//  1. import 里要自己补 net/http、"toutiao_go/db"、"toutiao_go/model"
//  2. list 要用 make([]model.Category, 0) 初始化，直接 var list []T 的话
//     空结果会被序列化成 null，前端拿到会报错
//
// =================================================================================
// listCategories 查全部分类。
// 小写开头 = 只在本包可见，但 news.go 里可以直接调（同属 handler 包）。
// 返回 (数据, 错误) 是 Go 的惯例：结果在前，error 永远放最后一个。
func listCategories() ([]model.Category, error) {
	// ① 发 SQL。Query 返回两个值，Go 里必须两个都接住，不能只接一个
	rows, err := db.Conn.Query("SELECT id, name FROM news_category ORDER BY id")
	if err != nil {
		return nil, err
	}

	// ② 立刻挂 defer：保证函数无论怎么退出（正常 return 还是中途 return）都会关闭结果集。
	//    漏了这行，连接一直不归还，池子里 20 条用完后第 21 个请求会永久卡住
	defer rows.Close()

	// ③ 建空切片。必须用 make，不能用 var list []model.Category
	//    因为后者零值是 nil，序列化成 JSON 会变成 null，前端 list.map() 直接报错
	list := make([]model.Category, 0, 8) // 第二个参数 0 是长度，第三个 8 是预分配容量（8 个分类，纯优化）

	// ④ Next() 每次把游标往下移一行：还有数据返回 true，读完了返回 false
	for rows.Next() {
		var item model.Category

		if err := rows.Scan(&item.ID, &item.Name); err != nil {
			return nil, err
		}

		list = append(list, item)
	}

	if err := rows.Err(); err != nil {
		return nil, err
	}
	return list, nil
}

func GetCategories(c *gin.Context) {
	// TODO: 你来写
	list, err := listCategories()
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{
			"code":    500,
			"message": err.Error(),
			"data":    nil,
		})
		return
	}
	c.JSON(http.StatusOK, gin.H{
		"code":    200,
		"message": "ok",
		"data":    list,
	})
}
