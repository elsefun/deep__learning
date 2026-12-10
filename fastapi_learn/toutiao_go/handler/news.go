package handler

import (
	"database/sql"
	"errors"
	"net/http"
	"strconv" // Atoi 在这里面

	"github.com/gin-gonic/gin"

	"toutiao_go/db"    // 用 db.Conn
	"toutiao_go/model" // 用 model.News
)

// ListNews GET /api/news/list  —— 这一屏留给你写（明天的主线任务）
//
// 目标：和 Python 后端 GET /api/news/list 行为一致
// 入参（query string）：
//
//	page     第几页，默认 1
//	pageSize 每页多少，默认 10
//	categoryId 可选，按分类过滤
//
// 步骤提示：
//  1. c.DefaultQuery("page", "1") 拿参数，用 strconv.Atoi 转 int（会返回两个值：值, err）
//  2. 先查总数：SELECT COUNT(*) FROM news WHERE (?=0 OR category_id=?)
//  3. 再查当页：SELECT id,title,description,image,author,category_id,views,publish_time
//     FROM news WHERE (?=0 OR category_id=?)
//     ORDER BY publish_time DESC LIMIT ? OFFSET ?
//  4. rows.Scan(...) 填进 []model.News
//  5. 返回 {code, message, data:{total, list, hasMore}}
//
// 写完把下面这块 TODO 换成真代码，路由已经在 router.go 里挂好了
// 分页的上下限，写成常量免得代码里到处出现魔法数字
const (
	defaultPageSize = 10
	maxPageSize     = 50 // 防止前端传 pageSize=99999 一次把 403 条全拉走
)

// ListNews GET /api/news/list?page=1&pageSize=10&categoryId=1
func ListNews(c *gin.Context) {
	// ① 取参数。DefaultQuery：没传就返回默认值，所以拿到的永远不是空串
	//    Atoi 返回两个值（int, error），Go 里必须两个都接
	page, err := strconv.Atoi(c.DefaultQuery("page", "1"))
	if err != nil || page < 1 {
		page = 1 // 传了脏数据（比如 page=abc）就退回第 1 页，不报错
	}
	pageSize, err := strconv.Atoi(c.DefaultQuery("pageSize", "10"))
	if err != nil || pageSize < 1 {
		pageSize = defaultPageSize
	}
	if pageSize > maxPageSize {
		pageSize = maxPageSize
	}
	// ② categoryId 是可选的：不传 / 传 0 都表示「全部」
	//    这里故意忽略 error，因为传了脏数据当 0 处理就够了，没必要报错
	categoryID, _ := strconv.Atoi(c.DefaultQuery("categoryId", "0"))
	// ③ 拼 WHERE 和参数。
	//    args 是「待填进 ? 的值」，顺序必须和 SQL 里 ? 出现的顺序完全一致
	where := ""
	args := []any{} // any 就是 interface{} 的别名，Go 1.18 之后可以这么写
	if categoryID > 0 {
		where = " WHERE category_id = ?"
		args = append(args, categoryID)
	}
	// ④ 先查总数。QueryRow 只取一行，Scan 把那一列写进 &total
	//    注意 args... 那三个点：把切片展开成不定参数，跟 Python 的 *args 一样
	countSQL := "SELECT COUNT(*) FROM news" + where
	var total int
	if err := db.Conn.QueryRow(countSQL, args...).Scan(&total); err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{
			"code": 500, "message": err.Error(), "data": nil,
		})
		return // ★ 必须 return，不然会继续往下执行，二次写响应头报错
	}
	// ⑤ 再查当页。
	//    COALESCE(col,'') 是把 NULL 变成空串 —— 这一步不能省，看下面坑点 1
	listSQL := "SELECT id, title, COALESCE(description,''), COALESCE(image,''), COALESCE(author,'')," +
		" category_id, views, publish_time" +
		" FROM news" + where +
		" ORDER BY publish_time DESC LIMIT ? OFFSET ?"
	offset := (page - 1) * pageSize
	args = append(args, pageSize, offset) // ★ 顺序：先 LIMIT 后 OFFSET，和 SQL 里 ? 的顺序对齐

	rows, err := db.Conn.Query(listSQL, args...)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{
			"code": 500, "message": err.Error(), "data": nil,
		})
		return
	}
	defer rows.Close() // ★ 漏了这行，20 个请求后连接池耗尽，后面全部永久卡死

	// ⑥ 建空切片。用 make，不用 var list []model.News（后者是 nil，序列化成 null）
	list := make([]model.News, 0, pageSize)

	for rows.Next() {
		var item model.News
		// Scan 的参数必须全是 &（指针），因为要给变量写值
		// 列的个数和顺序必须和上面 SELECT 一一对应，多一个少一个都会报错
		if err := rows.Scan(
			&item.ID, &item.Title, &item.Description,
			&item.Image, &item.Author,
			&item.CategoryID, &item.Views, &item.PublishTime,
		); err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{
				"code": 500, "message": err.Error(), "data": nil,
			})
			return
		}
		list = append(list, item)
	}

	// ⑦ 循环结束后再查一次 Err()，看是不是中途出错了（比如连接断了）
	if err := rows.Err(); err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{
			"code": 500, "message": err.Error(), "data": nil,
		})
		return
	}

	// ⑧ hasMore：这一页的末尾还没到总数，就说明后面还有
	c.JSON(http.StatusOK, gin.H{
		"code":    200,
		"message": "ok",
		"data": gin.H{
			"total":   total,
			"list":    list,
			"hasMore": page*pageSize < total,
		},
	})
}

// GetNewsDetail GET /api/news/detail/:id
func GetNewsDetail(c *gin.Context) {
	//==============================================================================
	// 先取出id
	id, err := strconv.Atoi(c.Param("id"))
	if err != nil || id < 1 {
		c.JSON(http.StatusBadRequest, gin.H{
			"code": 400, "message": "id 必须是正整数", "data": nil,
		})
		return
	}
	//==============================================================================
	//这里负责查询详细信息
	detailSQL := "SELECT n.id, n.title, n.content, COALESCE(n.image,''), COALESCE(n.author,'')," +
		" n.publish_time, n.category_id, n.views, c.name" +
		" FROM news n" +
		" JOIN news_category c ON n.category_id = c.id" +
		" WHERE n.id = ?"
	var item model.News
	var categoryName string

	row := db.Conn.QueryRow(detailSQL, id)

	err = row.Scan(
		&item.ID, &item.Title, &item.Content,
		&item.Image, &item.Author,
		&item.PublishTime, &item.CategoryID, &item.Views, &categoryName,
	)
	if errors.Is(err, sql.ErrNoRows) {
		c.JSON(http.StatusNotFound, gin.H{
			"code": 404, "message": "新闻不存在", "data": nil,
		})
		return
	}
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{
			"code": 500, "message": err.Error(), "data": nil,
		})
		return
	}
	//==============================================================================
	//这里负责浏览量自增
	updateSQL := "UPDATE news SET views = views + 1 WHERE id = ?"

	_, err = db.Conn.Exec(updateSQL, item.ID)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{
			"code": 500, "message": err.Error(), "data": nil,
		})
		return
	}
	//==============================================================================
	//这里负责同类推荐
	showSQL := "SELECT id, title, COALESCE(author,''), publish_time" +
		" FROM news" +
		" WHERE id != ? AND category_id = ?" +
		" ORDER BY views DESC" +
		" LIMIT 5"
	results, err := db.Conn.Query(showSQL, id, item.CategoryID)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{
			"code":    500,
			"message": "服务器错误",
		})
		return
	}
	defer results.Close()
	related := make([]gin.H, 0, 5)

	for results.Next() {
		var itemrelated model.News

		if err := results.Scan(
			&itemrelated.ID,
			&itemrelated.Title,
			&itemrelated.Author,
			&itemrelated.PublishTime,
		); err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{
				"code":    500,
				"message": "服务器错误",
			})
			return
		}
		related = append(related, gin.H{
			"id":          itemrelated.ID,
			"title":       itemrelated.Title,
			"author":      itemrelated.Author,
			"publishTime": itemrelated.PublishTime.Format("2006-01-02 15:04"),
		})
	}
	if err := results.Err(); err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{
			"code":    500,
			"message": "服务器错误",
		})
		return
	}

	c.JSON(http.StatusOK, gin.H{
		"code":    200,
		"message": "ok",
		"data": gin.H{
			"id":          item.ID,
			"title":       item.Title,
			"content":     item.Content,
			"image":       item.Image,
			"author":      item.Author,
			"publishTime": item.PublishTime.Format("2006-01-02 15:04"),
			"categoryId":  item.CategoryID,
			"category":    categoryName,
			"views":       item.Views,
			"relatedNews": related,
		},
	})
}
