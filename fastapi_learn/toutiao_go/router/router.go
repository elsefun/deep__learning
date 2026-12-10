package router

import (
	"github.com/gin-gonic/gin"

	"toutiao_go/handler"
)

// Setup 注册所有路由，返回 *gin.Engine
func Setup() *gin.Engine {
	r := gin.Default() // 自带 Logger + Recovery 中间件

	// 健康检查
	r.GET("/ping", func(c *gin.Context) {
		c.JSON(200, gin.H{"msg": "pong"})
	})

	// 新闻模块，和 Python 后端保持同样的路径
	api := r.Group("/api/news")
	{
		api.GET("/categories", handler.GetCategories) // 已实现，可直接跑
		api.GET("/list", handler.ListNews)            // 已实现
		api.GET("/detail/:id", handler.GetNewsDetail)
	}

	//用户模块
	user := r.Group("/api/user")
	{
		user.POST("/register", handler.Register)
		user.POST("/login", handler.Login)

	}

	return r
}
