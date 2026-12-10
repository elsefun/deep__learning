package main

import (
	"log"

	"toutiao_go/db"
	"toutiao_go/router"
)

func main() {
	// 1. 先连数据库（连不上就别启动，省得接口全 500）
	if err := db.Init(); err != nil {
		log.Fatalf("数据库连接失败: %v", err)
	}
	defer db.Close()

	// 2. 组装路由
	r := router.Setup()

	// 3. 起服务（8080，避开你 Python 后端的 8000）
	log.Println("服务已启动: http://127.0.0.1:8080")
	if err := r.Run(":8080"); err != nil {
		log.Fatalf("服务启动失败: %v", err)
	}
}
