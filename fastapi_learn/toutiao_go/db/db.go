package db

import (
	"database/sql"
	"fmt"
	"os"

	// 下划线导入：只为了执行它的 init() 注册 mysql 驱动，代码里不直接用这个包
	_ "github.com/go-sql-driver/mysql"
)

// Conn 全局连接池，其它包通过 db.Conn 直接用
var Conn *sql.DB

// Init 初始化连接池。dsn 走环境变量 MYSQL_DSN，没设就用本地默认值
func Init() error {
	dsn := os.Getenv("MYSQL_DSN")
	if dsn == "" {
		dsn = "root:@tcp(127.0.0.1:3306)/news_app?charset=utf8mb4&parseTime=true&loc=Local"
	}

	var err error
	Conn, err = sql.Open("mysql", dsn)
	if err != nil {
		return fmt.Errorf("sql.Open: %w", err)
	}

	// 连接池参数：最多 20 个连接，空闲保持 10 个
	Conn.SetMaxOpenConns(20)
	Conn.SetMaxIdleConns(10)

	// sql.Open 只是建池子不会真连，Ping 才是真的连一次
	if err = Conn.Ping(); err != nil {
		return fmt.Errorf("ping 数据库失败: %w", err)
	}
	return nil
}

func Close() {
	if Conn != nil {
		_ = Conn.Close()
	}
}
