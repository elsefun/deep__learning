# toutiao_go

用 Go 复刻 `toutiao_backend` 的练习场。一个 Go 项目可以有多个文件多个包，
`go build` 会把它们焊成单个 exe。

## 现在就能跑

```powershell
cd "F:\deep learning__venv\fastapi_learn\toutiao_go"
go run .

# 另开一个终端
curl http://127.0.0.1:8080/ping
curl http://127.0.0.1:8080/api/news/categories
```

## 目录结构

```
toutiao_go/
├── main.go            入口：连库 -> 注册路由 -> 起服务
├── go.mod             依赖清单（相当于 Python 的 requirements.txt）
├── db/db.go           数据库连接池
├── model/             结构体（相当于 Python 的 Pydantic 模型）
├── handler/           接口处理函数（相当于 Python 的路由函数）
└── router/router.go   路由注册
```

## 明天的任务清单

1. `handler/news.go` 里的 `ListNews` —— 补全新闻列表（含分页 + 分类过滤）
2. 加 `handler/news.go` 的 `GetNewsDetail`，路由 `/api/news/detail`
3. 分类查询加 Redis 缓存（对照 Python 的 `news_cache.get_categories`）
4. 体会一下：Go 里没有 try/except，错误全是 `if err != nil`

## 常用命令

| 命令 | 作用 |
|---|---|
| `go run .` | 编译并运行 |
| `go build -o toutiao.exe .` | 只编译，产出 exe |
| `go mod tidy` | 补齐/清理依赖 |
| `gofmt -w .` | 格式化全部代码（Go 强制统一风格） |
| `go vet ./...` | 静态检查 |
