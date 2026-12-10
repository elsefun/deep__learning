package handler

import (
	"crypto/rand"
	"database/sql"
	"encoding/hex"
	"errors"
	"net/http" // 为了用 http.StatusOK / http.StatusInternalServerError，比裸写 200/500 可读
	"regexp"

	"time"

	"github.com/gin-gonic/gin"
	"github.com/go-sql-driver/mysql"
	"golang.org/x/crypto/bcrypt"

	// 你的 module 名是 toutiao_go，所以路径是 模块名/目录名
	"toutiao_go/db"
	"toutiao_go/model" // 用 model.Category
)

const bcryptCost = 12

var alphanumRe = regexp.MustCompile("^[a-zA-Z0-9]+$")

type RegisterReq struct {
	Username string `json:"username" binding:"required,min=3,max=20"`
	Password string `json:"password" binding:"required,min=6,max=72"`
}

type LoginReq struct {
	Username string `json:"username" binding:"required"`
	Password string `json:"password" binding:"required"`
}

// 注册
func Register(c *gin.Context) {
	var req RegisterReq

	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{
			"code":    400,
			"message": "参数错误",
		})
		return
	}
	if !alphanumRe.MatchString(req.Password) {
		c.JSON(http.StatusBadRequest, gin.H{
			"code":    400,
			"message": "密码只能包含字母和数字",
		})
		return
	}

	if len(req.Password) > 72 {
		c.JSON(http.StatusBadRequest, gin.H{
			"code":    400,
			"message": "密码长度不能超过72个字符",
		})
		return
	}

	hash, err := bcrypt.GenerateFromPassword([]byte(req.Password), bcryptCost)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{
			"code":    500,
			"message": "密码加密错误",
		})
		return
	}

	insertSQL := "INSERT INTO user (username, password) VALUES (?, ?)"
	result, err := db.Conn.Exec(insertSQL, req.Username, string(hash))
	if err != nil {
		var mysqlErr *mysql.MySQLError
		if errors.As(err, &mysqlErr) && mysqlErr.Number == 1062 {
			c.JSON(http.StatusConflict, gin.H{
				"code":    409,
				"message": "用户名已存在",
			})
			return
		}

		c.JSON(http.StatusInternalServerError, gin.H{
			"code":    500,
			"message": "注册失败" + err.Error(),
		})
		return
	}

	id, err := result.LastInsertId()
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{
			"code":    500,
			"message": "获取用户ID失败",
		})
		return
	}

	c.JSON(http.StatusOK, gin.H{
		"code":    200,
		"message": "注册成功",
		"data": gin.H{
			"id":       id,
			"username": req.Username,
		},
	})

}

func Login(c *gin.Context) {
	var Log LoginReq

	if err := c.ShouldBindJSON(&Log); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{
			"code":    400,
			"message": "参数错误",
		})
		return
	}

	loginSQL := "SELECT id, password FROM user WHERE username = ?"
	var user model.User
	result := db.Conn.QueryRow(loginSQL, Log.Username)
	err := result.Scan(&user.ID, &user.Password)

	if errors.Is(err, sql.ErrNoRows) {
		c.JSON(http.StatusUnauthorized, gin.H{
			"code":    401,
			"message": "用户名或密码错误",
		})
		return
	}
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{
			"code":    500,
			"message": "登录失败",
		})
		return
	}
	if err := bcrypt.CompareHashAndPassword([]byte(user.Password), []byte(Log.Password)); err != nil {
		c.JSON(http.StatusUnauthorized, gin.H{"code": 401, "message": "用户名或密码错误"})
		return
	}
	token, err := issueToken(user.ID)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{
			"code":    500,
			"message": "生成Token 失败",
		})
		return
	}
	c.JSON(http.StatusOK, gin.H{
		"code":    200,
		"message": "登录成功",
		"data": gin.H{
			"token": token,
			"userInfo": gin.H{
				"id":       user.ID,
				"username": Log.Username,
			},
		},
	})
}

func issueToken(userID int) (string, error) {
	// 生成 token
	// 1. 构造 payload
	// 2. 构造 token
	// 3. 返回 token
	buf := make([]byte, 32)
	if _, err := rand.Read(buf); err != nil {
		return "", err
	}
	token := hex.EncodeToString(buf)
	expireAt := time.Now().Add(7 * 24 * time.Hour)
	updateTokenSQL := "UPDATE user_token SET token = ?, expires_at = ? WHERE user_id = ?"

	res, err := db.Conn.Exec(updateTokenSQL, token, expireAt, userID)
	if err != nil {
		return "", err
	}
	n, err := res.RowsAffected()
	if err != nil {
		return "", err
	}
	if n == 0 {
		insertTokenSQL := "INSERT INTO user_token (user_id, token, expires_at) VALUES (?, ?, ?)"
		if _, err := db.Conn.Exec(
			insertTokenSQL,
			userID, token, expireAt,
		); err != nil {
			return "", err
		}
	}
	return token, nil
}
