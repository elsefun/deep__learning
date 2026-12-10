import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// https://vite.dev/config/
export default defineConfig({
  plugins: [vue()],

  // 开发服务器：把带 /api 前缀的请求转发给后端 uvicorn（8000 端口）
  server: {
    port: 5173,
    proxy: {
      '/api': {
        // 后端地址。WSL 里的 8000 端口会被自动映射到 Windows 的 127.0.0.1
        target: 'http://127.0.0.1:8000',
        // 改写请求头里的 Host，避免后端把它当成跨域来源
        changeOrigin: true,
      },
    },
  },
})
