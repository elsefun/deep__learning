/**
 * API配置文件
 * 包含API基础URL和AI问答功能所需的API参数
 *
 * 说明：所有地址都改成相对路径（以 / 开头），不再写 http://127.0.0.1:8000。
 * 浏览器只会跟 5173 这个源通信，请求由 vite.config.js 里的 server.proxy 转发到后端，
 * 因此天然同源、不会触发 CORS。上线时由 Nginx 做同样的 /api 转发，这里无需再改。
 */

// API基础URL配置
export const apiConfig = {
  // 留空表示使用相对路径，实际请求形如 /api/news/list
  baseURL: '',
}

export const aiChatConfig = {
  // 走自己的后端转发，key 留在服务端
  apiEndpoint: '/api/ai/chat',

  // 历史记录接口，刷新页面后回填对话
  historyEndpoint: '/api/ai/history',

  // 仅用于界面展示，真正使用的模型由后端决定
  model: 'deepseek-flash'
}
