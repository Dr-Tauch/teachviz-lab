# TeachViz Lab

这是一个面向数据挖掘与机器学习课程辅助教学的可视化网站。

## 1. 安装依赖

```bash
pip install -r requirements.txt
```

## 2. 配置通义千问 AI 助手

在项目根目录新建 `.env` 文件，可直接复制 `.env.example` 后修改：

```env
DASHSCOPE_API_KEY=你的通义千问APIKey
DASHSCOPE_COMPATIBLE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions
DASHSCOPE_MODEL=qwen-plus
```

说明：
- 当前版本已默认适配阿里云百炼的 OpenAI 兼容接口。
- 启动网站后，右下角的 `Qwen AI 助手` 就可以直接使用。
- 若你更换模型，可把 `DASHSCOPE_MODEL` 改成你已开通的模型名，例如 `qwen-plus`。

## 3. 启动项目

```bash
python run.py
```

## 4. 功能说明

- 首页展示全部模型，支持搜索跳转与模型导航下拉菜单
- 详情页支持参数调节、图表生成、代码同步展示、本地 CSV 上传
- 右下角 AI 助手已接入通义千问，可用于：
  - 解释模型原理
  - 比较模型差异
  - 生成课堂讲解思路
  - 帮助组织答辩表达

## 5. 注意事项

- API Key 不建议写在前端文件中。
- 当前实现通过 Flask 后端代理请求通义千问接口，更安全。
- 若接口调用失败，请优先检查 API Key、账户额度、模型名称和网络连接。


## 6. 一键部署到 Render（推荐）

本项目已补充以下部署文件：
- `wsgi.py`
- `render.yaml`
- `Procfile`
- `requirements.txt` 中已加入 `gunicorn`

### 方式 A：最简单（GitHub + Render）
1. 把整个项目上传到一个 GitHub 仓库。
2. 登录 Render，点击 **New > Web Service**。
3. 连接你的 GitHub 仓库。
4. Render 会自动识别 `render.yaml`，直接创建服务。
5. 首次部署完成后，会生成一个 `onrender.com` 域名。

### 方式 B：手动填写
如果没有自动识别，手动填写：
- Build Command：`pip install -r requirements.txt`
- Start Command：`gunicorn wsgi:app`

### 说明
- 免费实例 15 分钟无访问会休眠，再次打开会有约一分钟冷启动。
- 本项目如果使用 AI 接口，请在 Render 后台的 **Environment** 中补充对应环境变量。
