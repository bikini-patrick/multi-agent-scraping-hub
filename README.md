# Multi-Agent Scraping Hub（多智能体协同商品采集中枢）

基于 **`LangGraph` + `DrissionPage` + `httpx/BS4` + `SQLite`** 构建的独立四阶段多智能体商品数据采集、详情页 SKU 深采与交叉核价框架，支持 **通义千问 Qwen / DeepSeek / 本地及局域网 Ollama** 驱动。

---

## 核心特性

1. **四阶段多智能体协同拓扑（实时可视化 + Token 级流式交互流）**
   - **① `Supervisor` 总指挥**（`agents/supervisor.py`）：解析商品规格、目标单位与采购量级（打样 / 小批 / 大宗），检查 SQLite 12h 缓存并并发派单。
   - **② `Workers` 异构并发采集组**：
     - 联网广域检索（`agents/worker_search.py`）与公开 B2B 行情抓取（`agents/worker_public.py`）；
     - 1688 / 淘宝 / 京东常驻浏览器并行采集（`tools/browser_pool.py` + `agents/worker_browser.py`），内置 **零 Token 原生 DOM + 内嵌 SSR JSON 提取器**（`tools/hybrid_extractors.py`）；
     - 陌生商城首页自主探索（`tools/site_explorer.py`）。
   - **③ `Inspector` 详情页深采智能体**（`agents/worker_detail.py`）：点进高匹配候选详情页，解析 1688 `__INIT_DATA` / `skuMap`、淘宝 `TShop.Setup` 多规格价格矩阵、单件净重（kg）与数量阶梯价，自动避开引流小样陷阱。
   - **④ `Verifier` 审核与归档智能体**（`agents/verifier.py` + `storage_hub.py`）：按采购量匹配阶梯单价、核验起订量（MOQ）、统一换算目标单价、3 倍中位数剔除离群价并写入历史价格序列。
2. **采集前登录态持久化**
   - 内置「平台登录」管理面板，支持手动扫码登录 1688 / 淘宝 / 京东；登录 Cookie 通过 Windows DPAPI 加密持久化存储，关闭浏览器或重启服务无需重复登录（严格合规人机协同，绝不自动绕过验证码）。
3. **Excel / CSV 采购清单批量核价、断点续采 & 专业 `.xlsx` 采购比价报表导出**
   - 支持直接拖拽上传 `.xlsx` / `.csv`（兼容中文 Excel GBK 与 UTF-8）或粘贴表格，逐项流式核价并落盘断点，暂停或中断后可一键断点续采；
   - 支持一键导出双工作表专业 **Excel (`.xlsx`) 采购比价报表**（`tools/xlsx_exporter.py`，零第三方重依赖）：
     - **Sheet 1 `采购核价汇总`**：自带 Excel 实时金额计算公式（`ROUND(采购量*单价, 2)` 与底部 `SUM` 合计行）、首行冻结、表头筛选、历史涨跌幅与首选货源直达超链接，且导出的工作表可直接再次拖入系统复核；
     - **Sheet 2 `全渠道比价明细`**：完整保留各渠道核验排名、SKU 规格、命中阶梯、MOQ 匹配高亮及可点击货源链接。
4. **重点原料常驻盯盘看板、无人值守定时巡检 & 价格异动推送**
   - 支持一键将核价商品加入盯盘清单（可设单品**目标抄底价**），展示涨跌幅与原生 SVG 历史价格走势曲线；
   - 内置常驻定时巡检调度器（`tools/monitor_scheduler.py`），支持按**每日固定时间**（如 `09:00`）或**固定间隔小时**无头静默刷新全部盯盘行情；
   - 当发现超阈值大幅降价（抄底信号）、跌破目标价或异常涨价时，自动通过 **企业微信 / 钉钉（支持 `SEC...` 加签）/ 飞书（互动卡片 + 签名校验）/ 自定义 JSON Webhook**（`tools/webhook_notifier.py`）推送预警日报与货源直达链接。
5. **局域网团队共享访问 & 口令保护**
   - 支持一键以局域网共享模式启动（双击 `启动局域网共享服务.cmd` 或 `python web_server.py --host 0.0.0.0`），自动探测并展示本机局域网访问地址（`http://192.168.x.x:8790/`）；
   - 团队成员在自己电脑浏览器打开即可共用服务器的本地/云端大模型、已扫码的 1688/淘宝登录态与共享历史缓存；支持配置 DPAPI 加密的**团队访问口令**（本机直连免口令，局域网网页弹窗验证，REST API 支持 `Authorization: Bearer <口令>`）。
6. **标准对外集成接口**
   - 内置可视化控制台（`http://127.0.0.1:8790/`）、同步微服务 API（`POST /api/v1/quote`、`POST /api/v1/export/xlsx`）、命令行工具（`cli.py`）与标准 stdio **MCP Server**（`mcp_server.py`）。

---

## 快速部署指南

### 环境要求
- **Python 3.10+**（推荐 Python 3.12）
- 本机已安装 **Chrome** 或 **Microsoft Edge**（仅启用 1688 / 淘宝 / 京东浏览器渠道时需要）
- 模型二选一：
  - **云端 API**：通义千问 `DASHSCOPE_API_KEY`（推荐，自带实时联网搜索）或 `DEEPSEEK_API_KEY`
  - **本地 / 局域网免费部署**：[Ollama](https://ollama.com/)（推荐 `ollama pull qwen2.5:7b` 或 `qwen2.5:14b`）

### 方式一：Windows 一键启动（最简单）

1. 克隆代码仓库：
   ```powershell
   git clone https://github.com/bikini-patrick/multi-agent-scraping-hub.git
   cd multi-agent-scraping-hub
   ```
2. 直接双击 **`启动多智能体采集中枢.cmd`**（仅本机访问），或双击 **`启动局域网共享服务.cmd`**（允许同局域网团队成员通过 `http://服务器IP:8790/` 协同访问；首次启动会自动创建 `.venv` 并安装 `requirements.txt` 依赖）。

### 方式二：手动命令行启动（Windows / macOS / Linux）

```bash
python -m venv .venv

# Windows PowerShell 激活
.\.venv\Scripts\Activate.ps1
# macOS / Linux 激活
# source .venv/bin/activate

pip install -r requirements.txt
# 仅本机访问
python web_server.py --port 8790
# 或开启局域网团队共享（可选加 --token 设置团队访问口令）
python web_server.py --host 0.0.0.0 --port 8790
```

启动后在浏览器访问：`http://127.0.0.1:8790/`

---

## 首次使用配置

1. **配置大模型**
   - 点击页面右上角 **「模型设置」**：
     - 使用云端模型：填入通义千问 `DASHSCOPE_API_KEY` 或 `DEEPSEEK_API_KEY` 保存（本地 DPAPI 加密存储，也可用 `.env.example` 复制为 `.env` 配置）。
     - 使用本地/局域网 Ollama：填入服务地址（如 `http://127.0.0.1:11434` 或局域网 `http://192.168.x.x:11434`），点击 **「扫描模型」** 选择 `qwen2.5:7b` 等模型即可，随后在输入框右下角下拉框切换为 Ollama。
2. **1688 / 淘宝采集前登录（可选）**
   - 点击右上角 **「平台登录」** → 点击对应平台的 **「去扫码登录」** → 在弹出的本地浏览器完成扫码。看到绿色的 **`✓ 已登录`** 后即可直接关闭浏览器窗口，登录态会自动加密持久化保留。

---

## API、CLI 与 MCP 调用

### 1. REST API（供其他业务系统对接）
```bash
curl -X POST http://127.0.0.1:8790/api/v1/quote \
  -H "Content-Type: application/json" \
  -d '{"items":[{"name":"PP T30S","spec":"注塑级","unit":"元/kg","quantity":1000}],"channels":["search_grounding","public_b2b"]}'
```

### 2. 命令行模式 (CLI)
```bash
python cli.py "采购 1000kg PP T30S 聚丙烯颗粒 的批发阶梯价" --provider qwen --channels search_grounding,browser_1688 --out quotes.json
python cli.py --history
```

### 3. MCP Server 配置（供 Cursor / Claude / Antigravity 等调用）
```json
{
  "mcpServers": {
    "multi-agent-scraping-hub": {
      "command": "<你的虚拟环境路径>/python",
      "args": ["<项目目录>/mcp_server.py"]
    }
  }
}
```

### 4. 运行离线自动化测试
```bash
python -m unittest discover -s tests -v
```

---

## 目录结构

```text
├── web_server.py          # HTTP + SSE 可视化控制台与 REST API 服务（默认 8790）
├── graph.py               # LangGraph 四阶段多智能体状态图编排
├── config.py              # 模型配置与 Windows DPAPI 密钥管理
├── llm_client.py          # 统一大模型客户端（Qwen / DeepSeek / Ollama 流式 JSON）
├── schemas.py             # Pydantic 数据契约与共享状态定义
├── storage_hub.py         # SQLite 报价缓存、历史趋势、批次断点与盯盘存储
├── cli.py                 # 命令行入口
├── mcp_server.py          # 标准 JSON-RPC 2.0 stdio MCP Server
├── agents/                # Supervisor / Workers / Detail Inspector / Verifier 智能体
├── tools/                 # 浏览器连接池、DOM 清洗、内嵌 JSON 提取、BOM 导入与站点探索
├── static/index.html      # 单文件前端控制台（零外部 CDN 依赖）
└── tests/test_pipeline.py # 离线单元与集成测试套件
```

## 合规说明
- 本项目仅用于合规的公开行情调研与个人授权账号下的商品比价辅助；
- 遇到站点登录墙或人机安全验证时，系统仅暂停并提示用户手动完成，不包含任何验证码破解或反爬绕过逻辑。
