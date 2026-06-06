# 数据分析 Agent —— 学习项目

用 Python + **Ollama 本地模型**实现的自主数据分析 Agent，采用标准 **ReAct** 模式。
完全离线运行，无需 API Key，无需联网。

---

## 1. 环境配置步骤

### 第一步：安装并启动 Ollama

1. 前往 [ollama.com](https://ollama.com) 下载并安装 Ollama（支持 macOS / Windows / Linux）

2. 拉取模型（qwen2.5:7b 约 4.7 GB，首次下载需要等待）：

   ```bash
   ollama pull qwen2.5:7b
   ```

3. 启动 Ollama 服务（安装后通常会自动运行，也可以手动启动）：

   ```bash
   ollama serve
   ```

4. 验证服务正常：

   ```bash
   curl http://localhost:11434/api/tags
   # 应该返回包含 qwen2.5:7b 的 JSON
   ```

### 第二步：安装 Python 依赖

```bash
# 进入项目目录
cd agent

# 建议先创建虚拟环境，保持系统 Python 环境整洁
python -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows

# 安装依赖
pip install -r requirements.txt
```

### 第三步：配置（可选）

默认配置开箱即用，不需要修改。如果想换模型，才需要：

```bash
cp .env.example .env
# 编辑 .env，修改 OLLAMA_MODEL
```

### 运行

```bash
python main.py
# 或直接双击 run.sh（自动创建虚拟环境）
```

---

## 2. 为什么选择 Ollama 本地模型？

| 对比项 | Ollama 本地 | 云端 API（Gemini / Claude）|
|--------|------------|--------------------------|
| 费用 | 免费，无限次数 | 有配额限制或按量付费 |
| 隐私 | 数据不离开本机 | 数据上传到云端 |
| 网络 | 完全离线可用 | 需要稳定的国际网络 |
| 速度 | 取决于本机 GPU/CPU | 通常更快（云端算力）|
| 模型能力 | 7B 参数，够用 | 更强的大模型 |

**推荐模型**：`qwen2.5:7b`
- 阿里巴巴开源，中文理解能力强
- 7B 参数在 CPU 上也能运行，有 GPU 更快

**其他可选模型**：
```bash
ollama pull qwen2.5:1.5b   # 约 1 GB，内存极少时用
ollama pull llama3.1:8b    # Meta 出品，英文能力强
```

---

## 3. 代码核心原理：工具调用是怎么工作的？

### 整体架构图

```
用户任务
   │
   ▼
┌──────────────────────────────────────────┐
│             Agent 核心循环               │
│                                          │
│  历史消息 ──► Ollama HTTP API            │
│   (system +      (127.0.0.1:11434)       │
│    对话记录)           │                 │
│                ┌───────┴────────┐        │
│                │                │        │
│          {"tool":"finish"} {"tool":"xxx"} │
│                │                │        │
│           任务完成         执行 Python 函数│
│                                │         │
│                         把结果追加到历史  │
│                                │         │
│                            继续下一轮     │
└──────────────────────────────────────────┘
```

### 关键机制：提示词注入工具调用

本项目**不使用** Ollama 的原生 `tools` 参数（在 qwen2.5:7b 上不稳定），改为更可靠的**提示词注入**方式：

**第一步 — 在 system prompt 里描述工具格式**：

```
你有以下工具可以使用，需要调用工具时，只输出一个 JSON 对象：
{"tool": "工具名", "args": {"参数名": "参数值"}}

可用工具：
- fetch_webpage(url: str) → 爬取网页内容
- analyze_data(data: str, question: str) → 分析数据
- save_report(content: str, filename: str) → 保存报告

任务完成后输出：
{"tool": "finish", "result": "最终总结"}
```

**第二步 — 模型回复 JSON，代码解析执行**：

```python
# 模型输出（纯文本）：
{"tool": "fetch_webpage", "args": {"url": "https://news.ycombinator.com"}}

# 代码解析后执行真正的 Python 函数：
result = fetch_webpage(url="https://news.ycombinator.com")

# 把结果作为 user 消息反馈给模型：
{"role": "user", "content": "fetch_webpage 执行成功，结果如下：\n[页面内容...]"}
```

这种方式与模型 API 格式完全解耦，只要模型能输出 JSON 就能工作。

### Ollama HTTP API 调用

代码直接调用 Ollama 的 REST API，不依赖任何第三方 SDK：

```python
import requests

resp = requests.post(
    "http://127.0.0.1:11434/api/chat",
    json={
        "model": "qwen2.5:7b",
        "messages": history,
        "stream": False,
        "keep_alive": -1,   # 防止模型在请求间隔被卸载
    },
    timeout=120,
)
content = resp.json()["message"]["content"]
```

### ReAct 循环

**ReAct = Reasoning（推理）+ Acting（行动）**

```
Thought：我需要先爬取 HN 首页
Action：{"tool": "fetch_webpage", "args": {"url": "https://news.ycombinator.com"}}
Observation：[页面内容返回]

Thought：好的，我现在分析这些数据
Action：{"tool": "analyze_data", "args": {"data": "...", "question": "热门话题规律"}}
Observation：[分析结果返回]

Thought：分析完成，需要保存报告
Action：{"tool": "save_report", "args": {"content": "...", "filename": "hn_report.txt"}}
Observation：报告已保存

Thought：所有任务完成
Action：{"tool": "finish", "result": "今日 HN 热门话题以 AI 和云计算为主..."}
```

每次工具调用的结果都会成为 LLM 下一次决策的依据，这就是 Agent 能"自主"工作的原因。

---

## 4. 如何把本地模型换成 Claude API

两者的核心概念完全相同，只需替换 LLM 调用部分。

### 改动对比

| 项目 | 本地 Ollama | Claude API |
|------|------------|-----------|
| 依赖 | `requests`（内置） | `pip install anthropic` |
| 认证 | 无需 | `ANTHROPIC_API_KEY` |
| 调用方式 | `requests.post(...)` | `client.messages.create(...)` |
| 工具调用 | 提示词注入 + JSON 解析 | 原生 `tools` 参数 |

### Claude 版本的 `_call_llm` 核心改动

```python
import anthropic

client = anthropic.Anthropic(api_key="your-key")

# 工具定义（Claude 原生格式，比提示词注入更精确）
tools = [
    {
        "name": "fetch_webpage",
        "description": "爬取网页内容",
        "input_schema": {
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"]
        }
    }
]

response = client.messages.create(
    model="claude-sonnet-4-5",
    max_tokens=4096,
    system=system_prompt,
    tools=tools,
    messages=history
)

# 检测工具调用
for block in response.content:
    if block.type == "tool_use":
        result = TOOLS[block.name](**block.input)
        history.append({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": block.id, "content": result}]
        })
```

云端大模型原生支持结构化工具调用，不需要提示词注入，可靠性更高。

---

## 项目文件说明

```
agent/
├── main.py          # 入口：启动检查、模型预热、启动 Agent
├── agent.py         # 核心：ReAct 循环、调用 Ollama API、解析 JSON、分发工具
├── tools.py         # 工具：fetch_webpage / analyze_data / save_report
├── requirements.txt # 依赖列表
├── .env.example     # 配置模板（模型名称等）
├── .env             # 你的真实配置（不要提交到 Git！）
├── run.sh           # 一键运行脚本（自动创建虚拟环境）
└── reports/         # 自动创建，存放 Agent 生成的报告
```

---

## 延伸学习

- [Ollama 官方文档](https://github.com/ollama/ollama/blob/main/docs/api.md)（REST API 完整说明）
- [ReAct 原论文](https://arxiv.org/abs/2210.03629)（2022，提出 ReAct 模式）
- [Anthropic Tool Use 文档](https://docs.anthropic.com/en/docs/build-with-claude/tool-use)（换 Claude API 时参考）
