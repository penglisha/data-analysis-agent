"""
agent.py - Agent 核心循环（提示词注入工具调用版）

实现标准的 ReAct（Reasoning + Acting）模式：
  思考（Thought）→ 行动（Action）→ 观察（Observation）→ 重复，直到任务完成

工具调用方式：提示词注入（Prompt Injection）
  不使用 ollama/openai 的 tools 参数（在 qwen2.5:7b / gemma4:e4b 上通过 ollama 库传
  tools 都不稳定，会触发 502）。改为在 system prompt 里描述工具格式，让模型用 JSON
  文本回复，再由代码解析执行。这种方式与模型的 API 格式完全无关，兼容性最强。
"""

import json
import re
import requests
from typing import Optional, List, Dict, Any

from tools import TOOLS, TOOLS_SCHEMA


# ── 系统提示：工具描述嵌入 prompt ────────────────────────────────────
# 把工具定义拼进 system prompt，告诉模型如何"调用"工具。
# 模型输出指定格式的 JSON，代码负责解析并执行对应的 Python 函数。
def _fmt_tool(t: dict) -> str:
    props = t["parameters"].get("properties", {})
    params = ", ".join(k + ": " + v.get("type", "str") for k, v in props.items())
    return f"- {t['name']}({params}) → {t['description']}"

_TOOL_DESCRIPTIONS = "\n".join(_fmt_tool(t) for t in TOOLS_SCHEMA)

SYSTEM_PROMPT = f"""你是一个专业的数据分析 Agent。

你有以下工具可以使用，需要调用工具时，**只输出一个 JSON 对象，不要有任何其他文字**：
{{"tool": "工具名", "args": {{"参数名": "参数值"}}}}

可用工具：
{_TOOL_DESCRIPTIONS}

任务全部完成后（报告已保存），输出：
{{"tool": "finish", "result": "用中文写的最终总结"}}

执行顺序（严格按步骤，每次只输出一个 JSON）：
第1步 → 调用 fetch_webpage 获取网页内容
第2步 → 收到网页内容后，调用 analyze_data 分析（把完整网页内容传入 data 参数）
第3步 → 收到分析结果后，调用 save_report 保存报告
第4步 → 报告保存成功后，输出 finish JSON

规则：
- 每次只输出一个 JSON，不要同时调用多个工具
- 不要在 JSON 前后加任何说明文字
- 分析要具体：列出高频词、热门领域、技术趋势
"""


class DataAnalysisAgent:
    def __init__(self, model: str = "gemma4:e4b"):
        self.model = model

    # ── LLM 调用 ─────────────────────────────────────────────────────
    def _call_llm(self, history: List[Dict]) -> str:
        """
        直接用 requests 调用 Ollama HTTP API（/api/chat）。

        不使用 ollama 库或 openai 库——两者在 qwen2.5:7b / gemma4:e4b 上均可能触发 502。
        requests 是最底层的调用方式，与命令行 `ollama run` 走相同的 HTTP 路径。

        keep_alive=-1：防止 Ollama 在请求间隔卸载模型。
        stream=False：等待完整响应再返回，避免流式解析。
        """
        url = "http://127.0.0.1:11434/api/chat"
        payload = {
            "model": self.model,
            "messages": history,
            "stream": False,
            "keep_alive": -1,
        }
        try:
            resp = requests.post(url, json=payload, timeout=120)
            resp.raise_for_status()
            return resp.json()["message"]["content"]
        except requests.exceptions.ConnectionError:
            raise RuntimeError(
                "Ollama 服务不可达（http://127.0.0.1:11434），请先运行：ollama serve"
            )
        except requests.exceptions.Timeout:
            raise RuntimeError("Ollama 请求超时（120s），模型可能正在加载，请稍后重试。")
        except requests.exceptions.HTTPError as e:
            raise RuntimeError(
                f"Ollama 返回 HTTP 错误：{e}\n"
                f"  当前模型：{self.model}\n"
                f"  如果是 gemma4:e4b 在多轮任务中触发 502，内存不足时请在 .env 中换用更小模型：\n"
                f"    OLLAMA_MODEL=qwen2.5:7b   （约 5GB，Mac Air 推荐，更稳定）\n"
                f"    OLLAMA_MODEL=qwen2.5:1.5b  （约 1GB，最小内存需求）"
            ) from e
        except (KeyError, ValueError) as e:
            raise RuntimeError(f"解析 Ollama 响应失败：{e}\n响应内容：{resp.text[:200]}") from e

    # ── JSON 解析 ─────────────────────────────────────────────────────
    @staticmethod
    def _parse_action(content: str) -> Optional[Dict]:
        """
        从模型输出中提取 {"tool": ..., "args": ...} 或 {"tool": "finish", ...}。

        模型有时会在 JSON 前后加解释文字，或用 markdown 代码块包裹，
        这里用多重策略确保能提取到有效 JSON。

        返回解析出的 dict，或 None（模型没有输出合法 JSON）。
        """
        # 策略1：```json ... ``` 代码块
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                pass

        # 策略2：扫描第一个完整的 { ... } 对象
        decoder = json.JSONDecoder()
        for i, ch in enumerate(content):
            if ch == '{':
                try:
                    obj, _ = decoder.raw_decode(content, i)
                    if isinstance(obj, dict) and "tool" in obj:
                        return obj
                except json.JSONDecodeError:
                    pass

        return None

    # ── 工具执行 ─────────────────────────────────────────────────────
    @staticmethod
    def _exec_tool(tool_name: str, tool_args: dict) -> str:
        """
        执行工具函数，并做参数名修正兜底。
        模型有时把参数名猜错（如 'content' 而非 'data'），这里统一纠正。
        """
        if tool_name not in TOOLS:
            return f"未知工具：{tool_name}，可用工具：{list(TOOLS.keys())}"

        PARAM_ALIASES: Dict[str, Dict[str, str]] = {
            "analyze_data": {"content": "data", "text": "data", "input": "data",
                             "query": "question", "prompt": "question"},
            "save_report":  {"text": "content", "body": "content", "data": "content",
                             "file": "filename", "name": "filename", "path": "filename"},
        }

        if tool_name == "save_report" and "filename" not in tool_args:
            tool_args = dict(tool_args)
            tool_args["filename"] = "report.txt"
        if tool_name in PARAM_ALIASES:
            aliases = PARAM_ALIASES[tool_name]
            tool_args = {aliases.get(k, k): v for k, v in tool_args.items()}

        try:
            return TOOLS[tool_name](**tool_args)
        except TypeError as e:
            return f"工具参数错误（{e}）。正确参数：{list(TOOLS[tool_name].__code__.co_varnames)}"
        except Exception as e:
            return f"工具执行出错：{e}"

    # ── 主循环 ───────────────────────────────────────────────────────
    def run(self, task: str, max_steps: int = 10) -> str:
        """
        运行 Agent，执行给定任务。

        每轮循环：
          1. 调用 LLM，拿到纯文本回复
          2. 解析 JSON → 判断是工具调用还是 finish
          3. 执行工具，把结果作为 user 消息追加到历史
          4. 重复，直到 finish 或达到最大步骤数
        """
        print(f"\n{'='*60}")
        print(f"🚀 任务开始：{task}")
        print(f"{'='*60}\n")

        history: List[Dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": task},
        ]

        empty_count = 0   # 连续空回复计数
        final_response = ""

        for step in range(1, max_steps + 1):
            print(f"📍 步骤 {step}/{max_steps}")
            print("-" * 40)

            # ── 调用 LLM ──────────────────────────────────
            raw = self._call_llm(history)
            print(f"🤖 模型原始输出：\n{raw}\n")

            # ── 空回复保护 ────────────────────────────────
            if not raw.strip():
                empty_count += 1
                if empty_count >= 3:
                    print("⚠️  连续 3 次空回复，终止任务。")
                    break
                print("⚠️  模型返回空回复，提示继续...")
                history.append({"role": "assistant", "content": ""})
                history.append({"role": "user", "content": "请继续执行下一步，输出 JSON 格式的工具调用。"})
                continue
            empty_count = 0

            # 把模型回复加入历史
            history.append({"role": "assistant", "content": raw})

            # ── 解析 JSON ─────────────────────────────────
            action = self._parse_action(raw)

            if action is None:
                # 模型没有输出合法 JSON——可能在"说废话"
                print("⚠️  未解析到有效 JSON，提示模型按格式输出...\n")
                history.append({
                    "role": "user",
                    "content": (
                        "请严格按照格式输出 JSON，不要有其他文字。例如：\n"
                        '{"tool": "fetch_webpage", "args": {"url": "https://..."}}'
                    ),
                })
                continue

            tool_name = action.get("tool", "")
            tool_args = action.get("args", {})

            # ── finish：任务完成 ──────────────────────────
            if tool_name == "finish":
                final_response = action.get("result", raw)
                print(f"\n{'='*60}")
                print("✅ 任务完成！")
                print(f"{'='*60}\n")
                return final_response

            # ── 工具调用 ──────────────────────────────────
            print(f"🔧 调用工具：{tool_name}")
            print(f"   参数：{json.dumps(tool_args, ensure_ascii=False, indent=2)}")

            result = self._exec_tool(tool_name, tool_args)
            display = result if len(result) <= 500 else result[:500] + "...[已截断]"
            print(f"   结果：{display}\n")

            # 把工具结果反馈给模型，供下一步决策
            # fetch_webpage 额外提示：让模型把完整内容传给 analyze_data
            if tool_name == "fetch_webpage":
                feedback = (
                    f"fetch_webpage 执行成功，以下是网页内容。\n"
                    f"请在下一步调用 analyze_data，把以下内容完整传入 data 参数：\n\n{result}"
                )
            else:
                feedback = f"工具 {tool_name} 执行成功，结果如下：\n{result}"

            history.append({"role": "user", "content": feedback})

        print(f"\n⚠️  已达到最大步骤数 {max_steps}，强制结束。")
        return final_response or "任务未能在限定步骤内完成。"
