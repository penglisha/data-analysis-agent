"""
main.py - 程序入口

运行方式：
    python main.py

前提：本地已安装并启动 Ollama，且已拉取 gemma4:e4b 模型。
详细步骤见 README.md。
"""

import os
import sys
import requests
from dotenv import load_dotenv

load_dotenv()


def check_ollama(base_url: str) -> None:
    """检测 Ollama 服务是否在运行。"""
    try:
        resp = requests.get(f"{base_url.rstrip('/v1')}/api/tags", timeout=3)
        resp.raise_for_status()
    except requests.exceptions.ConnectionError:
        print("❌ 无法连接到 Ollama 服务，请先启动它：")
        print("   ollama serve")
        print(f"   （当前配置的地址：{base_url}）")
        sys.exit(1)
    except requests.exceptions.Timeout:
        print("❌ 连接 Ollama 超时，请检查服务是否正常运行。")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Ollama 健康检查失败：{e}")
        sys.exit(1)


def check_model(base_url: str, model: str) -> None:
    """检测指定模型是否已下载到本地。"""
    try:
        resp = requests.get(f"{base_url.rstrip('/v1')}/api/tags", timeout=3)
        models = [m["name"] for m in resp.json().get("models", [])]
        if not any(model.split(":")[0] in m for m in models):
            print(f"❌ 模型 [{model}] 尚未下载，请先运行：")
            print(f"   ollama pull {model}")
            sys.exit(1)
    except Exception:
        pass


def warmup_model(model: str) -> None:
    """
    预热模型：通过 subprocess 调用 `ollama run`，与命令行手动运行完全一致。

    用 Python 库（ollama / openai）调用时 Ollama 有时返回 502，
    但 `ollama run` 命令行总是能正常加载模型。
    subprocess 方式绕过所有 HTTP 客户端差异，直接复现命令行行为。
    """
    import subprocess

    print(f"⏳ 预热模型 {model}（subprocess 调用，最多等 120 秒）...", end="", flush=True)
    try:
        result = subprocess.run(
            ["ollama", "run", model, "hi"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode == 0:
            print(" ✅ 完成")
        else:
            print(f"\n❌ 预热失败（exit code {result.returncode}）：{result.stderr.strip()}")
            sys.exit(1)
    except subprocess.TimeoutExpired:
        print("\n❌ 预热超时（120s），请确认模型已下载且内存充足。")
        sys.exit(1)
    except FileNotFoundError:
        print("\n❌ 找不到 ollama 命令，请确认 Ollama 已安装并在 PATH 中。")
        sys.exit(1)


def main():
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    # gemma4:e4b (9.6GB) 在 16GB 内存机器上可用，但多轮 Agent 任务负载较高时
    # 偶尔可能触发 502。如遇到该问题，可在 .env 中把 OLLAMA_MODEL 切回
    # qwen2.5:7b (4.7GB)，它在 Mac Air 上能更稳定地驻留内存。
    model = os.getenv("OLLAMA_MODEL", "gemma4:e4b")

    # ── 启动前检查 ────────────────────────────────────
    print("🔍 检测 Ollama 服务...")
    check_ollama(ollama_url)
    print(f"✅ Ollama 服务正常，使用模型：{model}")
    check_model(ollama_url, model)

    # ── 预热：确保模型已加载进内存再开始 ──────────────
    warmup_model(model)
    print()

    from agent import DataAnalysisAgent

    agent = DataAnalysisAgent(model=model)

    # ── 示例任务 ──────────────────────────────────────
    task = (
        "请爬取 https://news.ycombinator.com 的首页，"
        "分析今日热门话题的规律：哪些领域最受关注、高频关键词是什么、"
        "有没有明显的技术趋势，最后把完整分析报告保存到本地文件。"
    )

    result = agent.run(task)

    print("\n📋 最终输出：")
    print(result)


if __name__ == "__main__":
    main()
