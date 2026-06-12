"""
hot_main.py - 热点文章生成 Agent 入口

运行方式：
    python hot_main.py

前提：
    1. Ollama 已启动（ollama serve）
    2. 已拉取模型（ollama pull gemma4:e4b）
    3. 已安装依赖（pip install -r requirements.txt）

完整流程：
    抓取微博/知乎/头条/HN 热榜 → LLM 筛选话题 → LLM 生成文章 → 保存到 output/
"""

import sys
import requests


def check_ollama() -> None:
    """启动前确认 Ollama 服务可达，否则给出明确提示后退出。"""
    try:
        requests.get("http://127.0.0.1:11434/api/tags", timeout=3).raise_for_status()
    except requests.exceptions.ConnectionError:
        print("❌ 无法连接到 Ollama（http://127.0.0.1:11434）")
        print("   请先运行：ollama serve")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Ollama 健康检查失败：{e}")
        sys.exit(1)


def main():
    print("🔍 检测 Ollama 服务...")
    check_ollama()
    print("✅ Ollama 服务正常\n")

    from agents.hot_agent import HotArticleAgent

    agent = HotArticleAgent()
    saved_paths = agent.run(top_n=5)

    print("\n📋 所有生成文章路径：")
    if saved_paths:
        for p in saved_paths:
            print(f"  {p}")
    else:
        print("  （无文章生成成功）")


if __name__ == "__main__":
    main()
