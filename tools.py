"""
tools.py - Agent 可以调用的工具集合

核心概念：工具（Tool）是 Agent 与外部世界交互的桥梁。
每个工具都是一个普通的 Python 函数，但我们会把它的签名和文档
告诉 LLM，让 LLM 决定何时调用哪个工具、传入什么参数。
"""

import re
import json
import requests
import pandas as pd
from pathlib import Path
from datetime import datetime
from bs4 import BeautifulSoup
from io import StringIO


# ─────────────────────────────────────────────
# 工具 1：爬取网页
# ─────────────────────────────────────────────

def fetch_webpage(url: str) -> str:
    """
    爬取指定 URL 的网页内容，返回清洗后的纯文本。

    Args:
        url: 要爬取的网页地址，必须以 http:// 或 https:// 开头

    Returns:
        清洗后的网页文本内容（去除脚本、样式等无用标签）
    """
    try:
        # 设置 User-Agent，模拟浏览器请求，避免被简单的反爬机制拦截
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        }

        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()  # 如果 HTTP 状态码是 4xx/5xx，抛出异常

        # 用 BeautifulSoup 解析 HTML
        # lxml 是解析速度最快的解析器，需要单独安装
        soup = BeautifulSoup(response.text, "lxml")

        # 移除不含有效信息的标签：脚本、样式、导航、页脚
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()

        # 提取纯文本，separator="\n" 让不同标签的内容分行
        text = soup.get_text(separator="\n", strip=True)

        # 合并多余的空行，让输出更整洁
        lines = [line for line in text.splitlines() if line.strip()]
        cleaned = "\n".join(lines)

        # 限制返回长度，避免超出本地 7B 模型的上下文窗口
        # 本地模型默认 context = 2048 token，约 3000 中文字 / 4000 英文字符
        # 超出会导致 Ollama 返回 502（显存溢出或截断失败）
        max_chars = 3000
        if len(cleaned) > max_chars:
            cleaned = cleaned[:max_chars] + f"\n\n[内容已截断，原始长度 {len(cleaned)} 字符]"

        return cleaned

    except requests.exceptions.Timeout:
        return f"错误：请求超时，URL: {url}"
    except requests.exceptions.ConnectionError:
        return f"错误：无法连接到 {url}，请检查网络或 URL 是否正确"
    except requests.exceptions.HTTPError as e:
        return f"错误：HTTP 请求失败 {e.response.status_code}，URL: {url}"
    except Exception as e:
        return f"错误：爬取网页时出现未知错误 - {str(e)}"


# ─────────────────────────────────────────────
# 工具 2：数据分析
# ─────────────────────────────────────────────

def analyze_data(data: str, question: str) -> str:
    """
    使用 pandas 对文本数据进行结构化分析，回答指定问题。

    Args:
        data: 要分析的原始数据（CSV 格式文本，或逐行的结构化文本）
        question: 针对数据要回答的具体问题

    Returns:
        分析结果的文本描述，包含统计摘要
    """
    try:
        results = []
        results.append(f"分析问题：{question}")
        results.append("=" * 50)

        # 尝试将数据解析为 CSV 格式的 DataFrame
        # StringIO 让 pandas 把字符串当文件读取，不需要真正写磁盘
        try:
            df = pd.read_csv(StringIO(data))
            results.append(f"数据维度：{df.shape[0]} 行 × {df.shape[1]} 列")
            results.append(f"列名：{', '.join(df.columns.tolist())}")
            results.append("")

            # 数值列的统计摘要（count、mean、std、min、max 等）
            numeric_cols = df.select_dtypes(include="number").columns
            if len(numeric_cols) > 0:
                results.append("数值列统计摘要：")
                results.append(df[numeric_cols].describe().to_string())
                results.append("")

            # 文本列的频次分析（Top 10 高频值）
            text_cols = df.select_dtypes(include="object").columns
            for col in text_cols[:3]:  # 最多分析前 3 个文本列，避免输出过长
                results.append(f"列 [{col}] 的高频值 Top 10：")
                results.append(df[col].value_counts().head(10).to_string())
                results.append("")

        except Exception:
            # 如果不是 CSV，则按行处理，做基本的文本统计
            lines = [line.strip() for line in data.strip().splitlines() if line.strip()]
            results.append(f"数据行数：{len(lines)}")
            results.append("")

            # 统计关键词频次（简易词频分析）
            # 去除常见停用词，聚焦有意义的词
            stopwords = {
                "the", "a", "an", "is", "it", "in", "on", "at", "to",
                "of", "and", "or", "for", "with", "by", "from", "as",
                "that", "this", "was", "are", "be", "have", "has",
            }
            word_freq: dict[str, int] = {}
            for line in lines:
                # 只保留字母和数字，全部转小写
                words = re.findall(r"[a-zA-Z]{3,}", line.lower())
                for word in words:
                    if word not in stopwords:
                        word_freq[word] = word_freq.get(word, 0) + 1

            # 按频次排序，取 Top 20
            top_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:20]
            results.append("高频关键词 Top 20：")
            for word, count in top_words:
                results.append(f"  {word}: {count} 次")
            results.append("")

            # 行长度分布（反映内容丰富程度）
            lengths = [len(line) for line in lines]
            if lengths:
                results.append("行长度统计：")
                results.append(f"  平均：{sum(lengths)/len(lengths):.1f} 字符")
                results.append(f"  最长：{max(lengths)} 字符")
                results.append(f"  最短：{min(lengths)} 字符")

        return "\n".join(results)

    except Exception as e:
        return f"分析数据时出错：{str(e)}"


# ─────────────────────────────────────────────
# 工具 3：保存报告
# ─────────────────────────────────────────────

def save_report(content: str, filename: str) -> str:
    """
    将分析报告保存为本地文本文件。

    Args:
        content: 报告的文本内容
        filename: 文件名（不含路径），如 "report.txt"

    Returns:
        保存成功的文件路径，或错误信息
    """
    try:
        # 所有报告统一保存到 reports/ 子目录，保持项目整洁
        output_dir = Path("reports")
        output_dir.mkdir(exist_ok=True)

        # 如果文件名没有扩展名，默认加 .txt
        if "." not in filename:
            filename = filename + ".txt"

        filepath = output_dir / filename

        # 在报告开头追加时间戳，方便日后查阅
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        full_content = f"生成时间：{timestamp}\n{'='*60}\n\n{content}"

        filepath.write_text(full_content, encoding="utf-8")

        return f"报告已保存至：{filepath.resolve()}"

    except PermissionError:
        return f"错误：没有写入权限，无法保存文件 {filename}"
    except Exception as e:
        return f"保存报告时出错：{str(e)}"


# ─────────────────────────────────────────────
# 工具注册表
# ─────────────────────────────────────────────
# 把所有工具收集到一个字典，方便 agent.py 按名字查找并调用

TOOLS = {
    "fetch_webpage": fetch_webpage,
    "analyze_data": analyze_data,
    "save_report": save_report,
}

# ─────────────────────────────────────────────
# 工具的 JSON Schema 描述
# ─────────────────────────────────────────────
# Gemini Function Calling 需要我们用 JSON Schema 格式描述每个工具。
# LLM 读取这些描述后，才知道有哪些工具可用、每个参数是什么含义。
# 这是"工具调用"能力的核心机制。

TOOLS_SCHEMA = [
    {
        "name": "fetch_webpage",
        "description": (
            "【第1步】爬取指定 URL 的网页内容，返回清洗后的纯文本。"
            "必须最先调用此工具获取数据，然后再调用其他工具分析。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "要爬取的网页完整 URL，必须以 http:// 或 https:// 开头",
                }
            },
            "required": ["url"],
        },
    },
    {
        "name": "analyze_data",
        "description": (
            "【第2步】使用 pandas 对文本数据进行统计分析。"
            "必须在 fetch_webpage 返回结果后才能调用。"
            "参数 data 填写 fetch_webpage 返回的完整文本；"
            "参数 question 填写要分析的具体问题。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "data": {
                    "type": "string",
                    "description": "fetch_webpage 返回的原始网页文本内容",
                },
                "question": {
                    "type": "string",
                    "description": "要回答的具体分析问题，如：热门话题有哪些规律？",
                },
            },
            "required": ["data", "question"],
        },
    },
    {
        "name": "save_report",
        "description": (
            "【第3步】将分析报告保存为本地文本文件。"
            "必须在 analyze_data 返回结果后才能调用。"
            "参数 content 填写完整报告正文；参数 filename 填写文件名。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "报告的完整文本内容（包含分析结论）",
                },
                "filename": {
                    "type": "string",
                    "description": "保存的文件名，如 'hn_analysis.txt'",
                },
            },
            "required": ["content", "filename"],
        },
    },
]
