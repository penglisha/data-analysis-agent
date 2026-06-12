"""
hot_tools.py - 热点文章生成 Agent 的工具集

包含：
  - 四个平台热榜爬取（微博 / 知乎 / 今日头条 / Hacker News）
  - LLM 话题筛选
  - LLM 文章生成
  - 文章本地保存
"""

import os
import json
import requests
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── 公共配置 ─────────────────────────────────────────────────────────

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL = os.getenv("OLLAMA_MODEL", "gemma4:e4b")

# 模拟浏览器请求头，避免被简单反爬机制拦截
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9",
}


def _call_llm(prompt: str, system: str = "") -> str:
    """
    复用主项目的 Ollama HTTP API 调用方式（requests 直调，不依赖 SDK）。
    keep_alive=-1 防止模型在请求间隔被卸载。
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    resp = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "messages": messages,
            "stream": False,
            "keep_alive": -1,
        },
        timeout=180,  # 文章生成较慢，给足时间
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


# ── 工具 1：微博热搜 ─────────────────────────────────────────────────

def fetch_weibo_hot() -> list:
    """
    通过第三方聚合 API 获取微博热搜榜前 20 条。
    接口：https://60s-api.viki.moe/v2/weibo
    免费无需 Key，返回 {"code": 200, "data": [{"title": ..., "hot_value": ...}, ...]}

    返回：[{"rank": 1, "title": "标题", "hot": "热度值"}, ...]
    """
    try:
        resp = requests.get(
            "https://60s-api.viki.moe/v2/weibo",
            headers=HEADERS,
            timeout=10,
        )
        resp.raise_for_status()

        data = resp.json()
        if data.get("code") != 200:
            print(f"⚠️  微博热搜：API 返回非 200，code={data.get('code')}")
            return []

        results = []
        for i, item in enumerate(data.get("data", [])[:20], start=1):
            title = item.get("title", "")
            hot = str(item.get("hot_value", ""))
            if title:
                results.append({"rank": i, "title": title, "hot": hot})

        if not results:
            print("⚠️  微博热搜：data 数组为空")
        return results

    except Exception as e:
        print(f"⚠️  微博热搜获取失败，跳过：{e}")
        return []


# ── 工具 2：知乎热榜 ─────────────────────────────────────────────────

def fetch_zhihu_hot() -> list:
    """
    通过第三方聚合 API 获取知乎热榜前 20 条。
    接口：https://60s-api.viki.moe/v2/zhihu
    免费无需 Key，返回 {"code": 200, "data": [{"title": ..., "hot_value_desc": ...}, ...]}

    返回：[{"rank": 1, "title": "标题", "hot": "热度值"}, ...]
    """
    try:
        resp = requests.get(
            "https://60s-api.viki.moe/v2/zhihu",
            headers=HEADERS,
            timeout=10,
        )
        resp.raise_for_status()

        data = resp.json()
        if data.get("code") != 200:
            print(f"⚠️  知乎热榜：API 返回非 200，code={data.get('code')}")
            return []

        results = []
        for i, item in enumerate(data.get("data", [])[:20], start=1):
            title = item.get("title", "")
            hot = str(item.get("hot_value_desc", ""))
            if title:
                results.append({"rank": i, "title": title, "hot": hot})

        if not results:
            print("⚠️  知乎热榜：data 数组为空")
        return results

    except Exception as e:
        print(f"⚠️  知乎热榜获取失败，跳过：{e}")
        return []


# ── 工具 3：今日头条热榜 ─────────────────────────────────────────────

def fetch_toutiao_hot() -> list:
    """
    爬取今日头条热榜前 20 条。
    目标：https://www.toutiao.com/hot-event/hot-board/?origin=toutiao_pc

    返回：[{"rank": 1, "title": "标题"}, ...]
    """
    try:
        resp = requests.get(
            "https://www.toutiao.com/hot-event/hot-board/?origin=toutiao_pc",
            headers=HEADERS,
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()

        results = []
        # 头条 API 返回 {"data": [{"Title": "...", ...}, ...]}
        for i, item in enumerate(data.get("data", [])[:20], start=1):
            title = item.get("Title", "") or item.get("title", "")
            if title:
                results.append({"rank": i, "title": title})

        if not results:
            print("⚠️  今日头条热榜：未解析到数据")
        return results

    except Exception as e:
        print(f"⚠️  今日头条热榜爬取失败，跳过：{e}")
        return []


# ── 工具 4：Hacker News 热榜 ─────────────────────────────────────────

def fetch_hackernews_hot() -> list:
    """
    调用 HN 官方 Firebase API 获取热榜前 20 条。
    先拿 topstories 列表，再逐条请求 item 详情。

    返回：[{"rank": 1, "title": "标题", "url": "链接"}, ...]
    """
    try:
        # 第一步：获取 top story ID 列表
        resp = requests.get(
            "https://hacker-news.firebaseio.com/v0/topstories.json",
            timeout=10,
        )
        resp.raise_for_status()
        story_ids = resp.json()[:20]  # 只取前 20

        results = []
        for i, story_id in enumerate(story_ids, start=1):
            # 第二步：逐条获取文章详情
            try:
                item_resp = requests.get(
                    f"https://hacker-news.firebaseio.com/v0/item/{story_id}.json",
                    timeout=5,
                )
                item = item_resp.json()
                title = item.get("title", "")
                url = item.get("url", f"https://news.ycombinator.com/item?id={story_id}")
                if title:
                    results.append({"rank": i, "title": title, "url": url})
            except Exception:
                continue  # 单条失败不影响整体

        return results

    except Exception as e:
        print(f"⚠️  Hacker News 热榜爬取失败，跳过：{e}")
        return []


# ── 工具 5：八卦娱乐热点 ─────────────────────────────────────────────

# 用于从微博热搜里过滤娱乐八卦条目的关键词
_GOSSIP_KEYWORDS = [
    "明星", "出轨", "离婚", "恋爱", "结婚", "怀孕", "塌房",
    "人设", "绯闻", "综艺", "影视", "爆料", "瓜",
]


def fetch_gossip_hot() -> list:
    """
    爬取八卦娱乐热点，按优先级依次尝试三个来源，成功一个就返回。

    优先级：
      1. 微博热搜聚合API（过滤娱乐关键词）
      2. 抖音热点榜（过滤娱乐关键词）
      3. 百度热搜聚合API（过滤娱乐关键词）

    返回：[{"rank": 1, "title": "标题", "source": "微博娱乐"}, ...]
    """

    # ── 来源1：微博热搜聚合 API，过滤娱乐关键词 ──────────────────────
    try:
        resp = requests.get(
            "https://60s-api.viki.moe/v2/weibo",
            headers=HEADERS,
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()

        if data.get("code") == 200:
            results = []
            for item in data.get("data", []):
                title = item.get("title", "")
                # 只保留包含娱乐八卦关键词的条目
                if any(kw in title for kw in _GOSSIP_KEYWORDS):
                    results.append({
                        "rank": len(results) + 1,
                        "title": title,
                        "source": "微博娱乐",
                    })
                if len(results) >= 20:
                    break
            if results:
                print(f"  ✅ 微博娱乐过滤：找到 {len(results)} 条")
                return results
            print("⚠️  微博热搜娱乐过滤：未命中关键词，尝试下一来源")
    except Exception as e:
        print(f"⚠️  微博娱乐过滤失败，尝试下一来源：{e}")

    # ── 来源2：抖音热点榜，过滤娱乐关键词 ──────────────────────────────
    try:
        resp = requests.get(
            "https://60s-api.viki.moe/v2/douyin",
            headers=HEADERS,
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()

        if data.get("code") == 200:
            results = []
            for item in data.get("data", []):
                title = item.get("title", "")
                if any(kw in title for kw in _GOSSIP_KEYWORDS):
                    results.append({
                        "rank": len(results) + 1,
                        "title": title,
                        "source": "抖音热点",
                    })
                if len(results) >= 20:
                    break
            if results:
                print(f"  ✅ 抖音热点过滤：找到 {len(results)} 条")
                return results
            print("⚠️  抖音热点过滤：未命中关键词，尝试下一来源")
    except Exception as e:
        print(f"⚠️  抖音热点榜失败，尝试下一来源：{e}")

    # ── 来源3：百度热搜聚合 API，过滤娱乐关键词 ────────────────────────
    try:
        resp = requests.get(
            "https://v2.xxapi.cn/api/baiduhot",
            headers=HEADERS,
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()

        if data.get("code") == 200:
            results = []
            for item in data.get("data", []):
                title = item.get("title", "")
                if any(kw in title for kw in _GOSSIP_KEYWORDS):
                    results.append({
                        "rank": len(results) + 1,
                        "title": title,
                        "source": "百度热搜",
                    })
                if len(results) >= 20:
                    break
            if results:
                print(f"  ✅ 百度热搜过滤：找到 {len(results)} 条")
                return results
            print("⚠️  百度热搜过滤：未命中关键词")
    except Exception as e:
        print(f"⚠️  百度热搜聚合失败：{e}")

    print("⚠️  fetch_gossip_hot：三个来源均失败，返回空列表")
    return []


# ── 工具 6：LLM 筛选话题 ─────────────────────────────────────────────

def select_topics(all_hot_list: list, top_n: int = 5) -> list:
    """
    把四个平台的热点合并，调用 LLM 筛选出最有价值的 top_n 个话题。

    筛选标准：
      - 话题新颖性（不是烂大街的话题）
      - 讨论价值（能引发深度思考）
      - 读者关注度（有足够的社会关注基础）

    Args:
        all_hot_list: 各平台热点的合并列表，每项含 source 字段标注来源
        top_n: 筛选出的话题数量

    返回：[{"topic": "话题", "source": "来源平台", "reason": "选择原因"}, ...]
    """
    # 把热点列表序列化为 LLM 可读的文本
    hot_text = "\n".join(
        f"[{item.get('source', '未知')}] {item.get('rank', '')}. {item.get('title', '')}"
        for item in all_hot_list
    )

    prompt = f"""以下是今天从微博、知乎、今日头条、Hacker News、微博娱乐等平台收集到的热点话题：

{hot_text}

请按以下规则筛选出共 {top_n} 个话题：

【规则1 — 娱乐八卦（必须保留2个）】
来源为"微博娱乐"、"微博超话娱乐"、"百度娱乐"的话题，单独保留2个最有爆点的，
不与其他话题竞争名额。

【规则2 — 其他话题（剩余 {top_n - 2} 个）】
从非娱乐来源中筛选，要求：
- 话题有一定新颖性，不是过于陈腐的老话题
- 有深度讨论价值，能引发思考
- 有足够的社会关注基础

请严格按以下 JSON 格式返回，不要有其他任何文字：
[
  {{"topic": "话题标题", "source": "来源平台", "reason": "选择这个话题的理由（一句话）"}},
  ...
]"""

    try:
        raw = _call_llm(prompt, system="你是一个内容策划专家，擅长从热点中找到有深度的选题。")

        # 提取 JSON 数组（模型有时会加 markdown 代码块）
        import re
        m = re.search(r"\[.*\]", raw, re.DOTALL)
        if m:
            topics = json.loads(m.group())
            return topics[:top_n]
        else:
            print(f"⚠️  话题筛选：LLM 返回格式异常，原始内容：{raw[:200]}")
            return []

    except Exception as e:
        print(f"⚠️  话题筛选失败：{e}")
        return []


# ── 工具 6：LLM 生成文章 ─────────────────────────────────────────────

def write_article(topic: str, source: str, background: str = "") -> dict:
    """
    调用 LLM 针对话题生成一篇深度分析文章。

    文章结构：引言 + 3个核心观点 + 总结
    风格：有观点、有深度，不是简单复述热点
    字数：800-1200字

    解析策略：用分隔符而非 JSON，彻底规避换行符/特殊字符/中文引号等问题。
    LLM 只需输出纯文本，格式为：
        ===TITLE===
        标题
        ===CONTENT===
        正文

    Args:
        topic: 文章话题
        source: 话题来源平台
        background: 可选背景信息

    返回：{"title": "吸引人的标题", "content": "Markdown 格式正文"}
    """
    background_text = f"\n背景信息：{background}" if background else ""

    # 用分隔符格式替代 JSON，彻底避开 LLM 输出不规范 JSON 的问题
    prompt = f"""你是一位有10年经验的科技媒体主编，擅长写让人停不下来的深度文章。

话题：{topic}{background_text}

写作要求：
- 开头第一句必须是一个反常识的观点或震惊的数据，吸引读者继续读
- 不要用"首先、其次、最后"这种套路结构
- 每个观点配一个具体的真实案例或比喻
- 结尾要有一个让读者思考的开放性问题
- 语言口语化，像在和朋友聊天，不像论文
- 绝对禁止出现："总的来说"、"值得注意的是"、"不难发现"这类烂大街的表达
- 正文使用 Markdown 格式，各部分用 ## 标题分隔
- 总字数 800-1200字

请生成文章，格式严格如下，不要有其他任何内容：
===TITLE===
这里写标题
===CONTENT===
这里写正文"""

    try:
        raw = _call_llm(prompt)

        # ── 主解析：按分隔符切割 ──────────────────────────────────────
        # 比 JSON 解析稳定得多：不受引号、换行、特殊字符影响
        if "===TITLE===" in raw and "===CONTENT===" in raw:
            after_title = raw.split("===TITLE===", 1)[1]
            title_part, content_part = after_title.split("===CONTENT===", 1)
            title = title_part.strip()
            content = content_part.strip()
            if title and content:
                return {"title": title, "content": content}

        # ── 备用解析1：正则提取 title / content 字段 ─────────────────
        # 应对模型忽略分隔符、仍然输出 JSON 的情况
        import re
        title_m = re.search(r'"title"\s*:\s*"(.+?)"', raw, re.DOTALL)
        content_m = re.search(r'"content"\s*:\s*"(.*?)"\s*}', raw, re.DOTALL)
        if title_m and content_m:
            return {
                "title": title_m.group(1).strip(),
                "content": content_m.group(1).strip(),
            }

        # ── 备用解析2：把整个输出当正文，话题名作标题 ────────────────
        # 最后兜底，保证函数总能返回有效内容
        print(f"⚠️  文章生成：分隔符和正则均未匹配，使用原始输出")
        return {"title": topic, "content": raw.strip()}

    except Exception as e:
        print(f"⚠️  文章生成失败（{topic}）：{e}")
        return {"title": topic, "content": f"文章生成失败：{e}"}


# ── 工具 7：保存文章 ─────────────────────────────────────────────────

def save_article(title: str, content: str) -> str:
    """
    保存文章为 Markdown 文件到 output/ 目录。

    文件名格式：output/{日期}_{标题}.md
    文件头部加 front matter 元数据，方便后续用静态站点生成器处理。

    Args:
        title: 文章标题（用于生成文件名）
        content: 文章正文（Markdown 格式）

    返回：保存成功的文件绝对路径
    """
    try:
        # 输出目录在项目根目录下的 output/
        output_dir = Path(__file__).parent.parent / "output"
        output_dir.mkdir(exist_ok=True)

        today = datetime.now().strftime("%Y-%m-%d")

        # 清理标题中不适合作文件名的字符
        safe_title = "".join(
            c if c.isalnum() or c in "-_ 。，" else "_"
            for c in title
        ).strip()[:50]  # 限制文件名长度

        filename = f"{today}_{safe_title}.md"
        filepath = output_dir / filename

        # front matter：供 Jekyll / Hugo 等静态站点生成器识别
        front_matter = f"""---
date: {today}
title: {title}
source: 热点Agent自动生成
---

"""
        full_content = front_matter + f"# {title}\n\n" + content

        filepath.write_text(full_content, encoding="utf-8")
        return str(filepath.resolve())

    except Exception as e:
        return f"保存失败：{e}"
