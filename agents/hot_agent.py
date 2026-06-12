"""
hot_agent.py - 热点文章生成 Agent

流程：
  步骤1：并行抓取四个平台热榜（微博 / 知乎 / 今日头条 / Hacker News）
  步骤2：合并热点，调用 LLM 筛选出 5 个最有价值的话题
  步骤3：对每个话题调用 LLM 生成深度文章
  步骤4：把文章保存到本地 output/ 目录
  步骤5：打印汇总报告

与主项目 agent.py 的区别：
  - 主项目是通用 ReAct Agent（LLM 自主决定调哪个工具）
  - 这个 Agent 流程固定、步骤明确，适合用编排式（Orchestration）而非 ReAct
  - 工具调用由代码直接调度，LLM 只负责"理解和生成"的部分
"""

import time
import threading
from typing import List, Dict

from agents.hot_tools import (
    fetch_weibo_hot,
    fetch_zhihu_hot,
    fetch_toutiao_hot,
    fetch_hackernews_hot,
    fetch_gossip_hot,
    select_topics,
    write_article,
    save_article,
)


class HotArticleAgent:
    def __init__(self):
        # 记录每个平台的爬取结果，key = 平台名，value = 热点列表
        self._platform_results: Dict[str, list] = {}
        self._lock = threading.Lock()  # 多线程写入时加锁

    # ── 步骤1：并行抓取热榜 ───────────────────────────────────────────

    def _fetch_platform(self, name: str, fetch_fn) -> None:
        """单个平台的抓取任务，结果写入 self._platform_results。"""
        print(f"  📡 开始抓取：{name}")
        items = fetch_fn()
        with self._lock:
            self._platform_results[name] = items
        print(f"  ✅ {name} 抓取完成，共 {len(items)} 条")

    def _fetch_all_platforms(self) -> list:
        """
        用多线程并行抓取四个平台，节省总等待时间。
        所有平台抓取完成后，把结果合并为统一格式的列表返回。
        """
        platforms = [
            ("微博热搜", fetch_weibo_hot),
            ("知乎热榜", fetch_zhihu_hot),
            ("今日头条", fetch_toutiao_hot),
            ("Hacker News", fetch_hackernews_hot),
            ("娱乐八卦", fetch_gossip_hot),
        ]

        threads = []
        for name, fn in platforms:
            t = threading.Thread(target=self._fetch_platform, args=(name, fn))
            t.start()
            threads.append(t)

        # 等待所有线程完成
        for t in threads:
            t.join()

        # 合并：给每条热点加上 source 字段，方便后续 LLM 知道来源
        all_items = []
        for platform_name, items in self._platform_results.items():
            for item in items:
                all_items.append({**item, "source": platform_name})

        return all_items

    # ── 主流程 run() ──────────────────────────────────────────────────

    def run(self, top_n: int = 5) -> List[str]:
        """
        执行完整的热点文章生成流程。

        Args:
            top_n: 生成文章的数量（从热点中筛选几个话题）

        Returns:
            生成的文章文件路径列表
        """
        start_time = time.time()
        saved_paths = []

        print("\n" + "=" * 60)
        print("🔥 热点文章生成 Agent 启动")
        print("=" * 60)

        # ── 步骤1：并行抓取四个平台热榜 ──────────────────────────────
        print("\n📋 步骤1：并行抓取各平台热榜...")
        all_hot = self._fetch_all_platforms()
        total = len(all_hot)
        print(f"  共抓取到 {total} 条热点（来自 {len(self._platform_results)} 个平台）")

        if total == 0:
            print("❌ 所有平台均抓取失败，任务终止。请检查网络连接。")
            return []

        # ── 步骤2：LLM 筛选最有价值的话题 ────────────────────────────
        print(f"\n🤖 步骤2：调用 LLM 筛选 Top {top_n} 话题...")
        topics = select_topics(all_hot, top_n=top_n)

        if not topics:
            print("❌ 话题筛选失败，任务终止。")
            return []

        print(f"  筛选出 {len(topics)} 个话题：")
        for i, t in enumerate(topics, 1):
            print(f"  {i}. 【{t.get('source', '?')}】{t.get('topic', '?')}")
            print(f"     理由：{t.get('reason', '')}")

        # ── 步骤3 & 4：逐个话题生成文章并保存 ─────────────────────────
        print(f"\n✍️  步骤3：逐个话题生成文章并保存...")
        for i, topic_info in enumerate(topics, 1):
            topic = topic_info.get("topic", "")
            source = topic_info.get("source", "")
            reason = topic_info.get("reason", "")

            print(f"\n  [{i}/{len(topics)}] 正在生成：{topic}")

            # 生成文章（把筛选理由作为背景信息传入，辅助 LLM 理解选题角度）
            article = write_article(topic=topic, source=source, background=reason)
            title = article.get("title", topic)
            content = article.get("content", "")

            if not content or content.startswith("文章生成失败"):
                print(f"  ⚠️  文章生成失败，跳过：{topic}")
                continue

            # 保存文章
            path = save_article(title=title, content=content)
            if path.startswith("保存失败"):
                print(f"  ⚠️  {path}")
            else:
                saved_paths.append(path)
                print(f"  💾 已保存：{path}")

        # ── 步骤5：汇总报告 ───────────────────────────────────────────
        elapsed = time.time() - start_time
        print("\n" + "=" * 60)
        print("📊 汇总报告")
        print("=" * 60)
        print(f"  抓取平台数：{len(self._platform_results)}")
        print(f"  抓取热点总数：{total}")
        print(f"  筛选话题数：{len(topics)}")
        print(f"  成功生成文章：{len(saved_paths)} 篇")
        print(f"  总耗时：{elapsed:.1f} 秒")
        print("\n  生成的文章：")
        for p in saved_paths:
            print(f"    📄 {p}")
        print("=" * 60)

        return saved_paths
