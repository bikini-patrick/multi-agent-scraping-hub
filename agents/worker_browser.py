"""Worker C: Interactive Browser Agent with Hybrid Zero-Token DOM Extraction + Autonomous Site Explorer."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from urllib.parse import quote
import re

from llm_client import LLMClient, chat_json_compat
from schemas import RawProductOffer, SubTask
from tools.browser_pool import BrowserPool, HumanGateHandler
from tools.dom_cleaner import (
    extract_price_dense_blocks,
    html_to_compact_blocks,
    valid_http_url,
)
from tools.hybrid_extractors import try_hybrid_list_extraction
from tools.site_explorer import explore_unknown_site

BROWSER_EXTRACT_PROMPT = """你是电商浏览器页面解析智能体（Browser DOM Extraction Agent）。
输入是由真实浏览器渲染并清洗后的电商搜索页或商品详情页文本（含 [商品标题](链接) 与价格块）。
请提取与目标商品匹配的真实在售商品列表。
严格规则：
1. 只能提取页面文本中真实存在的商品、价格与链接，严禁猜测或编造！
2. 过滤明显的广告配件、无关周边工具或定金专拍链接。
3. 严格输出 JSON 对象：
{
  "offers": [
    {
      "title": "商品完整标题",
      "price_text": "页面显示的价格原文（如 ¥18.50 或 ¥260.00/袋）",
      "price_cny": 18.5,
      "unit": "销售单位（如 件、kg、袋、斤，页面未标明可填 件）",
      "spec": "标题或属性中体现的规格/净重/型号",
      "moq": "起批量或成交量信息（如 2袋起批，无则留空）",
      "shop_name": "店铺或供应商名称（无则留空）",
      "url": "https://..."
    }
  ]
}"""


def _encode_1688_keywords(kw: str) -> str:
    """1688 selloffer search decodes `keywords` as GBK/GB18030, not UTF-8."""
    return quote(kw.strip(), encoding="gb18030", errors="ignore")


PLATFORM_META: dict[str, tuple[str, Any]] = {
    "browser_1688": (
        "1688批发",
        lambda kw: f"https://s.1688.com/selloffer/offer_search.htm?keywords={_encode_1688_keywords(kw)}",
    ),
    "browser_taobao": (
        "淘宝/天猫",
        lambda kw: f"https://s.taobao.com/search?q={quote(kw.strip())}&ie=utf8",
    ),
    "browser_jd": (
        "京东",
        lambda kw: f"https://search.jd.com/Search?keyword={quote(kw.strip())}&enc=utf-8",
    ),
}


def build_browser_url(subtask: SubTask) -> tuple[str, str]:
    if subtask.target_url:
        label = PLATFORM_META.get(subtask.channel, ("自主探索网页", None))[0]
        return label, subtask.target_url
    if subtask.channel in PLATFORM_META:
        label, builder = PLATFORM_META[subtask.channel]
        return label, builder(subtask.search_query)
    raise ValueError(f"不支持的浏览器渠道: {subtask.channel}")


def _cjk_query_bigrams(text: str) -> list[str]:
    """Generate alphanumeric tokens and 2-char Chinese bigrams for resilient compound-name matching."""
    low = (text or "").lower()
    alnum = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", low)
    cjk_runs = re.findall(r"[\u4e00-\u9fff]+", low)
    bigrams: list[str] = []
    for run in cjk_runs:
        if len(run) == 2:
            bigrams.append(run)
        elif len(run) > 2:
            bigrams.extend(run[i : i + 2] for i in range(len(run) - 1))
    return list(dict.fromkeys([*alnum, *bigrams]))


def _matches_product_tokens(title: str, product_name: str, search_query: str) -> bool:
    low = (title or "").lower()
    if not low:
        return False
    # Fast exact token check first
    raw_words = [
        t.lower()
        for t in (product_name + " " + search_query).split()
        if len(t.strip()) >= 2
    ]
    if raw_words and any(w in low for w in raw_words):
        return True
    # Resilient CJK bigram overlap for compound terms like "长石透明釉料" vs "透明长石粉...玻璃釉料"
    grams = _cjk_query_bigrams(product_name or search_query)
    if not grams:
        return True
    hits = sum(1 for g in grams if g in low)
    min_needed = 2 if len(grams) >= 3 else 1
    return hits >= min_needed


def run_browser_worker(
    subtask: SubTask,
    llm: LLMClient,
    browser_pool: BrowserPool | None,
    *,
    provider: str = "qwen",
    gate_handler: HumanGateHandler | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    if browser_pool is None:
        return [], "未初始化浏览器连接池（BrowserPool）"

    platform_label, target_url = build_browser_url(subtask)

    # Use Autonomous Site Explorer when pointing at an arbitrary unknown website URL
    if subtask.channel == "direct_url" and subtask.target_url:
        if on_progress:
            on_progress(f"启动自主网页探索智能体：{target_url[:60]}…")
        rendered = explore_unknown_site(
            target_url,
            product_name=subtask.product_name,
            search_query=subtask.search_query,
            browser_pool=browser_pool,
            llm=llm,
            provider=provider,
            max_steps=3,
            gate_handler=gate_handler,
        )
    else:
        rendered = browser_pool.fetch_rendered_page(
            target_url,
            channel=subtask.channel,
            scroll_steps=2,
            wait_sec=1.8,
            gate_handler=gate_handler,
            on_progress=on_progress,
        )

    if not rendered.get("ok"):
        return [], str(rendered.get("reason") or "浏览器页面未就绪")

    raw_html = rendered.get("html", "")

    # 1. Fast Zero-Token Hybrid Native DOM Extraction for known e-commerce search pages
    if not subtask.target_url and subtask.channel in PLATFORM_META:
        if on_progress:
            on_progress(f"{platform_label} 页面已就绪，正在执行 DOM / 内嵌 JSON 极速提取…")
        hybrid_cards = try_hybrid_list_extraction(
            subtask.channel,
            raw_html,
            max_items=subtask.max_items + 3,
        )
        matched_hybrid = [
            c
            for c in hybrid_cards
            if _matches_product_tokens(
                c.get("title", ""), subtask.product_name, subtask.search_query
            )
        ][: subtask.max_items]
        if len(matched_hybrid) >= 1:
            return [
                RawProductOffer(
                    task_id=subtask.task_id,
                    product_name=subtask.product_name,
                    channel=subtask.channel,
                    platform_label=platform_label,
                    title=c["title"],
                    price_text=c["price_text"],
                    price_cny=c["price_cny"],
                    unit=c["unit"],
                    spec=c["spec"],
                    moq=c["moq"],
                    shop_name=c["shop_name"],
                    url=c["url"],
                    extraction_method="hybrid_dom",
                ).model_dump()
                for c in matched_hybrid
            ], ""

    # 2. Fallback to LLM Structured Extraction for unknown layouts or sparse DOM results
    dom_cap = 9500 if provider == "ollama" else 18000
    compact_dom = html_to_compact_blocks(
        raw_html,
        base_url=rendered.get("url", target_url),
        max_chars=dom_cap,
    )
    if provider == "ollama":
        compact_dom = extract_price_dense_blocks(compact_dom, max_chars=2200)
        if not compact_dom:
            return [], f"{platform_label} 页面未检测到明确价格区块"
    if len(compact_dom) < 40:
        return [], f"{platform_label} 页面渲染内容为空"

    payload = {
        "platform": platform_label,
        "page_url": rendered.get("url", target_url),
        "target_product": subtask.product_name,
        "target_spec": subtask.target_spec,
        "target_unit": subtask.target_unit,
        "max_items": subtask.max_items,
        "rendered_dom_blocks": compact_dom,
    }
    if on_progress:
        on_progress(f"页面文本清洗完成（{len(compact_dom)} 字），正在流式提取商品…")
    parsed = chat_json_compat(
        llm,
        BROWSER_EXTRACT_PROMPT,
        payload,
        provider=provider,
        on_chunk=(lambda _r, p: on_progress(p)) if on_progress else None,
    )
    offers: list[dict[str, Any]] = []
    for item in (parsed.get("offers") or [])[: subtask.max_items]:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        price_val = item.get("price_cny")
        price_num = (
            float(price_val)
            if isinstance(price_val, (int, float))
            and not isinstance(price_val, bool)
            and price_val > 0
            else None
        )
        price_text = str(item.get("price_text") or "").strip()
        if not title or (price_num is None and not price_text):
            continue
        url = valid_http_url(str(item.get("url") or ""))
        if not url and subtask.target_url:
            url = valid_http_url(rendered.get("url") or subtask.target_url)
        offers.append(
            RawProductOffer(
                task_id=subtask.task_id,
                product_name=subtask.product_name,
                channel=subtask.channel,
                platform_label=platform_label,
                title=title[:200],
                price_text=price_text[:80],
                price_cny=price_num,
                unit=str(item.get("unit") or "").strip()[:30],
                spec=str(item.get("spec") or "").strip()[:120],
                moq=str(item.get("moq") or "").strip()[:60],
                shop_name=str(item.get("shop_name") or "").strip()[:80],
                url=url,
                extraction_method="llm_dom",
            ).model_dump()
        )
    return offers, ""
