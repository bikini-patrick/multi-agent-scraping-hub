"""Worker B: Public B2B & Direct Static Page Agent with verified page URLs."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any
from urllib.parse import quote

import httpx

from llm_client import LLMClient, chat_json_compat
from schemas import RawProductOffer, SubTask
from tools.dom_cleaner import (
    decode_html_bytes,
    extract_price_dense_blocks,
    html_to_compact_blocks,
    valid_http_url,
)

PUBLIC_PAGE_EXTRACT_PROMPT = """你是公开网页商品与行情数据抽取智能体（Worker Public Web Agent）。
输入是从目标网页实时抓取并清洗后的真实文本与链接块（链接格式为 [文本](https://...)）。
请从中提取与目标商品相关的真实商品报价或现货行情记录。
严格规则：
1. 只能根据提供的网页文本提取，严禁编造任何未在文本中出现的价格、商家或链接！
2. 必须将该条报价对应的网页内真实链接（或该来源页顶部的来源 URL）原样填入 url。
3. 若网页内容与目标商品无关或不含任何有效价格数字，offers 返回 []。
4. 严格输出 JSON 对象：
{
  "offers": [
    {
      "platform_label": "站点名称（如 生意社 / 百度爱采购 / ChemicalBook / 公开网页）",
      "title": "商品或原料名称",
      "price_text": "网页原始报价文字（如 7650元/吨 或 ¥15.80/kg）",
      "price_cny": 7650.0,
      "unit": "网页上的原始计价单位（如 吨、kg、件、袋）",
      "spec": "网页标明的牌号/纯度/规格/产地",
      "moq": "起订量（无则留空）",
      "shop_name": "报价企业/市场名称（无则留空）",
      "url": "https://..."
    }
  ]
}"""

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.7",
}

MARKDOWN_URL_RE = re.compile(r"\]\((https?://[^\s)]+)\)")


def _candidate_public_urls(subtask: SubTask) -> list[tuple[str, str]]:
    if subtask.target_url:
        return [("指定公开页", subtask.target_url)]
    # Strip site names that Supervisor might have appended into search_query
    kw = re.sub(r"(?:生意社|爱采购|报价|价格)", " ", subtask.search_query).strip()
    kw = re.sub(r"\s+", " ", kw) or subtask.product_name
    return [
        (
            "ChemicalBook化工目录",
            f"https://www.chemicalbook.com/Search.aspx?keyword={quote(kw)}",
        ),
        (
            "公开B2B行情索引",
            f"https://www.bing.com/search?q={quote(kw + ' 现货 报价 元/吨 OR 元/kg (site:100ppi.com OR site:b2b.baidu.com)')}&mkt=zh-CN",
        ),
        (
            "360工业品公开索引",
            f"https://www.so.com/s?q={quote(kw + ' 批发价格 报价 生意社')}",
        ),
    ]


def run_public_worker(
    subtask: SubTask,
    llm: LLMClient,
    *,
    provider: str = "qwen",
    on_progress: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    targets = _candidate_public_urls(subtask)
    combined_blocks: list[str] = []
    verified_page_urls: list[str] = []
    seen_in_html_urls: set[str] = set()
    fetch_errors: list[str] = []

    with httpx.Client(
        timeout=15.0,
        follow_redirects=True,
        headers=DEFAULT_HEADERS,
    ) as client:
        for idx_t, (label, url) in enumerate(targets, 1):
            if on_progress:
                on_progress(f"[{idx_t}/{len(targets)}] 正在请求 {label}…")
            try:
                resp = client.get(url)
                if resp.status_code >= 400:
                    fetch_errors.append(f"{label} HTTP {resp.status_code}")
                    continue
                final_url = valid_http_url(str(resp.url))
                # Skip captcha redirect interstitials
                if "captcha" in final_url.lower() or "antip" in final_url.lower():
                    continue
                html_text = (
                    decode_html_bytes(resp.content, getattr(resp, "encoding", None))
                    if hasattr(resp, "content") and isinstance(resp.content, bytes)
                    else resp.text
                )
                per_page_cap = 4500 if provider == "ollama" else 9000
                cleaned = html_to_compact_blocks(
                    html_text,
                    base_url=final_url,
                    max_chars=per_page_cap,
                )
                if len(cleaned) >= 80:
                    if on_progress:
                        on_progress(
                            f"[{idx_t}/{len(targets)}] {label} 响应就绪（清洗正文 {len(cleaned)} 字）"
                        )
                    if final_url:
                        verified_page_urls.append(final_url)
                        seen_in_html_urls.add(final_url)
                    for found_u in MARKDOWN_URL_RE.findall(cleaned):
                        vu = valid_http_url(found_u)
                        if vu:
                            seen_in_html_urls.add(vu)
                    combined_blocks.append(
                        f"=== 来源: {label} | 页面URL: {final_url} ===\n{cleaned}"
                    )
            except httpx.HTTPError as exc:
                fetch_errors.append(f"{label} 请求失败: {type(exc).__name__}")

    if not combined_blocks:
        return [], "；".join(fetch_errors) or "公开网页未获取到有效正文"

    joined_content = "\n\n".join(combined_blocks)
    if provider == "ollama":
        joined_content = extract_price_dense_blocks(joined_content, max_chars=2000)
        if not joined_content:
            if on_progress:
                on_progress("公开页面未检测到明确价格数字，已秒级跳过模型推理")
            return [], ""
    else:
        joined_content = joined_content[:22000]

    if on_progress:
        on_progress(f"已提炼含价核心块（{len(joined_content)} 字），开始流式抽取价格…")
    payload = {
        "target_product": subtask.product_name,
        "target_spec": subtask.target_spec,
        "target_unit": subtask.target_unit,
        "max_items": subtask.max_items,
        "web_pages_content": joined_content,
    }
    parsed = chat_json_compat(
        llm,
        PUBLIC_PAGE_EXTRACT_PROMPT,
        payload,
        provider=provider,
        on_chunk=(lambda _r, p: on_progress(p)) if on_progress else None,
    )
    offers: list[dict[str, Any]] = []
    fallback_page_url = verified_page_urls[0] if verified_page_urls else valid_http_url(subtask.target_url)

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

        raw_u = valid_http_url(str(item.get("url") or ""))
        # Ensure URL is genuinely present in scraped HTML (never hallucinated)
        if raw_u and seen_in_html_urls and raw_u not in seen_in_html_urls:
            # Check prefix match in case of trailing slash normalization
            matched = next(
                (u for u in seen_in_html_urls if u.rstrip("/") == raw_u.rstrip("/")),
                "",
            )
            raw_u = matched
        final_offer_url = raw_u or fallback_page_url

        offers.append(
            RawProductOffer(
                task_id=subtask.task_id,
                product_name=subtask.product_name,
                channel=subtask.channel,
                platform_label=str(item.get("platform_label") or "公开B2B行情").strip()[
                    :40
                ],
                title=title[:200],
                price_text=price_text[:80],
                price_cny=price_num,
                unit=str(item.get("unit") or "").strip()[:30],
                spec=str(item.get("spec") or "").strip()[:120],
                moq=str(item.get("moq") or "").strip()[:60],
                shop_name=str(item.get("shop_name") or "").strip()[:80],
                url=final_offer_url,
            ).model_dump()
        )
    return offers, ""
