"""Worker B: Public B2B & Direct Static Page Agent with verified page URLs."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any
from urllib.parse import quote

import httpx

from agents.worker_browser import _matches_product_tokens
from llm_client import LLMClient, chat_json_compat
from schemas import RawProductOffer, SubTask
from tools.dom_cleaner import (
    decode_html_bytes,
    extract_price_dense_blocks,
    html_to_compact_blocks,
    valid_http_url,
)
from tools.hybrid_extractors import (
    extract_1688_search_cards,
    extract_so_organic_snippets,
    parse_weight_kg_from_text,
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
      "platform_label": "站点名称（如 供应商网 / 生意社 / 1688公开目录 / 百度爱采购 / 公开网页）",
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


def _clean_b2b_keyword(raw_query: str, fallback_name: str) -> str:
    kw = re.sub(
        r"(?:生意社|爱采购|供应商网|现货|批发价格|批发价|批发|市场行情|行情|报价|价格)",
        " ",
        raw_query or "",
    ).strip()
    kw = re.sub(r"\s+", " ", kw)
    return kw or fallback_name.strip()


def _candidate_public_urls(subtask: SubTask) -> list[tuple[str, str]]:
    if subtask.target_url:
        return [("指定公开页", subtask.target_url)]
    kw = _clean_b2b_keyword(subtask.search_query, subtask.product_name)
    gbk_hex = kw.encode("gb18030", errors="ignore").hex().upper()
    candidates: list[tuple[str, str]] = []
    if gbk_hex:
        candidates.append(
            ("1688公开行情目录", f"https://www.1688.com/jiage/-{gbk_hex}.html")
        )
    candidates.extend(
        [
            (
                "供应商网B2B索引",
                f"https://www.so.com/s?q={quote(kw + ' 价格 site:gys.cn')}",
            ),
            (
                "公开B2B现货行情索引",
                f"https://www.so.com/s?q={quote(kw + ' 报价 元/吨 OR 元/千克 生意社')}",
            ),
        ]
    )
    return candidates


def _infer_public_1688_card_unit(
    card: dict[str, Any],
    target_unit: str,
) -> tuple[str, float | None]:
    """Refine unit & net_weight_kg for public 1688 directory cards when unit wasn't printed on outer badge."""
    unit = str(card.get("unit") or "").strip()
    title = str(card.get("title") or "")
    net_kg = parse_weight_kg_from_text(title)
    if net_kg and net_kg >= 1.0:
        for pack in ("袋", "包", "桶", "箱", "瓶", "罐"):
            if (
                f"/{pack}" in title
                or f"每{pack}" in title
                or f"{pack}装" in title
                or re.search(rf"\d+\s*(?:kg|千克|公斤|斤)\s*{pack}", title, re.IGNORECASE)
            ):
                return pack, net_kg
    if unit and unit != "件":
        return unit, net_kg
    need_kg = any(k in target_unit.lower() for k in ("kg", "千克", "公斤"))
    price = float(card.get("price_cny") or 0)
    if need_kg and 0 < price < 120 and any(
        w in title for w in ("粉", "土", "颗粒", "树脂", "塑料", "PP", "PE", "PVC", "ABS", "釉", "钙", "硅", "砂", "料")
    ):
        # Bulk industrial powders/resins priced at ¥0.2~¥90 on 1688 without "/袋" are quoted per kg/千克
        return "kg", 1.0
    return unit or "件", net_kg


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
    direct_native_offers: list[dict[str, Any]] = []

    # Bypass local overseas HTTP proxies (`trust_env=False`) for domestic Chinese B2B & search portals
    with httpx.Client(
        timeout=15.0,
        follow_redirects=True,
        headers=DEFAULT_HEADERS,
        trust_env=bool(subtask.target_url),
    ) as client:
        for idx_t, (label, url) in enumerate(targets, 1):
            if on_progress:
                on_progress(f"[{idx_t}/{len(targets)}] 正在请求 {label}…")
            try:
                req_headers = {"Referer": "https://www.so.com/"} if "so.com/" in url else None
                resp = client.get(url, headers=req_headers)
                if resp.status_code >= 400:
                    fetch_errors.append(f"{label} HTTP {resp.status_code}")
                    continue
                final_url = valid_http_url(str(resp.url) or url)
                low_final = final_url.lower()
                if any(g in low_final for g in ("captcha", "antip", "punish", "verify")):
                    continue

                html_text = (
                    decode_html_bytes(resp.content, getattr(resp, "encoding", None))
                    if hasattr(resp, "content") and isinstance(resp.content, bytes)
                    else resp.text
                )

                # Fast Path A: 1688 static public `/jiage/` directory -> 0-token native DOM card extraction
                if "1688.com/jiage/" in low_final or "1688.com/chanpin/" in low_final:
                    cards_1688 = extract_1688_search_cards(
                        html_text, max_items=subtask.max_items + 3
                    )
                    matched_1688 = [
                        c
                        for c in cards_1688
                        if _matches_product_tokens(
                            c.get("title", ""), subtask.product_name, subtask.search_query
                        )
                    ]
                    if matched_1688:
                        if on_progress:
                            on_progress(
                                f"[{idx_t}/{len(targets)}] {label} 原生提取到 {len(matched_1688)} 条公开批发报价"
                            )
                        for c in matched_1688[: max(2, subtask.max_items - 2)]:
                            u_fixed, nw_kg = _infer_public_1688_card_unit(c, subtask.target_unit)
                            direct_native_offers.append(
                                RawProductOffer(
                                    task_id=subtask.task_id,
                                    product_name=subtask.product_name,
                                    channel=subtask.channel,
                                    platform_label="1688公开行情",
                                    title=c["title"],
                                    price_text=f"¥{c['price_cny']:g}/{u_fixed}",
                                    price_cny=c["price_cny"],
                                    unit=u_fixed,
                                    spec=f"{nw_kg:g}kg/件" if nw_kg and nw_kg > 1 else "",
                                    moq=c.get("moq", ""),
                                    net_weight_kg=nw_kg,
                                    shop_name=c.get("shop_name", ""),
                                    url=c["url"],
                                    extraction_method="hybrid_dom",
                                ).model_dump()
                            )
                        continue

                # Fast Path B: 360 Search (`www.so.com/s`) organic B2B cards with direct `data-mdurl` links
                if "so.com/s" in low_final:
                    so_cards = extract_so_organic_snippets(html_text, max_cards=8)
                    if so_cards:
                        lines = []
                        for sc in so_cards:
                            seen_in_html_urls.add(sc["url"])
                            verified_page_urls.append(sc["url"])
                            lines.append(f"- [{sc['title']}]({sc['url']})\n  摘要: {sc['snippet']}")
                        block_txt = "\n".join(lines)
                        if extract_price_dense_blocks(block_txt, max_chars=2500):
                            if on_progress:
                                on_progress(
                                    f"[{idx_t}/{len(targets)}] {label} 提取到 {len(so_cards)} 条 B2B 索引摘要"
                                )
                            combined_blocks.append(
                                f"=== 来源: {label} ===\n{block_txt}"
                            )
                        continue

                # Generic HTML Page Path (direct target_url or custom/mocked B2B HTML)
                per_page_cap = 5500 if provider == "ollama" else 9000
                cleaned = html_to_compact_blocks(
                    html_text,
                    base_url=final_url,
                    max_chars=per_page_cap,
                )
                if len(cleaned) >= 50:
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

    # On slow local Ollama GPUs, if 0-token native public extraction already collected enough offers
    # and no extra B2B blocks have prices, return immediately without burning GPU time!
    if not combined_blocks:
        if direct_native_offers:
            return direct_native_offers[: subtask.max_items], ""
        return [], "；".join(fetch_errors) or "公开网页未获取到有效正文"

    joined_content = "\n\n".join(combined_blocks)
    if provider == "ollama":
        if len(direct_native_offers) >= 3:
            return direct_native_offers[: subtask.max_items], ""
        joined_content = extract_price_dense_blocks(joined_content, max_chars=2000)
        if not joined_content:
            if direct_native_offers:
                return direct_native_offers[: subtask.max_items], ""
            if on_progress:
                on_progress("公开页面未检测到明确价格数字，已秒级跳过模型推理")
            return [], ""
    else:
        joined_content = joined_content[:22000]

    remaining_slots = max(2, subtask.max_items - len(direct_native_offers))
    if on_progress:
        on_progress(f"已提炼含价核心块（{len(joined_content)} 字），开始流式抽取价格…")
    payload = {
        "target_product": subtask.product_name,
        "target_spec": subtask.target_spec,
        "target_unit": subtask.target_unit,
        "max_items": remaining_slots,
        "web_pages_content": joined_content,
    }
    parsed = chat_json_compat(
        llm,
        PUBLIC_PAGE_EXTRACT_PROMPT,
        payload,
        provider=provider,
        on_chunk=(lambda _r, p: on_progress(p)) if on_progress else None,
    )
    offers: list[dict[str, Any]] = list(direct_native_offers)
    fallback_page_url = (
        verified_page_urls[0] if verified_page_urls else valid_http_url(subtask.target_url)
    )

    for item in (parsed.get("offers") or [])[:remaining_slots]:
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
        if raw_u and seen_in_html_urls and raw_u not in seen_in_html_urls:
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
                platform_label=str(item.get("platform_label") or "公开B2B行情").strip()[:40],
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
    return offers[: subtask.max_items], ""
