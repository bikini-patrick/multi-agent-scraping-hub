"""Worker A: Search & Market Grounding Agent with verified search_info URL binding."""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable
from typing import Any
from urllib.parse import quote

import httpx

from agents.worker_browser import _matches_product_tokens
from agents.worker_public import (
    _clean_b2b_keyword,
    _infer_public_1688_card_unit,
    normalize_extracted_price_and_unit,
)
from llm_client import LLMClient, chat_json_compat
from schemas import RawProductOffer, SubTask, now_iso
from tools.dom_cleaner import (
    decode_html_bytes,
    extract_price_dense_blocks,
    html_to_compact_blocks,
    valid_http_url,
)
from tools.hybrid_extractors import (
    extract_1688_search_cards,
    extract_so_organic_snippets,
)

SEARCH_EXTRACT_PROMPT = """你是联网广域商品比价采集智能体（Worker Search Agent）。
请基于联网搜索结果，提取与目标商品匹配的真实公开报价信息。
严格规则：
1. 只能提取搜索结果中有明确价格数字的真实商品或现货行情，严禁凭空编造价格或虚构链接！
2. 每条报价必须填写 ref_index（整数，对应你引用的搜索结果编号，如 [ref_1] 则填 1，[ref_2] 则填 2）。
3. 若提供的文本中已直接包含 [标题](https://...) 链接，也可原样填入 url；不确定时 url 留空 ""（系统会根据 ref_index 自动绑定真实源链接）。
4. 若搜索结果中没有可靠报价，offers 返回空数组 []。
5. 严格输出纯 JSON 对象，不要包含 Markdown 代码块之外的多余解释：
{
  "offers": [
    {
      "ref_index": 1,
      "platform_label": "来源平台名称（如1688/百度爱采购/生意社/金投网/化工网等）",
      "title": "商品或行情标题",
      "price_text": "原始价格文本（如 ¥7850/吨 或 ¥12.5/kg）",
      "price_cny": 7850.0,
      "unit": "对应的计价单位（如 吨、kg、袋、件）",
      "spec": "规格型号或包装说明",
      "moq": "起订量说明（未知留空）",
      "shop_name": "商家或报价来源名（未知留空）",
      "url": ""
    }
  ]
}"""


def _fetch_domestic_search_snippets(
    query: str,
    product_name: str,
    *,
    max_chars: int = 12000,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect price-bearing search snippets, verified snippet source refs, and distinct 1688 `/kq/` cards."""
    kw = _clean_b2b_keyword(query, product_name)
    core_name = _clean_b2b_keyword(product_name, kw)
    search_urls = [
        f"https://www.so.com/s?q={quote(kw + ' 价格 报价 site:gys.cn')}",
        f"https://www.so.com/s?q={quote(kw + ' 现货 报价 元')}",
    ]
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "zh-CN,zh;q=0.9",
    }
    collected_blocks: list[str] = []
    snippet_sources: list[dict[str, Any]] = []
    fallback_1688_cards: list[dict[str, Any]] = []
    so_rate_limited = False

    with httpx.Client(
        timeout=12.0,
        follow_redirects=True,
        headers=headers,
        trust_env=False,
    ) as client:
        for u in search_urls:
            if so_rate_limited and "so.com/" in u:
                continue
            try:
                req_headers = {"Referer": "https://www.so.com/"} if "so.com/" in u else None
                resp = client.get(u, headers=req_headers)
                if resp.status_code >= 400:
                    continue
                final_u = str(resp.url).lower()
                if any(g in final_u for g in ("captcha", "qcaptcha", "antip", "verify")):
                    if "so.com" in final_u:
                        so_rate_limited = True
                    continue
                html_txt = decode_html_bytes(resp.content, getattr(resp, "encoding", None))
                if "访问异常页面" in html_txt[:600]:
                    so_rate_limited = True
                    continue
                if "so.com/s" in final_u:
                    cards = extract_so_organic_snippets(html_txt, max_cards=8)
                    if cards:
                        numbered_lines: list[str] = []
                        for c in cards:
                            ref_no = len(snippet_sources) + 1
                            site_lbl = "供应商网" if "gys.cn" in c["url"] else "公开搜索源"
                            snippet_sources.append(
                                {
                                    "index": ref_no,
                                    "title": c["title"],
                                    "url": c["url"],
                                    "site_name": site_lbl,
                                }
                            )
                            numbered_lines.append(
                                f"- [ref_{ref_no}] [{c['title']}]({c['url']})\n  {c['snippet']}"
                            )
                        card_txt = "\n".join(numbered_lines)
                        if extract_price_dense_blocks(card_txt, max_chars=2500):
                            collected_blocks.append(card_txt)

                if sum(len(b) for b in collected_blocks) >= 2600:
                    break
            except httpx.HTTPError:
                continue

        # Multi-source diversity & rate-limit resilience:
        # Query 1688 public `/kq/` cross-border/spot directory (page 2 first so offers differ from `public_b2b` `/jiage/` page 1!)
        if not collected_blocks or len(snippet_sources) < 3:
            for cand_kw in dict.fromkeys([kw, core_name]):
                gbk_hex = (cand_kw or "").encode("gb18030", errors="ignore").hex().upper()
                if not gbk_hex:
                    continue
                for kq_url in (
                    f"https://s.1688.com/kq/-{gbk_hex}.html?currentPage=2",
                    f"https://s.1688.com/kq/-{gbk_hex}.html",
                ):
                    try:
                        r1688 = client.get(kq_url)
                        if r1688.status_code != 200:
                            continue
                        raw_cards = extract_1688_search_cards(
                            decode_html_bytes(r1688.content, r1688.encoding),
                            max_items=6,
                        )
                        matched = [
                            c
                            for c in raw_cards
                            if _matches_product_tokens(c.get("title", ""), product_name, cand_kw)
                        ]
                        if matched:
                            fallback_1688_cards = matched
                            break
                    except httpx.HTTPError:
                        continue
                if fallback_1688_cards:
                    break

    return "\n\n".join(collected_blocks)[:max_chars], snippet_sources, fallback_1688_cards


def _match_verified_source_url(
    item: dict[str, Any],
    by_index: dict[int, dict[str, Any]],
    all_sources: list[dict[str, Any]],
) -> tuple[str, str]:
    """Deterministically resolve the real URL & site name from DashScope search_results."""
    ref_idx = item.get("ref_index")
    if isinstance(ref_idx, str) and ref_idx.isdigit():
        ref_idx = int(ref_idx)
    if isinstance(ref_idx, int) and ref_idx in by_index:
        src = by_index[ref_idx]
        return valid_http_url(src.get("url", "")), str(src.get("site_name") or "")

    # Also check if title or price_text contains [ref_N]
    combined = f"{item.get('title', '')} {item.get('price_text', '')}"
    m = re.search(r"\[ref_(\d+)\]", combined)
    if m and int(m.group(1)) in by_index:
        src = by_index[int(m.group(1))]
        return valid_http_url(src.get("url", "")), str(src.get("site_name") or "")

    # Fallback: match by site_name or title character bigrams against verified search_results
    plat = str(item.get("platform_label") or "").strip().lower()
    title = str(item.get("title") or "").strip().lower()
    best_src = None
    best_score = 0
    for src in all_sources:
        s_url = valid_http_url(src.get("url", ""))
        if not s_url:
            continue
        s_site = str(src.get("site_name") or "").lower()
        s_title = str(src.get("title") or "").lower()
        score = 0
        if plat and s_site and (plat in s_site or s_site in plat):
            score += 4
        if len(title) >= 2:
            bigrams = {title[i : i + 2] for i in range(len(title) - 1)}
            score += sum(1 for bg in bigrams if bg in s_title)
        if score > best_score:
            best_score = score
            best_src = src

    if best_src and best_score >= 2:
        return valid_http_url(best_src.get("url", "")), str(
            best_src.get("site_name") or ""
        )
    return "", ""


def run_search_worker(
    subtask: SubTask,
    llm: LLMClient,
    *,
    provider: str = "qwen",
    on_progress: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    qwen_key, _, _ = llm.key_store.get_provider_config("qwen")
    raw_result: dict[str, Any] = {}
    search_sources: list[dict[str, Any]] = []
    qwen_search_succeeded = False

    # Use DashScope native online search ONLY when provider is 'qwen' (so 'ollama' runs 100% locally with zero API fee!)
    if provider == "qwen" and qwen_key:
        try:
            if on_progress:
                on_progress(f"正在发起全网实时检索：{subtask.search_query}…")
            clean_sq = re.sub(
                r"\b\d+(?:\.\d+)?\s*(?:kg|千克|公斤|吨|个|件|台|支|袋|桶)\b",
                " ",
                subtask.search_query,
                flags=re.IGNORECASE,
            )
            clean_sq = re.sub(r"\s+", " ", clean_sq).strip() or subtask.product_name
            if "价" not in clean_sq:
                clean_sq = f"{clean_sq} 现货报价"
            payload = {
                "product_name": subtask.product_name,
                "target_spec": subtask.target_spec,
                "target_unit": subtask.target_unit,
                "search_query": clean_sq,
                "max_items": subtask.max_items,
            }
            if hasattr(llm, "qwen_search_with_sources"):
                def _on_srcs(srcs: list[dict[str, Any]]) -> None:
                    if not on_progress:
                        return
                    sites = list(
                        dict.fromkeys(
                            str(s.get("site_name") or "").strip()
                            for s in srcs
                            if isinstance(s, dict) and str(s.get("site_name") or "").strip()
                        )
                    )[:4]
                    site_hint = f"（{'、'.join(sites)}）" if sites else ""
                    on_progress(f"已检索命中 {len(srcs)} 个网页源{site_hint}，正在流式抽取报价…")

                def _on_qwen_chunk(_raw: str, preview: str) -> None:
                    if on_progress:
                        on_progress(preview)

                qwen_fn = llm.qwen_search_with_sources
                sig = inspect.signature(qwen_fn)
                if "on_chunk" in sig.parameters:
                    raw_result, search_sources = qwen_fn(
                        SEARCH_EXTRACT_PROMPT,
                        payload,
                        on_chunk=_on_qwen_chunk if on_progress else None,
                        on_sources=_on_srcs if on_progress else None,
                    )
                else:
                    raw_result, search_sources = qwen_fn(SEARCH_EXTRACT_PROMPT, payload)
            else:
                raw_result = chat_json_compat(
                    llm,
                    SEARCH_EXTRACT_PROMPT,
                    payload,
                    provider="qwen",
                    enable_search=True,
                    on_chunk=(lambda _r, p: on_progress(p)) if on_progress else None,
                )
                qwen_search_succeeded = bool(raw_result.get("offers"))
        except Exception:
            # Fall back to domestic direct search if DashScope online search encounters a network/proxy error
            qwen_search_succeeded = False

    direct_supplement_offers: list[dict[str, Any]] = []
    if not qwen_search_succeeded:
        if on_progress:
            on_progress(f"正在抓取国内公开搜索与现货索引：{subtask.search_query}…")
        snippet_cap = 6500 if provider == "ollama" else 12000
        snippets, snippet_sources, direct_cards = _fetch_domestic_search_snippets(
            subtask.search_query,
            subtask.product_name,
            max_chars=snippet_cap,
        )
        for c in direct_cards[: subtask.max_items]:
            u_fix, nw_kg = _infer_public_1688_card_unit(c, subtask.target_unit)
            direct_supplement_offers.append(
                RawProductOffer(
                    task_id=subtask.task_id,
                    product_name=subtask.product_name,
                    channel=subtask.channel,
                    platform_label="1688现货索引",
                    title=c["title"],
                    price_text=f"¥{c['price_cny']:g}/{u_fix}",
                    price_cny=c["price_cny"],
                    unit=u_fix,
                    spec=f"{nw_kg:g}kg/件" if nw_kg and nw_kg > 1 else "",
                    moq=c.get("moq", ""),
                    net_weight_kg=nw_kg,
                    shop_name=c.get("shop_name", ""),
                    url=c["url"],
                    extraction_method="hybrid_dom",
                    raw_snippet=f"retrieved_at={now_iso()}",
                ).model_dump()
            )

        if not snippets and direct_supplement_offers:
            if on_progress:
                on_progress(f"检索命中 {len(direct_supplement_offers)} 条公开现货索引报价")
            return direct_supplement_offers[: subtask.max_items], ""

        if not snippets:
            if raw_result.get("offers") is not None and provider == "qwen" and qwen_key:
                return [], ""
            return [], "公开搜索引擎未返回含明确价格的摘要"

        if provider == "ollama":
            snippets = extract_price_dense_blocks(snippets, max_chars=2000)
            if not snippets:
                return direct_supplement_offers[: subtask.max_items], ""
        if on_progress:
            on_progress(f"已筛出含价核心片段（{len(snippets)} 字），正在流式提取报价…")
        payload = {
            "product_name": subtask.product_name,
            "target_spec": subtask.target_spec,
            "target_unit": subtask.target_unit,
            "search_page_content": snippets,
        }
        search_sources = snippet_sources
        raw_result = chat_json_compat(
            llm,
            SEARCH_EXTRACT_PROMPT,
            payload,
            provider=provider,
            on_chunk=(lambda _r, p: on_progress(p)) if on_progress else None,
        )

    by_index: dict[int, dict[str, Any]] = {}
    allowed_urls: set[str] = set()
    for src in search_sources:
        if not isinstance(src, dict):
            continue
        idx = src.get("index")
        u = valid_http_url(str(src.get("url") or ""))
        if isinstance(idx, int) and u:
            by_index[idx] = src
            allowed_urls.add(u)

    offers: list[dict[str, Any]] = []
    seen_offer_urls: set[str] = set()
    for item in (raw_result.get("offers") or [])[: subtask.max_items]:
        if not isinstance(item, dict):
            continue
        title = re.sub(r"\[ref_\d+\]", "", str(item.get("title") or "")).strip()
        price_num, price_text, clean_unit = normalize_extracted_price_and_unit(
            item.get("price_cny"),
            str(item.get("price_text") or ""),
            str(item.get("unit") or ""),
        )
        if not title or (price_num is None and not price_text):
            continue

        resolved_url = ""
        resolved_site = ""
        if search_sources:
            resolved_url, resolved_site = _match_verified_source_url(
                item, by_index, search_sources
            )
            # Only trust model-output URL if it matches one of retrieved source URLs
            candidate_url = valid_http_url(str(item.get("url") or ""))
            if not resolved_url and candidate_url in allowed_urls:
                resolved_url = candidate_url
        else:
            resolved_url = valid_http_url(str(item.get("url") or ""))

        plat = str(item.get("platform_label") or "").strip()
        if (not plat or plat in ("联网检索", "公开搜索源")) and resolved_site:
            plat = resolved_site

        if resolved_url:
            seen_offer_urls.add(resolved_url)
        offer = RawProductOffer(
            task_id=subtask.task_id,
            product_name=subtask.product_name,
            channel=subtask.channel,
            platform_label=(plat or "联网检索")[:40],
            title=title[:200],
            price_text=price_text,
            price_cny=price_num,
            unit=clean_unit,
            spec=str(item.get("spec") or "").strip()[:120],
            moq=str(item.get("moq") or "").strip()[:60],
            shop_name=str(item.get("shop_name") or "").strip()[:80],
            url=resolved_url,
            raw_snippet=f"retrieved_at={now_iso()}",
        )
        offers.append(offer.model_dump())

    # Top up with distinct 0-token spot cards if search snippets yielded fewer than max_items
    for sup in direct_supplement_offers:
        if len(offers) >= subtask.max_items:
            break
        if sup.get("url") and sup["url"] not in seen_offer_urls:
            seen_offer_urls.add(sup["url"])
            offers.append(sup)

    return offers[: subtask.max_items], ""
