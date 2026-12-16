"""Worker A: Search & Market Grounding Agent with verified search_info URL binding."""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable
from typing import Any
from urllib.parse import quote_plus

import httpx

from llm_client import LLMClient, chat_json_compat
from schemas import RawProductOffer, SubTask, now_iso
from tools.dom_cleaner import (
    extract_price_dense_blocks,
    html_to_compact_blocks,
    valid_http_url,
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


def _fetch_bing_search_snippets(query: str, max_chars: int = 15000) -> str:
    urls = [
        f"https://www.bing.com/search?q={quote_plus(query + ' 批发 报价 价格')}&mkt=zh-CN",
        f"https://www.so.com/s?q={quote_plus(query + ' 现货 批发 价格 报价')}",
    ]
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "zh-CN,zh;q=0.9",
    }
    with httpx.Client(timeout=15.0, follow_redirects=True, headers=headers) as client:
        for u in urls:
            try:
                resp = client.get(u)
                if resp.status_code >= 400:
                    continue
                cleaned = html_to_compact_blocks(
                    resp.text, base_url=str(resp.url), max_chars=max_chars
                )
                if len(cleaned) >= 120:
                    return cleaned
            except httpx.HTTPError:
                continue
    return ""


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

    # Use DashScope native online search ONLY when provider is 'qwen' (so 'ollama' runs 100% locally with zero API fee!)
    if provider == "qwen" and qwen_key:
        if on_progress:
            on_progress(f"正在发起全网实时检索：{subtask.search_query}…")
        payload = {
            "product_name": subtask.product_name,
            "target_spec": subtask.target_spec,
            "target_unit": subtask.target_unit,
            "search_query": f"{subtask.search_query} 现货批发报价 {subtask.target_unit} 1688 百度爱采购 生意社",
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
    else:
        if on_progress:
            on_progress(f"正在抓取公开搜索引擎摘要：{subtask.search_query}…")
        snippet_cap = 8500 if provider == "ollama" else 15000
        snippets = _fetch_bing_search_snippets(subtask.search_query, max_chars=snippet_cap)
        if not snippets:
            return [], "公开搜索引擎未返回可解析内容"
        if provider == "ollama":
            snippets = extract_price_dense_blocks(snippets, max_chars=1800)
            if not snippets:
                if on_progress:
                    on_progress("公开搜索摘要中未发现明确数字报价，已秒级跳过模型推理")
                return [], ""
        if on_progress:
            on_progress(f"已筛出含价核心片段（{len(snippets)} 字），正在流式提取报价…")
        payload = {
            "product_name": subtask.product_name,
            "target_spec": subtask.target_spec,
            "target_unit": subtask.target_unit,
            "search_page_content": snippets,
        }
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
    for item in (raw_result.get("offers") or [])[: subtask.max_items]:
        if not isinstance(item, dict):
            continue
        title = re.sub(r"\[ref_\d+\]", "", str(item.get("title") or "")).strip()
        price_val = item.get("price_cny")
        price_num = (
            float(price_val)
            if isinstance(price_val, (int, float))
            and not isinstance(price_val, bool)
            and price_val > 0
            else None
        )
        price_text = re.sub(
            r"\[ref_\d+\]", "", str(item.get("price_text") or "")
        ).strip()
        if not title or (price_num is None and not price_text):
            continue

        resolved_url = ""
        resolved_site = ""
        if search_sources:
            resolved_url, resolved_site = _match_verified_source_url(
                item, by_index, search_sources
            )
            # Only trust model-output URL if it matches one of DashScope's real retrieved URLs
            candidate_url = valid_http_url(str(item.get("url") or ""))
            if not resolved_url and candidate_url in allowed_urls:
                resolved_url = candidate_url
        else:
            resolved_url = valid_http_url(str(item.get("url") or ""))

        plat = str(item.get("platform_label") or "").strip()
        if (not plat or plat == "联网检索") and resolved_site:
            plat = resolved_site

        offer = RawProductOffer(
            task_id=subtask.task_id,
            product_name=subtask.product_name,
            channel=subtask.channel,
            platform_label=(plat or "联网检索")[:40],
            title=title[:200],
            price_text=price_text[:80],
            price_cny=price_num,
            unit=str(item.get("unit") or "").strip()[:30],
            spec=str(item.get("spec") or "").strip()[:120],
            moq=str(item.get("moq") or "").strip()[:60],
            shop_name=str(item.get("shop_name") or "").strip()[:80],
            url=resolved_url,
            raw_snippet=f"retrieved_at={now_iso()}",
        )
        offers.append(offer.model_dump())
    return offers, ""
