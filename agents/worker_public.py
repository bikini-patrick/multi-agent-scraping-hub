"""Worker B: Public B2B & Direct Static Page Agent with verified page URLs."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any
from urllib.parse import quote, urljoin

from bs4 import BeautifulSoup
import httpx

from agents.supervisor import RAW_MATERIAL_KEYWORDS, RAW_POLYMER_RE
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
    PLAIN_PRICE_RE,
    PRICE_RE,
    extract_100ppi_table_offers,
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


def normalize_extracted_price_and_unit(
    raw_price_cny: Any,
    raw_price_text: str,
    raw_unit: str,
) -> tuple[float | None, str, str]:
    """Normalize LLM-extracted `(price_cny, price_text, unit)` to prevent prefix & long-snippet bugs."""
    unit = re.sub(r"\[ref_\d+\]", "", str(raw_unit or "")).strip()
    for pfx in ("人民币/", "RMB/", "CNY/", "元/", "¥/", "￥/", "每"):
        if unit.upper().startswith(pfx.upper()):
            unit = unit[len(pfx) :].strip()
    unit = unit[:20]

    ptext = re.sub(r"\[ref_\d+\]", "", str(raw_price_text or "")).strip()

    price_num: float | None = None
    if (
        isinstance(raw_price_cny, (int, float))
        and not isinstance(raw_price_cny, bool)
        and raw_price_cny > 0
    ):
        price_num = float(raw_price_cny)
    elif isinstance(raw_price_cny, str):
        m_num = re.search(r"\d+(?:,\d{3})*(?:\.\d+)?", raw_price_cny)
        if m_num:
            val = float(m_num.group(0).replace(",", ""))
            if val > 0:
                price_num = val

    if price_num is None and ptext:
        pm = PRICE_RE.search(ptext) or PLAIN_PRICE_RE.search(ptext)
        if pm:
            val = float(pm.group(1).replace(",", ""))
            if val > 0:
                price_num = val
            if not unit and pm.lastindex and pm.lastindex >= 2 and pm.group(2):
                unit = pm.group(2).strip()[:20]

    # Guard against 7B models stuffing product descriptions into `price_text`
    has_price_char = bool(re.search(r"(?:[¥￥]\s*\d|\d+(?:\.\d+)?\s*元|\d+\s*/)", ptext))
    if price_num is not None and (not ptext or not has_price_char or len(ptext) > 36):
        ptext = f"¥{price_num:g}" + (f"/{unit}" if unit else "")

    return price_num, ptext[:80], unit


def _clean_b2b_keyword(raw_query: str, fallback_name: str) -> str:
    kw = re.sub(
        r"(?:生意社|爱采购|供应商网|现货|批发价格|批发价|批发|市场行情|行情|报价|价格)",
        " ",
        raw_query or "",
    ).strip()
    kw = re.sub(r"\s+", " ", kw)
    return kw or fallback_name.strip()


def _extract_100ppi_commodity_terms(product_name: str, search_query: str) -> list[str]:
    """Derive clean base commodity names (e.g. 'PP', '滑石粉', '轻质碳酸钙') for 生意社 `/mprice/` lookup."""
    combined = f"{product_name} {search_query}".strip()
    terms: list[str] = []
    m_poly = re.search(
        r"\b(PP|PE|HDPE|LDPE|LLDPE|PVC|ABS|PC|PA66|PA6|PET|PBT|POM|EVA|TPE|TPU|PMMA|PS|HIPS|EPS|EPDM)\b",
        combined,
        re.IGNORECASE,
    )
    if m_poly:
        terms.append(m_poly.group(1).upper())

    base_cjk = re.sub(r"\d+\s*(?:目|kg|千克|公斤|吨|g|克|ml|升|%|袋|包)", " ", product_name, flags=re.IGNORECASE)
    base_cjk = re.sub(r"(?:注塑级|拉丝级|工业级|食品级|国标|优等品|颗粒|切片|树脂)", " ", base_cjk)
    for part in base_cjk.split():
        clean_p = part.strip()
        if 2 <= len(clean_p) <= 10 and clean_p not in terms:
            terms.append(clean_p)
    return terms[:2]


def _fetch_100ppi_spot_offers(
    client: httpx.Client,
    subtask: SubTask,
    *,
    max_items: int = 3,
) -> list[dict[str, Any]]:
    """Query 生意社 (`www.100ppi.com/mprice/`) live spot price directory with zero LLM tokens."""
    # Skip if unit tests mocked `httpx.Client.get` (keep offline unit tests hermetic)
    if hasattr(httpx.Client.get, "_mock_name") or hasattr(client.get, "_mock_name"):
        return []
    combined_txt = f"{subtask.product_name} {subtask.target_spec} {subtask.search_query}"
    is_raw_material = (
        any(k in subtask.target_unit.lower() for k in ("kg", "千克", "公斤", "吨"))
        or any(kw in combined_txt for kw in RAW_MATERIAL_KEYWORDS)
        or bool(RAW_POLYMER_RE.search(combined_txt))
    )
    if not is_raw_material:
        return []

    terms = _extract_100ppi_commodity_terms(subtask.product_name, subtask.search_query)
    if not terms:
        return []

    # Extract specific grade tokens (e.g. 'T30S') from product_name + target_spec + search_query
    grade_hint = subtask.target_spec
    for tok in re.findall(r"\b[A-Za-z]{1,4}\d{2,4}[A-Za-z0-9\-]*\b", combined_txt):
        if tok.upper() not in ("1250", "800", "304") and tok not in grade_hint:
            grade_hint = f"{grade_hint} {tok}".strip()

    search_url = "https://www.100ppi.com/mprice/?f=search"
    for term in terms:
        try:
            r_idx = client.post(
                search_url,
                data={"f": "search", "terms": term},
                headers={"Referer": "https://www.100ppi.com/mprice/"},
            )
            if r_idx.status_code >= 400:
                continue
            idx_html = decode_html_bytes(r_idx.content, getattr(r_idx, "encoding", None))
            soup = BeautifulSoup(idx_html, "html.parser")
            plist_links: list[tuple[str, str]] = []
            for a in soup.find_all("a", href=re.compile(r"plist-\d+-\d+-1\.html")):
                nm = a.get_text(" ", strip=True)
                href = str(a.get("href") or "").strip()
                if nm and href:
                    plist_links.append((nm, urljoin(search_url, href)))
            if not plist_links:
                continue

            # Prefer exact case-insensitive commodity match, then shortest canonical commodity name
            picked = next(
                (pair for pair in plist_links if pair[0].strip().lower() == term.lower()),
                None,
            ) or min(plist_links, key=lambda pair: len(pair[0]))

            r_tbl = client.get(picked[1], headers={"Referer": search_url})
            if r_tbl.status_code >= 400:
                continue
            tbl_html = decode_html_bytes(r_tbl.content, getattr(r_tbl, "encoding", None))
            rows = extract_100ppi_table_offers(
                tbl_html,
                base_url=str(r_tbl.url),
                target_spec=grade_hint,
                max_items=max_items,
            )
            if rows:
                return [
                    RawProductOffer(
                        task_id=subtask.task_id,
                        product_name=subtask.product_name,
                        channel=subtask.channel,
                        platform_label=r["platform_label"],
                        title=r["title"],
                        price_text=r["price_text"],
                        price_cny=r["price_cny"],
                        unit=r["unit"],
                        spec=r["spec"],
                        moq="",
                        shop_name=r["shop_name"],
                        url=r["url"],
                        extraction_method="hybrid_dom",
                    ).model_dump()
                    for r in rows
                ]
        except httpx.HTTPError:
            continue
    return []


def _candidate_public_urls(subtask: SubTask) -> list[tuple[str, str]]:
    if subtask.target_url:
        return [("指定公开页", subtask.target_url)]
    kw = _clean_b2b_keyword(subtask.search_query, subtask.product_name)
    core_name = _clean_b2b_keyword(subtask.product_name, kw)
    gbk_hex = kw.encode("gb18030", errors="ignore").hex().upper()
    candidates: list[tuple[str, str]] = []
    if gbk_hex:
        candidates.append(
            ("1688公开行情目录", f"https://www.1688.com/jiage/-{gbk_hex}.html")
        )
    if core_name and core_name.lower() != kw.lower():
        core_hex = core_name.encode("gb18030", errors="ignore").hex().upper()
        if core_hex and core_hex != gbk_hex:
            candidates.append(
                ("1688核心品名目录", f"https://www.1688.com/jiage/-{core_hex}.html")
            )
    candidates.append(
        (
            "公开B2B现货行情索引",
            f"https://www.so.com/s?q={quote(kw + ' 报价 价格 site:gys.cn')}",
        )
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
        # Step 0: Direct 生意社 (`100ppi.com/mprice/`) live spot table for raw materials (0 tokens, 0 CAPTCHA)
        if not subtask.target_url:
            if on_progress:
                on_progress("正在直连生意社现货报价中心检索基准行情…")
            ppi_offers = _fetch_100ppi_spot_offers(
                client,
                subtask,
                max_items=min(2, max(1, subtask.max_items // 2)),
            )
            if ppi_offers:
                direct_native_offers.extend(ppi_offers)
                if on_progress:
                    on_progress(f"生意社现货报价中心原生提取到 {len(ppi_offers)} 条实时挂牌价")

        seen_native_urls: set[str] = {str(o.get("url") or "") for o in direct_native_offers}

        for idx_t, (label, url) in enumerate(targets, 1):
            # Avoid unnecessary search-engine queries (preventing qcaptcha rate-limits) once first-party B2B portals succeeded
            if "so.com/" in url and len(direct_native_offers) >= min(3, subtask.max_items):
                break
            if label == "1688核心品名目录" and any(
                o.get("platform_label") == "1688公开行情" for o in direct_native_offers
            ):
                continue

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
                if any(g in low_final for g in ("captcha", "qcaptcha", "antip", "punish", "verify")):
                    continue

                html_text = (
                    decode_html_bytes(resp.content, getattr(resp, "encoding", None))
                    if hasattr(resp, "content") and isinstance(resp.content, bytes)
                    else resp.text
                )
                if "访问异常页面" in html_text[:600]:
                    continue

                # Fast Path A: 1688 static public `/jiage/` directory -> 0-token native DOM card extraction
                if "1688.com/jiage/" in low_final or "1688.com/chanpin/" in low_final:
                    cards_1688 = extract_1688_search_cards(
                        html_text, max_items=subtask.max_items + 3
                    )
                    matched_1688 = [
                        c
                        for c in cards_1688
                        if c["url"] not in seen_native_urls
                        and _matches_product_tokens(
                            c.get("title", ""), subtask.product_name, subtask.search_query
                        )
                    ]
                    if matched_1688:
                        if on_progress:
                            on_progress(
                                f"[{idx_t}/{len(targets)}] {label} 原生提取到 {len(matched_1688)} 条公开批发报价"
                            )
                        slots_left = max(2, subtask.max_items - len(direct_native_offers))
                        for c in matched_1688[:slots_left]:
                            seen_native_urls.add(c["url"])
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
        price_num, price_text, clean_unit = normalize_extracted_price_and_unit(
            item.get("price_cny"),
            str(item.get("price_text") or ""),
            str(item.get("unit") or ""),
        )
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
                price_text=price_text,
                price_cny=price_num,
                unit=clean_unit,
                spec=str(item.get("spec") or "").strip()[:120],
                moq=str(item.get("moq") or "").strip()[:60],
                shop_name=str(item.get("shop_name") or "").strip()[:80],
                url=final_offer_url,
            ).model_dump()
        )
    return offers[: subtask.max_items], ""
