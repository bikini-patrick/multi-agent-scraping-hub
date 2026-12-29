"""Stage-2 Detail Inspector Agent: deep-scrapes product detail pages for SKU specs, price ladders, net weight & MOQ."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

from llm_client import LLMClient, chat_json_compat
from schemas import PriceTier, RawProductOffer, SkuVariant
from tools.browser_pool import BrowserPool, HumanGateHandler
from tools.dom_cleaner import extract_price_dense_blocks, html_to_compact_blocks
from tools.hybrid_extractors import (
    SAMPLE_TRAP_KEYWORDS,
    extract_detail_signals,
    select_best_sku_variant,
)

DETAIL_INSPECT_PROMPT = """你是电商商品详情页深度核查智能体（Detail Inspector Agent）。
输入是从商品详情页提取的属性字典（native_attributes）、阶梯价与清洗后的详情页核心文本。
请结合目标商品（target_product）、目标规格（target_spec）与计划采购量（purchase_qty），核实最匹配的那款大货/标准规格（避开 10g/1kg 高价试用小样、空袋或定金项）：
严格规则：
1. 只能依据详情页提供的真实文本与属性填写，严禁猜测或编造未出现的净重或价格！
2. net_weight_kg：销售单位（如 1袋、1桶、1件）对应的单件净重（千克），若页面按 kg/千克 直接计价则填 1.0，若未标明净重则填 null。
3. price_tiers：提取页面真实的数量阶梯价数组 [{"min_qty":1,"max_qty":9,"price_cny":225.0,"unit":"袋"}]，无阶梯价返回 []。
4. sku_variants：提取主要可选规格 [{"name":"T30S 25kg/袋","price_cny":215.0,"stock_text":"现货"}]，最多 6 项。
5. selected_sku_spec 与 selected_price_cny：最匹配目标规格的大货 SKU 名称及对应单价。
6. 严格输出 JSON 对象：
{
  "selected_sku_spec": "最匹配的具体SKU规格名",
  "selected_price_cny": 215.0,
  "sales_unit": "袋",
  "net_weight_kg": 25.0,
  "moq": "2袋起批",
  "moq_num": 2.0,
  "stock_text": "库存充足",
  "shop_name": "供应商或店铺名称",
  "price_tiers": [{"min_qty": 2, "max_qty": 9, "price_cny": 215.0, "unit": "袋"}],
  "sku_variants": [{"name": "25kg/袋", "price_cny": 215.0, "stock_text": ""}]
}"""

DETAIL_URL_PATTERNS = (
    "detail.1688.com/offer/",
    "m.1688.com/offer/",
    "item.jd.com/",
    "item.taobao.com/item.htm",
    "detail.tmall.com/item.htm",
)


def is_inspectable_detail_url(url: str) -> bool:
    low = (url or "").lower()
    if not low.startswith(("http://", "https://")):
        return False
    return any(p in low for p in DETAIL_URL_PATTERNS)


def _url_required_browser_channel(url: str) -> str:
    low = (url or "").lower()
    if "1688.com/offer/" in low:
        return "browser_1688"
    if "item.jd.com/" in low:
        return "browser_jd"
    if "taobao.com/item.htm" in low or "tmall.com/item.htm" in low:
        return "browser_taobao"
    return ""


def select_detail_candidates(
    raw_offers: list[dict[str, Any]],
    *,
    already_inspected: set[str],
    max_per_product: int = 2,
    enabled_channels: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Select top candidate detail URLs per product for Stage-2 SKU/tier deep inspection."""
    by_prod: dict[str, list[dict[str, Any]]] = {}
    seen_urls = set(already_inspected)
    enabled_set = set(enabled_channels or [])
    has_explicit_browser_selection = any(c.startswith("browser_") for c in enabled_set)

    for offer in raw_offers:
        url = str(offer.get("url") or "").strip()
        if not url or url in seen_urls or offer.get("detail_enriched"):
            continue
        ch = str(offer.get("channel") or "")
        if not (ch.startswith("browser_") or is_inspectable_detail_url(url)):
            continue
        if not is_inspectable_detail_url(url) and ch != "direct_url":
            continue
        # Do not pop open an unrequested login-gated platform (e.g. 1688 when user only checked JD!)
        req_browser_ch = _url_required_browser_channel(url)
        if (
            has_explicit_browser_selection
            and ch != "direct_url"
            and req_browser_ch
            and req_browser_ch not in enabled_set
        ):
            continue
        seen_urls.add(url)
        by_prod.setdefault(str(offer.get("product_name") or ""), []).append(offer)

    selected: list[dict[str, Any]] = []
    for _, items in by_prod.items():
        # Prioritize offers from browser channels that need net weight / tier verification
        items.sort(
            key=lambda o: (
                0 if str(o.get("channel", "")).startswith("browser_") else 1,
                0 if not o.get("spec") else 1,
                float(o.get("price_cny") or 1e9),
            )
        )
        selected.extend(items[: max(1, max_per_product)])
    return selected


def inspect_offer_detail(
    offer_dict: dict[str, Any],
    *,
    target_spec: str,
    target_unit: str,
    purchase_qty: float | None,
    llm: LLMClient,
    browser_pool: BrowserPool | None,
    provider: str = "qwen",
    gate_handler: HumanGateHandler | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Open a candidate product's detail page and extract SKU matrix, price ladder, net weight & MOQ."""
    if browser_pool is None:
        return None, "未启用浏览器连接池，跳过详情深采"

    url = str(offer_dict.get("url") or "").strip()
    if not url:
        return None, "缺少商品详情链接"
    # Normalize m.1688.com mobile links to desktop detail.1688.com for richer price ladder tables
    if "m.1688.com/offer/" in url:
        url = url.replace("://m.1688.com/offer/", "://detail.1688.com/offer/")

    host = (urlsplit(url).hostname or "").lower()
    channel = str(offer_dict.get("channel") or "direct_url")
    if "1688.com" in host:
        channel = "browser_1688"
    elif "jd.com" in host:
        channel = "browser_jd"
    elif "taobao.com" in host or "tmall.com" in host:
        channel = "browser_taobao"

    rendered = browser_pool.fetch_rendered_page(
        url,
        channel=channel,
        scroll_steps=1,
        wait_sec=1.8,
        gate_handler=gate_handler,
        on_progress=on_progress,
    )
    if not rendered.get("ok"):
        return None, str(rendered.get("reason") or "详情页未就绪")

    html = rendered.get("html", "")
    signals = extract_detail_signals(html)
    attrs: dict[str, str] = signals.get("attributes") or {}
    native_tiers = [PriceTier.model_validate(t) for t in (signals.get("price_tiers") or [])]
    native_skus = [SkuVariant.model_validate(s) for s in (signals.get("sku_variants") or [])]
    if on_progress:
        on_progress(
            f"已提取详情结构信号（SKU {len(native_skus)} 项 · 阶梯 {len(native_tiers)} 档），正在核定大货规格…"
        )
    native_kg: float | None = signals.get("net_weight_kg")
    native_moq: str = signals.get("moq") or str(offer_dict.get("moq") or "")
    native_unit: str = str(signals.get("sales_unit") or "")
    native_shop: str = str(signals.get("shop_name") or "")

    best_sku, best_sku_kg = select_best_sku_variant(
        native_skus,
        target_spec=target_spec,
        target_unit=target_unit,
        purchase_qty=purchase_qty,
    )

    # If multiple DOM SKUs exist without embedded prices and best_sku looks like an unselected bulk SKU,
    # re-probe the detail tab once with a read-only click on that SKU option to render its exact price.
    if (
        len(native_skus) > 1
        and best_sku is not None
        and best_sku.price_cny is None
        and not native_tiers
    ):
        re_rendered = browser_pool.fetch_rendered_page(
            url,
            channel=channel,
            scroll_steps=1,
            wait_sec=1.4,
            click_sku_label=best_sku.name[:24],
            gate_handler=gate_handler,
            on_progress=on_progress,
        )
        if re_rendered.get("ok") and re_rendered.get("html"):
            html = re_rendered["html"]
            signals = extract_detail_signals(html)
            attrs = signals.get("attributes") or attrs
            native_tiers = [PriceTier.model_validate(t) for t in (signals.get("price_tiers") or [])] or native_tiers
            native_skus = [SkuVariant.model_validate(s) for s in (signals.get("sku_variants") or [])] or native_skus
            native_kg = signals.get("net_weight_kg") or native_kg
            best_sku, best_sku_kg = select_best_sku_variant(
                native_skus,
                target_spec=target_spec,
                target_unit=target_unit,
                purchase_qty=purchase_qty,
            )

    effective_kg = best_sku_kg if best_sku_kg is not None else native_kg
    need_mass = any(u in target_unit.lower() for u in ("kg", "千克", "公斤", "吨"))

    # Zero-token fast path 1: Embedded SSR JSON / DOM yielded multi-SKU matrix with exact bulk SKU price!
    if (
        best_sku is not None
        and best_sku.price_cny is not None
        and best_sku.price_cny > 0
        and (not need_mass or effective_kg is not None)
    ):
        unit_s = native_unit or (native_tiers[0].unit if native_tiers else "") or str(offer_dict.get("unit") or "件")
        # If SKU itself specifies a pack like "25kg/袋", ensure unit isn't mistakenly "kg" when price is per bag
        if best_sku_kg and best_sku_kg > 1.0 and unit_s.lower() in ("kg", "千克", "公斤"):
            if any(p in best_sku.name for p in ("袋", "包", "桶", "箱")):
                unit_s = next(p for p in ("袋", "包", "桶", "箱") if p in best_sku.name)
        enriched = RawProductOffer.model_validate(offer_dict)
        enriched.url = url
        enriched.price_cny = best_sku.price_cny
        enriched.unit = unit_s
        enriched.net_weight_kg = effective_kg
        enriched.moq = native_moq
        enriched.sku_variants = native_skus
        # Only attach global price_tiers if they belong to the same price regime (not a sample vs bulk mismatch)
        if native_tiers and abs(native_tiers[0].price_cny - best_sku.price_cny) / max(best_sku.price_cny, 1.0) < 0.35:
            enriched.price_tiers = native_tiers
        else:
            enriched.price_tiers = []
        enriched.attributes = attrs
        if native_shop:
            enriched.shop_name = native_shop[:80]
        enriched.detail_enriched = True
        enriched.extraction_method = "detail_enriched"
        wt_hint = f"（净重{effective_kg:g}kg）" if effective_kg else ""
        enriched.price_text = f"¥{best_sku.price_cny:g}/{unit_s}{wt_hint}"
        attr_brief = " | ".join(f"{k}:{v}" for k, v in list(attrs.items())[:3])
        enriched.spec = " · ".join(filter(None, [best_sku.name, attr_brief]))[:140]
        return enriched.model_dump(), ""

    # Zero-token fast path 2: Single-spec / unified step-price ladder with verified net weight
    has_trap_sku = any(any(kw in s.name for kw in SAMPLE_TRAP_KEYWORDS) for s in native_skus)
    if (not has_trap_sku and len(native_skus) <= 1) and native_tiers and (not need_mass or effective_kg is not None):
        best_price = native_tiers[0].price_cny
        unit_s = native_tiers[0].unit or native_unit or str(offer_dict.get("unit") or "件")
        enriched = RawProductOffer.model_validate(offer_dict)
        enriched.url = url
        enriched.price_cny = best_price
        enriched.unit = unit_s
        enriched.price_text = f"¥{best_price:g}/{unit_s}（阶梯 {len(native_tiers)} 档）"
        enriched.net_weight_kg = effective_kg
        enriched.moq = native_moq
        enriched.price_tiers = native_tiers
        enriched.sku_variants = native_skus
        enriched.attributes = attrs
        if native_shop:
            enriched.shop_name = native_shop[:80]
        enriched.detail_enriched = True
        enriched.extraction_method = "detail_enriched"
        if attrs:
            enriched.spec = " | ".join(f"{k}:{v}" for k, v in list(attrs.items())[:4])[:120]
        return enriched.model_dump(), ""

    # Semantic SKU & Price Ladder Disambiguation via compact detail digest
    digest_cap = 2600 if provider == "ollama" else 6500
    digest = html_to_compact_blocks(html, base_url=url, max_chars=digest_cap)
    if provider == "ollama":
        dense = extract_price_dense_blocks(digest, max_chars=1600)
        digest = dense if len(dense) >= 60 else digest[:1600]
    if len(digest) < 50:
        return None, "详情页正文为空"

    if on_progress:
        on_progress("正在调用大模型流式消歧多规格 SKU 与净重…")
    parsed = chat_json_compat(
        llm,
        DETAIL_INSPECT_PROMPT,
        {
            "detail_url": url,
            "listing_title": offer_dict.get("title"),
            "target_product": offer_dict.get("product_name"),
            "target_spec": target_spec,
            "target_unit": target_unit,
            "purchase_qty": purchase_qty,
            "native_attributes": attrs,
            "native_price_tiers": [t.model_dump() for t in native_tiers],
            "native_sku_candidates": [s.model_dump() for s in native_skus],
            "recommended_bulk_sku": best_sku.model_dump() if best_sku else None,
            "detail_page_digest": digest,
        },
        provider=provider,
        on_chunk=(lambda _r, p: on_progress(p)) if on_progress else None,
    )

    enriched = RawProductOffer.model_validate(offer_dict)
    enriched.url = url
    enriched.detail_enriched = True
    enriched.extraction_method = "detail_enriched"
    enriched.attributes = attrs

    sel_price = parsed.get("selected_price_cny")
    if isinstance(sel_price, (int, float)) and not isinstance(sel_price, bool) and sel_price > 0:
        enriched.price_cny = float(sel_price)

    raw_sel_unit = str(parsed.get("sales_unit") or "").strip()
    # Strip accidental "元/" or "¥/" prefix when small local LLMs echo target_unit ("元/kg") into sales_unit!
    for pfx in ("人民币/", "RMB/", "CNY/", "元/", "¥/", "￥/"):
        if raw_sel_unit.upper().startswith(pfx.upper()):
            raw_sel_unit = raw_sel_unit[len(pfx) :].strip()
    fallback_unit = native_unit or enriched.unit or "件"
    for pfx in ("元/", "¥/", "￥/"):
        if fallback_unit.startswith(pfx):
            fallback_unit = fallback_unit[len(pfx) :].strip()

    nw = parsed.get("net_weight_kg")
    if isinstance(nw, (int, float)) and not isinstance(nw, bool) and 0 < nw <= 5000:
        enriched.net_weight_kg = float(nw)
    elif native_kg is not None:
        enriched.net_weight_kg = native_kg

    # Guard against local LLM echoing "kg" as sales_unit on piece-sold items ("1件起批" / "个") without mass basis
    moq_hint = str(parsed.get("moq") or native_moq or enriched.moq)
    if (
        raw_sel_unit.lower() in ("kg", "千克", "公斤")
        and enriched.net_weight_kg is None
        and any(pu in (fallback_unit + moq_hint) for pu in ("件", "个", "台", "把", "只", "套", "支"))
        and not any(mu in html[:8000].lower() for mu in ("/kg", "/千克", "元/千克", "元/公斤", "计价单位：千克"))
    ):
        sel_unit = fallback_unit if fallback_unit not in ("", "kg") else "件"
    else:
        sel_unit = (raw_sel_unit or fallback_unit or "件")[:20]
    enriched.unit = sel_unit

    sel_spec = str(parsed.get("selected_sku_spec") or "").strip()
    attr_summary = " ".join(f"{k}:{v}" for k, v in list(attrs.items())[:3])
    combined_spec = " · ".join(filter(None, [sel_spec, attr_summary]))
    if combined_spec:
        enriched.spec = combined_spec[:140]

    moq_txt = str(parsed.get("moq") or native_moq or enriched.moq).strip()
    enriched.moq = moq_txt[:60]
    moq_n = parsed.get("moq_num")
    if isinstance(moq_n, (int, float)) and not isinstance(moq_n, bool) and moq_n > 0:
        enriched.moq_num = float(moq_n)

    enriched.stock_text = str(parsed.get("stock_text") or "").strip()[:50]
    shop_txt = str(parsed.get("shop_name") or enriched.shop_name).strip()
    if shop_txt:
        enriched.shop_name = shop_txt[:80]

    llm_tiers: list[PriceTier] = []
    for t in (parsed.get("price_tiers") or [])[:6]:
        if not isinstance(t, dict):
            continue
        mq = t.get("min_qty")
        pc = t.get("price_cny")
        if isinstance(mq, (int, float)) and isinstance(pc, (int, float)) and mq > 0 and pc > 0:
            mx = t.get("max_qty")
            llm_tiers.append(
                PriceTier(
                    min_qty=float(mq),
                    max_qty=float(mx) if isinstance(mx, (int, float)) and mx >= mq else None,
                    price_cny=float(pc),
                    unit=str(t.get("unit") or sel_unit)[:15],
                )
            )
    enriched.price_tiers = llm_tiers or native_tiers

    llm_skus: list[SkuVariant] = []
    for sv in (parsed.get("sku_variants") or [])[:8]:
        if isinstance(sv, dict) and str(sv.get("name") or "").strip():
            sp = sv.get("price_cny")
            llm_skus.append(
                SkuVariant(
                    name=str(sv["name"]).strip()[:70],
                    price_cny=float(sp) if isinstance(sp, (int, float)) and sp > 0 else None,
                    stock_text=str(sv.get("stock_text") or "")[:30],
                )
            )
    enriched.sku_variants = llm_skus or native_skus

    if enriched.price_cny:
        tier_hint = f"（含{len(enriched.price_tiers)}档阶梯价）" if enriched.price_tiers else ""
        wt_hint = f"（净重{enriched.net_weight_kg:g}kg）" if enriched.net_weight_kg else ""
        enriched.price_text = f"¥{enriched.price_cny:g}/{enriched.unit}{wt_hint}{tier_hint}"

    return enriched.model_dump(), ""
