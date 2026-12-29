"""Verifier & Aggregator Agent: SKU/tier volume matching, MOQ checks, outlier removal, and SQLite trend tracking."""

from __future__ import annotations

import math
import re
from statistics import fmean, median
from typing import Any

from agents.worker_browser import _matches_product_tokens
from llm_client import LLMClient, chat_json_compat
from schemas import HubState, ProductSummary, VerifiedOffer, now_iso
from storage_hub import QuoteHistoryStore
from tools.hybrid_extractors import SAMPLE_TRAP_KEYWORDS, parse_weight_kg_from_text

VERIFIER_PROMPT = """你是多智能体商品采集中枢的审核与标准化智能体（Verifier Agent）。
输入是针对同一目标商品，由列表采集与详情深采智能体抓取回来的候选商品列表（candidates，部分已附带详情页核实的 net_weight_kg 与阶梯价）。
请逐条审核并执行单位换算：
1. 排除与目标商品明显不符的条目（如配件、样品定金、无关仪器设备、规格严重冲突的商品）。
2. 将合格商品的价格统一折算为目标单位（target_unit）：
   - 若候选已提供明确的 net_weight_kg（例如 25.0）且销售单位是 袋/桶/包/箱，则 元/kg = 该档销售单价 ÷ net_weight_kg。
   - 若原报价为 "7800元/吨"，折算 元/kg = 7.8；若原报价为 "¥250 / 25kg袋"，折算 元/kg = 10.0；若原报价为 "¥6/斤"，折算 元/kg = 12.0。
   - 若无法从标题、规格、单位或 net_weight_kg 确认换算关系（例如目标是 元/kg，但商品只写了 "¥55/袋" 且无净重依据），请将该条排除，严禁瞎猜重量！
   - 若 target_unit 为 "元/件"，折算为单件人民币价格。
3. 严禁篡改原始 URL 或捏造未提供的商品！每条通过审核的记录必须引用输入 candidates 中的 id。
4. 严格输出 JSON 对象：
{
  "verified": [
    {
      "id": 0,
      "unit_price": 10.0,
      "unit": "元/kg",
      "spec": "提炼后的清晰规格",
      "confidence": "high",
      "reason": "换算与核验依据（如：详情核实25kg/袋，按≥10袋阶梯价210元÷25kg=8.40元/kg）"
    }
  ],
  "notes": "对当前商品跨渠道行情与采购建议的一句话总结"
}"""

MOQ_PARSE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(吨|t|千克|公斤|kg|斤|袋|包|桶|件|个|支|箱)?", re.IGNORECASE)


def try_deterministic_unit_conversion(
    cand: dict[str, Any],
    *,
    product_name: str,
    target_unit: str,
) -> tuple[float | None, str]:
    """Deterministically normalize unambiguous unit prices in 0ms (avoids slow local GPU calls when math is exact)."""
    title = str(cand.get("title") or "")
    spec = str(cand.get("spec") or "")
    combined = f"{title} {spec}"
    if any(kw in combined for kw in SAMPLE_TRAP_KEYWORDS):
        return None, ""
    if not _matches_product_tokens(combined, product_name, product_name):
        return None, ""

    eff = cand.get("effective_price_cny")
    if not isinstance(eff, (int, float)) or eff <= 0:
        return None, ""
    u = str(cand.get("unit") or "").strip().lower()
    for pfx in ("人民币/", "rmb/", "cny/", "元/", "¥/", "￥/", "每"):
        if u.startswith(pfx):
            u = u[len(pfx) :].strip()
    ptext = str(cand.get("price_text") or "").lower()
    net_kg = cand.get("net_weight_kg")
    if not isinstance(net_kg, (int, float)) or net_kg <= 0:
        net_kg = parse_weight_kg_from_text(combined)

    t_low = target_unit.lower()
    if "kg" in t_low or "千克" in t_low or "公斤" in t_low:
        if u in ("kg", "千克", "公斤") or "/kg" in ptext or "元/千克" in ptext or "元/公斤" in ptext:
            return round(float(eff), 4), f"原价 ¥{eff:g}/kg 直接核定"
        if u in ("吨", "t") or "/吨" in ptext or "元/吨" in ptext:
            val = round(float(eff) / 1000.0, 4)
            return val, f"{eff:g}元/吨 ÷ 1000 = ¥{val:g}/kg"
        if u == "斤" or "/斤" in ptext:
            val = round(float(eff) * 2.0, 4)
            return val, f"¥{eff:g}/斤 × 2 = ¥{val:g}/kg"
        if u in ("克", "g") or "/g" in ptext or "/克" in ptext:
            val = round(float(eff) * 1000.0, 4)
            return val, f"¥{eff:g}/g × 1000 = ¥{val:g}/kg"
        if isinstance(net_kg, (int, float)) and net_kg >= 1.0 and u in ("袋", "包", "桶", "箱", "件", ""):
            val = round(float(eff) / float(net_kg), 4)
            return val, f"按单件净重 {net_kg:g}kg 折算：¥{eff:g} ÷ {net_kg:g}kg = ¥{val:g}/kg"
        return None, ""

    if "件" in t_low or "个" in t_low:
        if u in ("件", "个", "支", "台", "只", "套", "把", "双", "瓶", "盒", ""):
            return round(float(eff), 4), f"按单价 ¥{eff:g}/{u or '件'} 直接核定"
    return None, ""


def _should_auto_switch_to_piece_unit(
    user_request: str,
    explicit_items: list[dict[str, Any]],
    product_name: str,
    target_unit: str,
    candidates: list[dict[str, Any]],
) -> bool:
    """Self-correct target_unit from '元/kg' to '元/件' if user didn't request mass units and market sells by piece."""
    if not candidates or not any(k in target_unit.lower() for k in ("kg", "千克", "公斤")):
        return False
    # Never override if user explicitly requested mass units in prompt or BOM table
    if explicit_items:
        return False
    if re.search(r"(?:kg|千克|公斤|吨|克|斤)", user_request or "", re.IGNORECASE):
        return False

    mass_capable = 0
    piece_only = 0
    for c in candidates:
        u = str(c.get("unit") or "").strip().lower().replace("元/", "")
        pt = str(c.get("price_text") or "").lower().replace("元/kg", "")
        comb = f"{c.get('title', '')} {c.get('spec', '')}"
        nw = c.get("net_weight_kg") or parse_weight_kg_from_text(comb)
        if u in ("kg", "千克", "公斤", "吨", "t", "斤", "克", "g") or (isinstance(nw, (int, float)) and nw > 0) or "/吨" in pt:
            mass_capable += 1
        elif u in ("件", "个", "台", "把", "只", "套", "支", "双", ""):
            piece_only += 1

    return mass_capable == 0 and piece_only >= max(2, int(len(candidates) * 0.7))


def apply_quantity_tier(
    offer: dict[str, Any],
    purchase_qty: float | None,
    target_unit: str,
) -> tuple[float | None, str]:
    """Select the applicable quantity-break tier price based on user's target purchase_qty."""
    tiers = offer.get("price_tiers") or []
    base_price = offer.get("price_cny")
    if not tiers:
        return base_price, ""

    # Determine required sales units
    net_kg = offer.get("net_weight_kg")
    need_kg = "kg" in target_unit.lower() or "千克" in target_unit or "公斤" in target_unit
    sales_units: float | None = None
    if purchase_qty and purchase_qty > 0:
        if need_kg and isinstance(net_kg, (int, float)) and net_kg > 0:
            sales_units = max(1.0, float(math.ceil(purchase_qty / net_kg)))
        elif not need_kg:
            sales_units = purchase_qty

    valid_tiers = [
        t
        for t in tiers
        if isinstance(t, dict)
        and isinstance(t.get("min_qty"), (int, float))
        and isinstance(t.get("price_cny"), (int, float))
    ]
    if not valid_tiers:
        return base_price, ""
    valid_tiers.sort(key=lambda x: float(x["min_qty"]))

    if sales_units is None:
        # Without explicit purchase quantity, report the entry tier
        t0 = valid_tiers[0]
        return float(t0["price_cny"]), f"首档 ≥{t0['min_qty']:g}{t0.get('unit', '')}"

    eligible = [t for t in valid_tiers if float(t["min_qty"]) <= sales_units]
    picked = eligible[-1] if eligible else valid_tiers[0]
    u_lbl = picked.get("unit") or offer.get("unit") or ""
    if eligible:
        return (
            float(picked["price_cny"]),
            f"按采购量折合 {sales_units:g}{u_lbl} 命中 ≥{picked['min_qty']:g}{u_lbl} 阶梯价",
        )
    return (
        float(picked["price_cny"]),
        f"未达首档起批 {picked['min_qty']:g}{u_lbl}（需 {sales_units:g}{u_lbl}），按首档参考",
    )


def check_moq_compatibility(
    offer: dict[str, Any],
    purchase_qty: float | None,
    target_unit: str,
) -> bool:
    """Check whether offer's MOQ is reasonably compatible with user's target purchase quantity."""
    if not purchase_qty or purchase_qty <= 0:
        return True
    moq_str = str(offer.get("moq") or "").strip()
    if not moq_str:
        return True
    m = MOQ_PARSE_RE.search(moq_str)
    if not m:
        return True
    val = float(m.group(1))
    u = (m.group(2) or "").lower()
    need_kg = "kg" in target_unit.lower() or "千克" in target_unit or "公斤" in target_unit
    net_kg = offer.get("net_weight_kg")

    moq_in_target: float | None = None
    if need_kg:
        if u in ("吨", "t"):
            moq_in_target = val * 1000.0
        elif u in ("千克", "公斤", "kg"):
            moq_in_target = val
        elif u == "斤":
            moq_in_target = val * 0.5
        elif isinstance(net_kg, (int, float)) and net_kg > 0:
            moq_in_target = val * net_kg
    else:
        if u in ("件", "个", "支", ""):
            moq_in_target = val

    if moq_in_target is not None and moq_in_target > purchase_qty * 3.0:
        return False
    return True


def filter_price_outliers(
    offers: list[VerifiedOffer],
    *,
    factor: float = 3.0,
) -> tuple[list[VerifiedOffer], int]:
    """Deterministically remove extreme price outliers (> 3x or < 1/3x median) when >= 3 offers exist."""
    if len(offers) < 3:
        return offers, 0
    med = median(o.unit_price for o in offers)
    if med <= 0:
        return offers, 0
    low, high = med / factor, med * factor
    kept = [o for o in offers if low <= o.unit_price <= high]
    if not kept:
        return offers, 0
    return kept, len(offers) - len(kept)


def _render_markdown_report(
    summaries: list[ProductSummary],
    errors: list[dict[str, Any]],
    rounds: int,
) -> str:
    lines = [f"## 多智能体协同采集与核价报告（共执行 {rounds} 轮）", ""]
    for s in summaries:
        cache_tag = " ⚡`缓存命中`" if s.from_cache else ""
        qty_tag = f" · 计划采购 `{s.purchase_qty:g}`" if s.purchase_qty else ""
        lines.append(
            f"### 📦 {s.product_name}（目标单位：`{s.target_unit}`{qty_tag}）{cache_tag}"
        )
        if s.offer_count == 0:
            lines.append(f"- **状态**：未采集到可核验的合格报价。{s.notes}")
            lines.append("")
            continue
        outlier_txt = (
            f"（已自动剔除 {s.outliers_removed} 条异常离群价）" if s.outliers_removed else ""
        )
        detail_txt = (
            f"（含 {s.detail_inspected_count} 条详情页 SKU 深采）"
            if s.detail_inspected_count
            else ""
        )
        trend_txt = ""
        if s.trend and s.trend.delta_pct is not None and s.trend.previous_mean:
            arrow = "📈" if s.trend.delta_pct > 0 else ("📉" if s.trend.delta_pct < 0 else "➖")
            trend_txt = f" | **较上次波动**：{arrow} {s.trend.delta_pct:+.1f}%（上次均价 ¥{s.trend.previous_mean:.2f}）"

        lines.append(
            f"- **合格样本**：{s.offer_count} 条 {detail_txt}{outlier_txt} | "
            f"**最低**：¥{s.min_price:.2f} | **中位数**：¥{s.median_price:.2f} | "
            f"**均价**：¥{s.mean_price:.2f} | **最高**：¥{s.max_price:.2f}（{s.target_unit}）{trend_txt}"
        )
        if s.notes:
            lines.append(f"- **行情摘要**：{s.notes}")
        lines.append("")
        lines.append(
            "| 渠道 | 商品标题 | 规格/深采 | 原始/阶梯报价 | 折合单价 | 起订量/匹配 | 核验依据 | 链接 |"
        )
        lines.append("|---|---|---|---|---:|---|---|---|")
        for o in s.offers:
            link_md = f"[查看来源]({o.url})" if o.url else "—"
            moq_badge = (o.moq or "—") + ("" if o.moq_compatible else " ⚠️超采购量")
            shop_moq = " / ".join(filter(None, [moq_badge, o.shop_name]))
            deep_badge = "🔍 " if o.detail_enriched else ""
            title_clean = (deep_badge + o.title).replace("|", " ").strip()[:48]
            spec_clean = (o.spec or "—").replace("|", " ").strip()[:30]
            raw_clean = (
                " · ".join(filter(None, [o.raw_price, o.tier_applied])) or "—"
            ).replace("|", " ")[:32]
            reason_clean = (o.reason or "—").replace("|", " ").strip()[:44]
            lines.append(
                f"| {o.platform_label} | {title_clean} | {spec_clean} | {raw_clean} | "
                f"**¥{o.unit_price:.2f}**/{o.unit.replace('元/', '')} | {shop_moq} | {reason_clean} | {link_md} |"
            )
        lines.append("")

    if errors:
        lines.append("### ⚠️ 渠道异常与人机协同记录")
        for err in errors:
            lines.append(
                f"- **[{err.get('channel_name', err.get('channel'))}] {err.get('product_name')}**：{err.get('error')}"
            )
        lines.append("")
    return "\n".join(lines)


def run_verifier(
    state: HubState,
    llm: LLMClient,
    history_store: QuoteHistoryStore | None = None,
    emit: Any = None,
) -> dict[str, Any]:
    provider = state.get("provider", "qwen")
    round_num = int(state.get("round_num", 1))
    max_rounds = int(state.get("max_rounds", 2))
    target_products = list(state.get("target_products") or [])
    cached_summaries = dict(state.get("cached_summaries") or {})
    raw_offers = list(state.get("raw_offers") or [])
    detail_offers = list(state.get("detail_offers") or [])
    worker_errors = list(state.get("worker_errors") or [])

    # Merge detail_offers over raw_offers (detail-inspected URL overrides list-level card!)
    detail_by_url = {
        str(d.get("url") or ""): d for d in detail_offers if d.get("url")
    }
    merged_raw: list[dict[str, Any]] = []
    replaced_urls: set[str] = set()
    for r in raw_offers:
        u = str(r.get("url") or "")
        normalized_u = u.replace("://m.1688.com/offer/", "://detail.1688.com/offer/")
        if normalized_u in detail_by_url and normalized_u not in replaced_urls:
            merged_raw.append(detail_by_url[normalized_u])
            replaced_urls.add(normalized_u)
        elif u in detail_by_url and u not in replaced_urls:
            merged_raw.append(detail_by_url[u])
            replaced_urls.add(u)
        else:
            merged_raw.append(r)
    for u, d in detail_by_url.items():
        if u not in replaced_urls:
            merged_raw.append(d)

    ver_stream_id = f"ver_r{round_num}"
    if emit:
        emit(
            {
                "agent": "Verifier 审核智能体",
                "event": "verifying",
                "stream_id": ver_stream_id,
                "detail": f"开始交叉核验 {len(merged_raw)} 条候选报价（其中 {len(detail_offers)} 条已完成详情页 SKU/阶梯深采）…",
                "timestamp": now_iso(),
            }
        )

    grouped: dict[str, list[dict[str, Any]]] = {}
    seen_raw: set[tuple[str, ...]] = set()
    for offer in merged_raw:
        pname = str(offer.get("product_name") or "")
        sig = (
            pname,
            str(offer.get("platform_label") or ""),
            str(offer.get("title") or "").strip().lower(),
            str(offer.get("url") or ""),
            str(offer.get("detail_enriched") or False),
        )
        if sig in seen_raw:
            continue
        seen_raw.add(sig)
        grouped.setdefault(pname, []).append(offer)

    if not target_products and (grouped or cached_summaries):
        all_names = list(dict.fromkeys([*cached_summaries.keys(), *grouped.keys()]))
        target_products = [
            {
                "product_name": k,
                "target_spec": "",
                "target_unit": "元/件",
                "purchase_qty": None,
                "purchase_scale": "small_wholesale",
            }
            for k in all_names
        ]

    summaries: list[ProductSummary] = []
    missing_products: list[str] = []

    for prod in target_products:
        pname = prod["product_name"]
        if pname in cached_summaries:
            summaries.append(ProductSummary.model_validate(cached_summaries[pname]))
            continue

        tspec = prod.get("target_spec", "")
        tunit = prod.get("target_unit", "元/件")
        pqty = prod.get("purchase_qty")
        pscale = prod.get("purchase_scale", "small_wholesale")
        candidates = grouped.get(pname, [])

        if _should_auto_switch_to_piece_unit(
            state.get("user_request", ""),
            list(state.get("explicit_items") or []),
            pname,
            tunit,
            candidates,
        ):
            tunit = "元/件"

        if not candidates:
            missing_products.append(pname)
            summaries.append(
                ProductSummary(
                    product_name=pname,
                    target_unit=tunit,
                    purchase_qty=pqty,
                    purchase_scale=pscale,
                    offer_count=0,
                    notes="各已启用渠道暂未返回原始候选数据。",
                )
            )
            continue

        # Pre-apply deterministic quantity tier pricing before LLM unit normalization
        tier_notes: dict[int, str] = {}
        indexed_candidates = []
        cand_cap = 12 if provider == "ollama" else 30
        for idx, c in enumerate(candidates[:cand_cap]):
            eff_price, tier_note = apply_quantity_tier(c, pqty, tunit)
            if tier_note:
                tier_notes[idx] = tier_note
            indexed_candidates.append(
                {
                    "id": idx,
                    "platform": c.get("platform_label"),
                    "title": c.get("title"),
                    "price_text": c.get("price_text"),
                    "effective_price_cny": eff_price,
                    "unit": c.get("unit"),
                    "net_weight_kg": c.get("net_weight_kg"),
                    "spec": c.get("spec"),
                    "moq": c.get("moq"),
                    "detail_enriched": bool(c.get("detail_enriched")),
                    "tier_applied": tier_note,
                }
            )

        fast_verified: list[dict[str, Any]] = []
        ambiguous_candidates: list[dict[str, Any]] = []
        if provider == "ollama":
            for ic in indexed_candidates:
                up_val, up_reason = try_deterministic_unit_conversion(
                    ic, product_name=pname, target_unit=tunit
                )
                if up_val is not None:
                    fast_verified.append(
                        {
                            "id": ic["id"],
                            "unit_price": up_val,
                            "unit": tunit,
                            "spec": ic.get("spec") or "",
                            "confidence": "high",
                            "reason": up_reason,
                        }
                    )
                else:
                    ambiguous_candidates.append(ic)
        else:
            ambiguous_candidates = indexed_candidates

        review_res: dict[str, Any] = {"verified": list(fast_verified), "notes": ""}
        fast_platforms = {
            str(indexed_candidates[fv["id"]].get("platform") or "")
            for fv in fast_verified
        }
        has_uncovered_platform = any(
            str(ac.get("platform") or "") not in fast_platforms
            for ac in ambiguous_candidates
        )
        if ambiguous_candidates and (
            provider != "ollama" or len(fast_verified) < 5 or has_uncovered_platform
        ):
            review_payload = {
                "product_name": pname,
                "target_spec": tspec,
                "target_unit": tunit,
                "purchase_qty": pqty,
                "candidates": ambiguous_candidates[:8] if provider == "ollama" else ambiguous_candidates,
            }

            def _on_ver_chunk(_raw: str, preview: str, _pn: str = pname, _cnt: int = len(ambiguous_candidates)) -> None:
                if emit:
                    emit(
                        {
                            "agent": "Verifier 审核智能体",
                            "event": "stream_progress",
                            "stream_id": ver_stream_id,
                            "detail": f"正在核验「{_pn}」（{_cnt} 条待消歧）· {preview}",
                            "timestamp": now_iso(),
                        }
                    )

            llm_rev = chat_json_compat(
                llm,
                VERIFIER_PROMPT,
                review_payload,
                provider=provider,
                on_chunk=_on_ver_chunk if emit else None,
            )
            review_res["verified"].extend(llm_rev.get("verified") or [])
            review_res["notes"] = llm_rev.get("notes") or ""
        elif fast_verified:
            review_res["notes"] = f"本地确定性规则极速核定 {len(fast_verified)} 条标准单位报价"
        verified_list: list[VerifiedOffer] = []
        used_ids: set[int] = set()

        for v in review_res.get("verified") or []:
            if not isinstance(v, dict):
                continue
            cid = v.get("id")
            uprice = v.get("unit_price")
            if (
                type(cid) is not int
                or not (0 <= cid < len(indexed_candidates))
                or cid in used_ids
            ):
                continue
            if (
                isinstance(uprice, bool)
                or not isinstance(uprice, (int, float))
                or not (0 < uprice <= 1e12)
            ):
                continue
            used_ids.add(cid)
            orig = candidates[cid]
            moq_ok = check_moq_compatibility(orig, pqty, tunit)
            conf = str(v.get("confidence") or "medium").lower()
            if conf not in ("high", "medium", "low"):
                conf = "medium"
            if orig.get("detail_enriched") and conf == "medium":
                conf = "high"

            verified_list.append(
                VerifiedOffer(
                    product_name=pname,
                    platform_label=str(orig.get("platform_label") or ""),
                    title=str(orig.get("title") or ""),
                    spec=str(v.get("spec") or orig.get("spec") or ""),
                    raw_price=str(
                        orig.get("price_text")
                        or (f"¥{orig['price_cny']}" if orig.get("price_cny") else "")
                    ),
                    unit_price=float(uprice),
                    unit=str(v.get("unit") or tunit),
                    moq=str(orig.get("moq") or ""),
                    moq_compatible=moq_ok,
                    tier_applied=tier_notes.get(cid, ""),
                    detail_enriched=bool(orig.get("detail_enriched")),
                    extraction_method=str(orig.get("extraction_method") or ""),
                    shop_name=str(orig.get("shop_name") or ""),
                    url=str(orig.get("url") or ""),
                    confidence=conf,  # type: ignore[arg-type]
                    reason=str(v.get("reason") or ""),
                )
            )

        kept, dropped = filter_price_outliers(verified_list)
        # Rank MOQ-compatible offers first, then by ascending unit_price
        kept.sort(key=lambda x: (0 if x.moq_compatible else 1, x.unit_price))

        if not kept:
            missing_products.append(pname)
            summaries.append(
                ProductSummary(
                    product_name=pname,
                    target_unit=tunit,
                    purchase_qty=pqty,
                    purchase_scale=pscale,
                    offer_count=0,
                    notes=str(
                        review_res.get("notes")
                        or f"共采集到 {len(candidates)} 条候选，但因规格不符或缺少单位换算依据被审核排除。"
                    ),
                )
            )
        else:
            # Compute summary stats primarily from MOQ-compatible offers if available
            stat_pool = [o for o in kept if o.moq_compatible] or kept
            prices = [o.unit_price for o in stat_pool]
            prod_summary = ProductSummary(
                product_name=pname,
                target_unit=tunit,
                purchase_qty=pqty,
                purchase_scale=pscale,
                offer_count=len(kept),
                detail_inspected_count=sum(1 for o in kept if o.detail_enriched),
                min_price=round(min(prices), 4),
                median_price=round(median(prices), 4),
                mean_price=round(fmean(prices), 4),
                max_price=round(max(prices), 4),
                outliers_removed=dropped,
                offers=kept,
                notes=str(review_res.get("notes") or ""),
            )
            if history_store is not None:
                history_store.record_summary(prod_summary)
            summaries.append(prod_summary)

    needs_retry = bool(missing_products) and round_num < max_rounds
    markdown = _render_markdown_report(summaries, worker_errors, round_num)

    done_msg = (
        f"第 {round_num} 轮审核完成："
        + "；".join(
            f"{s.product_name} {'[缓存]' if s.from_cache else ''}合格 {s.offer_count} 条"
            + (
                f"（均价 ¥{s.mean_price:.2f}/{s.target_unit.replace('元/', '')}）"
                if s.mean_price
                else ""
            )
            for s in summaries
        )
        + (" -> 准备触发补充检索轮次" if needs_retry else " -> 全部汇总并归档完毕")
    )
    log_entry = {
        "timestamp": now_iso(),
        "agent": "Verifier 审核智能体",
        "event": "verified",
        "stream_id": ver_stream_id,
        "detail": done_msg,
    }
    if emit:
        emit(log_entry)

    return {
        "missing_products": missing_products,
        "needs_retry": needs_retry,
        "summaries": [s.model_dump() for s in summaries],
        "final_markdown": markdown,
        "agent_logs": [log_entry],
    }
