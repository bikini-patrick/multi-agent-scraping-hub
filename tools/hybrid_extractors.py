"""Fast zero-token native DOM extractors for 1688, JD, Taobao search & detail pages (with LLM fallback)."""

from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Tag

from schemas import PriceTier, SkuVariant
from tools.dom_cleaner import valid_http_url

PRICE_RE = re.compile(r"(?:[¥￥]|RMB|CNY)\s*(\d+(?:,\d{3})*(?:\.\d+)?)", re.IGNORECASE)
PLAIN_PRICE_RE = re.compile(
    r"(?<!\d)(\d+(?:,\d{3})*(?:\.\d{1,4})?)\s*元(?:\s*/\s*([^\s,，。；;|]{1,8}))?"
)
MOQ_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([袋包桶千克kg公斤吨件个支箱瓶斤]{1,3})\s*起(?:批|订|售|购)")
OFFER_1688_RE = re.compile(r"detail\.1688\.com/offer/(\d+)\.html")
COMPANY_NAME_RE = re.compile(
    r"([\u4e00-\u9fa5A-Za-z0-9（）()]{4,30}(?:有限责任公司|有限公司|制品厂|塑料厂|化工厂|材料厂|加工厂|电器厂|五金厂|包装厂|陶瓷厂|商行|经营部|塑胶行))"
)
CARD_NOISE_TAIL_RE = re.compile(
    r"\s*(?:\d+小时发货|退货包运费|包邮|已售[^\s]{1,12}|成交[^\s]{1,12}|回头率[:：]?\s*\d+%?|诚信通\s*\d+年).*$"
)
TAOBAO_ID_RE = re.compile(r"(?:item\.taobao\.com|detail\.tmall\.com)/item\.htm\?[^\"'<>]*?\bid=(\d+)")
NET_WEIGHT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(千克|公斤|kg|克|g|吨|t|斤)(?![a-zA-Z])", re.IGNORECASE)

UNIT_TO_KG = {
    "千克": 1.0,
    "公斤": 1.0,
    "kg": 1.0,
    "克": 0.001,
    "g": 0.001,
    "斤": 0.5,
    "吨": 1000.0,
    "t": 1000.0,
}

ATTR_KEYWORDS = (
    "净重",
    "毛重",
    "单件重",
    "单位重量",
    "包装",
    "规格",
    "牌号",
    "型号",
    "目数",
    "含量",
    "纯度",
    "品牌",
    "厂家",
    "产地",
    "级别",
    "材质",
    "容量",
    "用途",
    "起批",
    "计价单位",
)

SAMPLE_TRAP_KEYWORDS = (
    "样品",
    "小样",
    "试用",
    "体验装",
    "拿样",
    "色卡",
    "空袋",
    "空桶",
    "空瓶",
    "定金",
    "专拍",
    "补差",
    "运费补差",
)

SCRIPT_JSON_MARKERS = (
    "window.__INIT_DATA",
    "window.__STORE_DATA",
    "window.__ICE_APP_CONTEXT__",
    "__INIT_DATA",
    "iDetailData",
    "iDetailConfig",
    "offerresultData",
    "window.data",
    "Hub.config.set",
    "TShop.Setup",
)


def parse_weight_kg_from_text(text: str) -> float | None:
    """Extract explicit mass in kg from spec/attribute text like '25kg/袋', '500g', '1吨'."""
    if not text:
        return None
    # Prefer slash-packaged weight like '25kg/袋' or '500g/瓶' first
    packed = re.search(
        r"(\d+(?:\.\d+)?)\s*(千克|公斤|kg|克|g|吨|t|斤)\s*[/／每]\s*[袋包桶箱瓶罐件听盒]",
        text,
        re.IGNORECASE,
    )
    wm = packed or NET_WEIGHT_RE.search(text)
    if not wm:
        return None
    val = float(wm.group(1))
    u = wm.group(2).lower()
    factor = UNIT_TO_KG.get(u)
    if factor and 0 < val * factor <= 5000:
        return round(val * factor, 6)
    return None


def _to_pos_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val) if val > 0 else None
    s = str(val).strip().replace(",", "")
    if not s:
        return None
    # Handle price range string like "200.00-225.00" by returning None or single number
    if re.fullmatch(r"[¥￥]?\s*\d+(?:\.\d+)?", s):
        num = float(s.lstrip("¥￥").strip())
        return num if num > 0 else None
    return None


def extract_script_json_objects(html: str, max_objects: int = 8) -> list[Any]:
    """Deterministically decode balanced JSON payloads embedded inside <script> blocks."""
    if not html or "<script" not in html.lower():
        return []
    soup = BeautifulSoup(html, "html.parser")
    decoder = json.JSONDecoder()
    objs: list[Any] = []

    for sc in soup.find_all("script"):
        stype = str(sc.get("type") or "").lower()
        txt = (sc.string or sc.get_text() or "").strip()
        if len(txt) < 20:
            continue

        # 1. Pure application/json or application/ld+json script tags
        if stype in ("application/json", "application/ld+json") and txt[0] in ("{", "["):
            try:
                objs.append(json.loads(txt))
                if len(objs) >= max_objects:
                    return objs
                continue
            except Exception:
                pass

        # 2. Known global assignment markers (1688 __INIT_DATA, Taobao TShop.Setup, etc.)
        for marker in SCRIPT_JSON_MARKERS:
            pos = txt.find(marker)
            if pos < 0:
                continue
            brace_idx = txt.find("{", pos + len(marker))
            if brace_idx < 0 or (brace_idx - pos - len(marker)) > 120:
                continue
            try:
                parsed, _ = decoder.raw_decode(txt, brace_idx)
                if isinstance(parsed, dict) and parsed:
                    objs.append(parsed)
                    break
            except Exception:
                # Some 1688 scripts wrap JSON in JSON.parse("...")
                jp = txt.find("JSON.parse(", pos)
                if 0 <= jp < pos + 140:
                    q_idx = jp + len("JSON.parse(")
                    while q_idx < len(txt) and txt[q_idx].isspace():
                        q_idx += 1
                    if q_idx < len(txt) and txt[q_idx] == '"':
                        try:
                            inner_str, _ = decoder.raw_decode(txt, q_idx)
                            if isinstance(inner_str, str):
                                parsed2 = json.loads(inner_str)
                                if isinstance(parsed2, dict) and parsed2:
                                    objs.append(parsed2)
                                    break
                        except Exception:
                            pass
        if len(objs) >= max_objects:
            break
    return objs


def extract_embedded_detail_signals(html: str) -> dict[str, Any]:
    """Walk embedded 1688 / Taobao / Tmall / JD SSR JSON trees for 0-token SKU matrices, tiers & weights."""
    roots = extract_script_json_objects(html)
    out_attrs: dict[str, str] = {}
    out_tiers: dict[float, PriceTier] = {}
    out_skus: dict[str, SkuVariant] = {}
    net_weight_kg: float | None = None
    begin_amount: float | None = None
    sales_unit = ""
    shop_name = ""

    if not roots:
        return {
            "attributes": out_attrs,
            "price_tiers": [],
            "sku_variants": [],
            "net_weight_kg": None,
            "moq": "",
            "sales_unit": "",
            "shop_name": "",
        }

    # Track Taobao pid:vid -> label mapping & skuId -> propPath + sku2info
    tb_prop_labels: dict[str, str] = {}
    tb_sku_paths: list[tuple[str, str]] = []
    tb_sku_prices: dict[str, tuple[float | None, str]] = {}

    visited = 0

    def _walk(node: Any, depth: int) -> None:
        nonlocal visited, net_weight_kg, begin_amount, sales_unit, shop_name
        if depth > 14 or visited > 4500:
            return
        visited += 1

        if isinstance(node, list):
            for item in node[:120]:
                _walk(item, depth + 1)
            return

        if not isinstance(node, dict):
            return

        # A. Shop / Company Name
        for sk in ("companyName", "sellerNick", "shopName"):
            sv = node.get(sk)
            if not shop_name and isinstance(sv, str) and 2 <= len(sv.strip()) <= 60:
                shop_name = sv.strip()

        # B. Sales unit & MOQ (1688 orderParamModel / tradeModel)
        u_val = node.get("unit") or node.get("offerUnit") or node.get("chargeUnit")
        if not sales_unit and isinstance(u_val, str) and 1 <= len(u_val.strip()) <= 6:
            if any(c in u_val for c in "袋包桶千克kg公斤吨件个支箱瓶斤升"):
                sales_unit = u_val.strip()

        for mk in ("beginAmount", "minOrderQuantity", "minBuyNum"):
            mv = _to_pos_float(node.get(mk))
            if begin_amount is None and mv is not None and mv <= 1e6:
                begin_amount = mv

        # C. Explicit unit weight in kg (1688 freightInfo / pieceWeightScaleInfo / JD weight)
        for wk in ("unitWeight", "suttleWeight", "pieceWeight", "netWeight"):
            wv = _to_pos_float(node.get(wk))
            if net_weight_kg is None and wv is not None and 0 < wv <= 5000:
                net_weight_kg = round(wv, 6)

        # D. Product Feature / Attribute key-value items
        # e.g. {"name": "包装规格", "value": "25kg/袋"} or {"attrName": "牌号", "attrValue": "T30S"}
        ak = node.get("name") or node.get("attrName") or node.get("label")
        av = node.get("value") or node.get("attrValue")
        if (
            isinstance(ak, str)
            and isinstance(av, (str, int, float))
            and not isinstance(av, bool)
            and "price" not in node
            and "skuId" not in node
            and "values" not in node
        ):
            k_clean = _clean_space(ak).rstrip(":：")
            v_clean = _clean_space(str(av))
            if 1 <= len(k_clean) <= 18 and 1 <= len(v_clean) <= 80:
                if any(kw in k_clean for kw in ATTR_KEYWORDS):
                    out_attrs.setdefault(k_clean, v_clean)

        # E. 1688 Price Ranges: [[2, 215.0], [10, 198.0]] or [{"beginAmount": 2, "price": "215.0"}]
        for pk in ("priceRange", "priceRanges", "stepPriceList", "priceRangeOriginal"):
            pr = node.get(pk)
            if not isinstance(pr, list):
                continue
            for entry in pr[:10]:
                if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                    mq = _to_pos_float(entry[0])
                    pc = _to_pos_float(entry[1])
                    if mq and pc:
                        out_tiers.setdefault(mq, PriceTier(min_qty=mq, price_cny=pc, unit=sales_unit))
                elif isinstance(entry, dict):
                    mq = _to_pos_float(
                        entry.get("beginAmount")
                        or entry.get("startQuantity")
                        or entry.get("min_qty")
                        or entry.get("count")
                    )
                    pc = _to_pos_float(
                        entry.get("convertPrice")
                        or entry.get("discountPrice")
                        or entry.get("price")
                    )
                    if mq and pc:
                        out_tiers.setdefault(mq, PriceTier(min_qty=mq, price_cny=pc, unit=sales_unit))

        # F. 1688 `skuMap` / `skuInfoMap`: {"25kg/袋&gt;T30S": {"price": "215.00", "discountPrice": "208.00", "canBookCount": 800}}
        for smk in ("skuMap", "skuInfoMap", "skuInfoMapOriginal"):
            smap = node.get(smk)
            if not isinstance(smap, dict):
                continue
            for raw_sname, sinfo in list(smap.items())[:30]:
                if not isinstance(sinfo, dict):
                    continue
                sname = _clean_space(
                    str(sinfo.get("specAttrs") or raw_sname)
                    .replace("&gt;", " / ")
                    .replace(">", " / ")
                )
                if not sname:
                    continue
                sp = _to_pos_float(sinfo.get("discountPrice")) or _to_pos_float(sinfo.get("price"))
                # If SKU lacks its own price in 1688 step-price mode, leave None (tiers apply)
                cnt = sinfo.get("canBookCount")
                st_txt = f"可售{cnt}" if isinstance(cnt, int) and cnt >= 0 else ""
                prev = out_skus.get(sname)
                if prev is None or (prev.price_cny is None and sp is not None):
                    out_skus[sname] = SkuVariant(
                        name=sname[:80],
                        price_cny=sp,
                        stock_text=st_txt[:30],
                    )

        # G. Taobao / Tmall `skuBase` (props + skus) & `skuCore.sku2info`
        if "props" in node and isinstance(node["props"], list) and "skus" in node and isinstance(node["skus"], list):
            for p_grp in node["props"][:10]:
                if not isinstance(p_grp, dict):
                    continue
                pid = str(p_grp.get("pid") or "").strip()
                for val_item in (p_grp.get("values") or [])[:40]:
                    if isinstance(val_item, dict):
                        vid = str(val_item.get("vid") or "").strip()
                        vname = _clean_space(str(val_item.get("name") or ""))
                        if pid and vid and vname:
                            tb_prop_labels[f"{pid}:{vid}"] = vname
            for sk_item in node["skus"][:40]:
                if isinstance(sk_item, dict):
                    sid = str(sk_item.get("skuId") or "").strip()
                    ppath = str(sk_item.get("propPath") or "").strip()
                    if sid and ppath:
                        tb_sku_paths.append((sid, ppath))

        if "sku2info" in node and isinstance(node["sku2info"], dict):
            for sid, sdata in list(node["sku2info"].items())[:45]:
                if sid == "0" or not isinstance(sdata, dict):
                    continue
                p_obj = sdata.get("subPrice") if isinstance(sdata.get("subPrice"), dict) else sdata.get("price")
                ptxt = p_obj.get("priceText") if isinstance(p_obj, dict) else None
                pval = _to_pos_float(ptxt)
                qty = sdata.get("quantity")
                qtxt = f"库存{qty}" if isinstance(qty, int) else ""
                tb_sku_prices[str(sid)] = (pval, qtxt)

        for v in node.values():
            if isinstance(v, (dict, list)):
                _walk(v, depth + 1)

    for r in roots:
        _walk(r, 0)

    # Assemble Taobao / Tmall SKUs if discovered
    if tb_sku_paths and tb_prop_labels:
        for sid, ppath in tb_sku_paths:
            parts = [tb_prop_labels.get(seg, "") for seg in ppath.split(";") if seg]
            label = " / ".join(p for p in parts if p)
            if not label:
                continue
            pval, qtxt = tb_sku_prices.get(sid, (None, ""))
            if label not in out_skus or (out_skus[label].price_cny is None and pval is not None):
                out_skus[label] = SkuVariant(name=label[:80], price_cny=pval, stock_text=qtxt[:30])

    # Finalize tier list with sequential max_qty & unit
    sorted_tiers = sorted(out_tiers.values(), key=lambda t: t.min_qty)
    for idx, t in enumerate(sorted_tiers):
        if not t.unit and sales_unit:
            t.unit = sales_unit
        if t.max_qty is None and idx + 1 < len(sorted_tiers):
            nxt_min = sorted_tiers[idx + 1].min_qty
            if nxt_min > t.min_qty:
                t.max_qty = nxt_min - 1

    # Infer net_weight_kg from extracted JSON attributes if unitWeight wasn't set directly
    if net_weight_kg is None:
        for k, v in out_attrs.items():
            if any(w in k for w in ("净重", "包装规格", "规格", "单位重量", "单件重")):
                w_kg = parse_weight_kg_from_text(v)
                if w_kg:
                    net_weight_kg = w_kg
                    break

    moq_str = ""
    if begin_amount is not None:
        moq_str = f"{begin_amount:g}{sales_unit or '件'}起批"

    return {
        "attributes": out_attrs,
        "price_tiers": sorted_tiers[:6],
        "sku_variants": list(out_skus.values())[:20],
        "net_weight_kg": net_weight_kg,
        "moq": moq_str,
        "sales_unit": sales_unit,
        "shop_name": shop_name,
    }


def select_best_sku_variant(
    sku_variants: list[SkuVariant],
    *,
    target_spec: str = "",
    target_unit: str = "元/件",
    purchase_qty: float | None = None,
) -> tuple[SkuVariant | None, float | None]:
    """Deterministically pick the best matching bulk/target SKU and avoid sample/deposit traps."""
    if not sku_variants:
        return None, None

    need_kg = any(u in target_unit.lower() for u in ("kg", "千克", "公斤", "吨"))
    is_bulk_order = bool(
        (need_kg and (purchase_qty is None or purchase_qty >= 5.0))
        or (not need_kg and purchase_qty is not None and purchase_qty >= 5.0)
    )
    spec_tokens = [
        tok.lower()
        for tok in re.split(r"[\s,，/／|;；·()（）]+", target_spec or "")
        if len(tok.strip()) >= 2
    ]

    scored: list[tuple[float, float, SkuVariant, float | None]] = []
    for sku in sku_variants:
        name = sku.name.strip()
        low = name.lower()
        # Skip out-of-stock SKUs when stock is explicitly 0
        if sku.stock_text in ("可售0", "库存0"):
            continue

        sku_kg = parse_weight_kg_from_text(name)
        is_trap = any(kw in name for kw in SAMPLE_TRAP_KEYWORDS)

        score = 0.0
        if sku.price_cny is not None and sku.price_cny > 0:
            score += 15.0

        # Spec token match bonus
        for tok in spec_tokens:
            if tok in low:
                score += 25.0

        if is_trap:
            score -= 120.0 if is_bulk_order else -10.0

        if need_kg and sku_kg is not None:
            if is_bulk_order:
                if sku_kg < 1.0:
                    score -= 60.0  # Penalize 50g/500g sample packs on bulk orders
                elif 1.0 <= sku_kg < 5.0 and (purchase_qty is None or purchase_qty >= 20.0):
                    score -= 15.0
                elif 5.0 <= sku_kg <= 1000.0:
                    score += 25.0  # Standard 10kg / 20kg / 25kg / 50kg / 200kg industrial packs
            else:
                # Small sample order (< 5kg): prefer smaller packs close to purchase_qty
                if purchase_qty and sku_kg <= max(5.0, purchase_qty * 2.5):
                    score += 20.0

        # Effective unit cost tie-breaker (lower cost per kg wins among equally matched specs)
        eff_unit_cost = 1e9
        if sku.price_cny and sku.price_cny > 0:
            if need_kg and sku_kg and sku_kg > 0:
                eff_unit_cost = sku.price_cny / sku_kg
            else:
                eff_unit_cost = sku.price_cny

        scored.append((score, -eff_unit_cost, sku, sku_kg))

    if not scored:
        return None, None

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    best_score, _, best_sku, best_kg = scored[0]
    # Do not auto-pick a trap SKU for bulk orders
    if is_bulk_order and any(kw in best_sku.name for kw in SAMPLE_TRAP_KEYWORDS):
        return None, None
    return best_sku, best_kg


def _clean_space(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _climb_card_container(a_tag: Tag, max_hops: int = 5) -> Tag:
    node: Tag = a_tag
    for _ in range(max_hops):
        parent = node.parent
        if not isinstance(parent, Tag) or parent.name in ("body", "html", "main"):
            break
        txt = _clean_space(parent.get_text(" ", strip=True))
        # Stop climbing once container holds a reasonable single-card text span with a price symbol
        if 18 <= len(txt) <= 550 and ("¥" in txt or "￥" in txt or "元" in txt):
            return parent
        if len(txt) > 700:
            break
        node = parent
    return node


def extract_jd_search_cards(html: str, max_items: int = 6) -> list[dict[str, Any]]:
    """Zero-token native extractor for JD search results (`search.jd.com`)."""
    if not html:
        return []
    soup = BeautifulSoup(html, "html.parser")
    results: list[dict[str, Any]] = []
    seen_skus: set[str] = set()

    for li in soup.select("li.gl-item, div.gl-i-wrap, [data-sku]"):
        sku = str(li.get("data-sku") or "").strip()
        if not sku:
            parent_sku = li.find_parent(attrs={"data-sku": True})
            sku = str(parent_sku.get("data-sku") or "").strip() if parent_sku else ""
        if sku and sku in seen_skus:
            continue

        name_el = li.select_one(".p-name em, .p-name a, a[title]")
        price_el = li.select_one(".p-price i, .p-price strong")
        shop_el = li.select_one(".p-shop a, .curr-shop")
        link_el = li.select_one(".p-name a[href], .p-img a[href], a[href*='item.jd.com']")

        title = _clean_space(name_el.get_text(" ", strip=True) if name_el else "")
        price_str = _clean_space(price_el.get_text("", strip=True) if price_el else "")
        price_num: float | None = None
        m = re.search(r"\d+(?:\.\d+)?", price_str.replace(",", ""))
        if m:
            price_num = float(m.group(0))

        url = ""
        if link_el and link_el.get("href"):
            url = valid_http_url(urljoin("https://search.jd.com", str(link_el["href"])))
        if not url and sku.isdigit():
            url = f"https://item.jd.com/{sku}.html"

        if not title or price_num is None or price_num <= 0 or not url:
            continue

        if sku:
            seen_skus.add(sku)
        shop = _clean_space(shop_el.get_text(" ", strip=True) if shop_el else "")
        results.append(
            {
                "title": title[:200],
                "price_text": f"¥{price_num:g}",
                "price_cny": price_num,
                "unit": "件",
                "spec": "",
                "moq": "1件",
                "shop_name": shop[:80],
                "url": url,
                "extraction_method": "hybrid_dom",
            }
        )
        if len(results) >= max_items:
            break

    return results


def extract_1688_search_cards(html: str, max_items: int = 6) -> list[dict[str, Any]]:
    """Zero-token native extractor for 1688 search cards (`s.1688.com`)."""
    if not html:
        return []
    soup = BeautifulSoup(html, "html.parser")
    results: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for a in soup.find_all("a", href=True):
        href = str(a.get("href") or "")
        m_id = OFFER_1688_RE.search(href)
        if not m_id:
            continue
        offer_id = m_id.group(1)
        if offer_id in seen_ids:
            continue

        card = _climb_card_container(a)
        card_text = _clean_space(card.get_text(" ", strip=True))
        card_text = re.sub(r"([¥￥])\s*(\d+)\s*\.\s*(\d{1,4})", r"\1\2.\3", card_text)

        t_el = card.select_one(
            "[class*='TitleText'], [class*='offer-title'], .title, h2, h3, h4"
        )
        title = _clean_space(
            str(a.get("title") or a.get("aria-label") or "")
            or (str(t_el.get("title") or "") or t_el.get_text(" ", strip=True) if t_el else "")
            or a.get_text(" ", strip=True)
        )
        if len(title) < 4:
            any_titled = card.select_one("[title]")
            if any_titled:
                title = _clean_space(str(any_titled.get("title") or ""))
        # Strip leading/trailing price noise and shipping badges if anchor wrapped whole card
        title = _clean_space(re.sub(r"([¥￥])\s*(\d+)\s*\.\s*(\d{1,4})", r"\1\2.\3", title))
        title = re.sub(r"^[¥￥]\s*\d+(?:\.\d+)?\s*", "", title).strip()
        title = re.split(r"\s*[¥￥]\s*\d", title, maxsplit=1)[0].strip()
        title = CARD_NOISE_TAIL_RE.sub("", title).strip()
        if len(title) < 4:
            continue

        p_el = card.select_one("[class*='pcPrice--'], [class*='price-num'], [class*='price']")
        p_compact = p_el.get_text("", strip=True) if p_el else ""
        pm = (
            PRICE_RE.search(p_compact)
            or PRICE_RE.search(card_text)
            or PLAIN_PRICE_RE.search(card_text)
        )
        if not pm:
            continue
        price_num = float(pm.group(1).replace(",", ""))
        if price_num <= 0:
            continue

        moq_m = MOQ_RE.search(card_text)
        moq_str = f"{moq_m.group(1)}{moq_m.group(2)}起批" if moq_m else ""
        if not moq_str:
            moq_el = card.select_one("[data-testid='product-sales-or-moq'], [class*='pcMoq--']")
            if moq_el:
                m_txt = _clean_space(moq_el.get_text(" ", strip=True))
                if "起" in m_txt:
                    moq_str = m_txt[:30]
        unit_str = moq_m.group(2) if moq_m else ""
        if not unit_str:
            um = re.search(r"/\s*([袋包桶千克kg公斤吨件个支箱瓶斤]{1,2})", card_text)
            unit_str = um.group(1) if um else ""
        if not unit_str:
            # Infer kg/bag when industrial bulk powder/granule title explicitly specifies weight or mesh
            wm = parse_weight_kg_from_text(title)
            if wm and any(p in title for p in ("/袋", "/包", "/桶")):
                unit_str = next(p for p in ("袋", "包", "桶") if f"/{p}" in title)

        shop_el = card.select_one(
            "[data-testid='product-supplier'], [class*='MerchantLine--'], [class*='company-name']"
        )
        shop_str = _clean_space(
            (str(shop_el.get("title") or "") or shop_el.get_text(" ", strip=True))
            if shop_el
            else ""
        )[:80]
        if not shop_str:
            cm = COMPANY_NAME_RE.search(card_text)
            if cm:
                shop_str = cm.group(1).strip()[:80]

        seen_ids.add(offer_id)
        results.append(
            {
                "title": title[:180],
                "price_text": f"¥{price_num:g}" + (f"/{unit_str}" if unit_str else ""),
                "price_cny": price_num,
                "unit": unit_str or "件",
                "spec": "",
                "moq": moq_str,
                "shop_name": shop_str,
                "url": f"https://detail.1688.com/offer/{offer_id}.html",
                "extraction_method": "hybrid_dom",
            }
        )
        if len(results) >= max_items:
            break

    # Supplement with embedded 1688 SSR offer list JSON if DOM cards were sparse
    if len(results) < max_items and "<script" in html.lower():
        for root in extract_script_json_objects(html, max_objects=5):
            visited = 0

            def _scan_offers(node: Any, depth: int) -> None:
                nonlocal visited
                if depth > 12 or visited > 2500 or len(results) >= max_items:
                    return
                visited += 1
                if isinstance(node, list):
                    for it in node[:60]:
                        _scan_offers(it, depth + 1)
                    return
                if not isinstance(node, dict):
                    return
                oid = str(node.get("offerId") or node.get("id") or "").strip()
                subj = _clean_space(
                    re.sub(r"<[^>]+>", "", str(node.get("subject") or node.get("title") or ""))
                )
                p_num = (
                    _to_pos_float(node.get("tradePrice"))
                    or _to_pos_float(node.get("price"))
                    or _to_pos_float(node.get("strPrice"))
                )
                if oid.isdigit() and len(oid) >= 8 and oid not in seen_ids and len(subj) >= 4 and p_num:
                    seen_ids.add(oid)
                    u_str = str(node.get("unit") or node.get("offerUnit") or "件").strip()[:6]
                    q_beg = _to_pos_float(node.get("quantityBegin") or node.get("beginAmount"))
                    moq_s = f"{q_beg:g}{u_str}起批" if q_beg else ""
                    comp = _clean_space(str(node.get("companyName") or node.get("loginId") or ""))[:80]
                    results.append(
                        {
                            "title": subj[:180],
                            "price_text": f"¥{p_num:g}/{u_str}",
                            "price_cny": p_num,
                            "unit": u_str or "件",
                            "spec": "",
                            "moq": moq_s,
                            "shop_name": comp,
                            "url": f"https://detail.1688.com/offer/{oid}.html",
                            "extraction_method": "hybrid_dom",
                        }
                    )
                    return
                for val in node.values():
                    if isinstance(val, (dict, list)):
                        _scan_offers(val, depth + 1)

            _scan_offers(root, 0)
            if len(results) >= max_items:
                break

    return results


def extract_taobao_search_cards(html: str, max_items: int = 6) -> list[dict[str, Any]]:
    """Zero-token native extractor for Taobao/Tmall search cards (`s.taobao.com`)."""
    if not html:
        return []
    soup = BeautifulSoup(html, "html.parser")
    results: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for a in soup.find_all("a", href=True):
        href = str(a.get("href") or "")
        if href.startswith("//"):
            href = "https:" + href
        m_id = TAOBAO_ID_RE.search(href)
        if not m_id:
            continue
        item_id = m_id.group(1)
        if item_id in seen_ids:
            continue

        card = _climb_card_container(a)
        card_text = _clean_space(card.get_text(" ", strip=True))
        title = _clean_space(str(a.get("title") or "") or a.get_text(" ", strip=True))
        title = re.sub(r"^[¥￥]\s*\d+(?:\.\d+)?\s*", "", title).strip()
        if len(title) < 4:
            continue

        pm = PRICE_RE.search(card_text)
        if not pm:
            continue
        price_num = float(pm.group(1).replace(",", ""))
        if price_num <= 0:
            continue

        host = "detail.tmall.com" if "tmall.com" in href else "item.taobao.com"
        seen_ids.add(item_id)
        results.append(
            {
                "title": title[:180],
                "price_text": f"¥{price_num:g}",
                "price_cny": price_num,
                "unit": "件",
                "spec": "",
                "moq": "1件",
                "shop_name": "",
                "url": f"https://{host}/item.htm?id={item_id}",
                "extraction_method": "hybrid_dom",
            }
        )
        if len(results) >= max_items:
            break

    # Supplement with embedded Taobao SSR itemsArray JSON if DOM cards were sparse
    if len(results) < max_items and "<script" in html.lower():
        for root in extract_script_json_objects(html, max_objects=5):
            visited = 0

            def _scan_tb(node: Any, depth: int) -> None:
                nonlocal visited
                if depth > 12 or visited > 2500 or len(results) >= max_items:
                    return
                visited += 1
                if isinstance(node, list):
                    for it in node[:60]:
                        _scan_tb(it, depth + 1)
                    return
                if not isinstance(node, dict):
                    return
                iid = str(node.get("item_id") or node.get("nid") or "").strip()
                subj = _clean_space(
                    re.sub(r"<[^>]+>", "", str(node.get("title") or node.get("raw_title") or ""))
                )
                p_num = _to_pos_float(node.get("price") or node.get("view_price"))
                if iid.isdigit() and len(iid) >= 8 and iid not in seen_ids and len(subj) >= 4 and p_num:
                    seen_ids.add(iid)
                    nick = _clean_space(str(node.get("nick") or node.get("shopName") or ""))[:80]
                    results.append(
                        {
                            "title": subj[:180],
                            "price_text": f"¥{p_num:g}",
                            "price_cny": p_num,
                            "unit": "件",
                            "spec": "",
                            "moq": "1件",
                            "shop_name": nick,
                            "url": f"https://item.taobao.com/item.htm?id={iid}",
                            "extraction_method": "hybrid_dom",
                        }
                    )
                    return
                for val in node.values():
                    if isinstance(val, (dict, list)):
                        _scan_tb(val, depth + 1)

            _scan_tb(root, 0)
            if len(results) >= max_items:
                break

    return results


def try_hybrid_list_extraction(
    channel: str,
    html: str,
    *,
    max_items: int = 6,
) -> list[dict[str, Any]]:
    """Attempt fast zero-token DOM extraction for known e-commerce search pages."""
    if channel == "browser_jd":
        return extract_jd_search_cards(html, max_items=max_items)
    if channel == "browser_1688":
        return extract_1688_search_cards(html, max_items=max_items)
    if channel == "browser_taobao":
        return extract_taobao_search_cards(html, max_items=max_items)
    return []


def extract_100ppi_table_offers(
    html: str,
    *,
    base_url: str = "https://www.100ppi.com/mprice/",
    target_spec: str = "",
    max_items: int = 5,
) -> list[dict[str, Any]]:
    """Zero-token extractor for 生意社 (`www.100ppi.com/mprice/plist-*.html`) live spot price tables."""
    if not html or "<table" not in html.lower():
        return []
    soup = BeautifulSoup(html, "html.parser")
    spec_tokens = [
        tok.lower()
        for tok in re.split(r"[\s,，/／;；|()（）\-]+", target_spec or "")
        if len(tok.strip()) >= 2 and tok.strip() not in ("注塑级", "拉丝级", "工业级", "食品级", "国标")
    ]
    soft_tokens = [
        tok.lower()
        for tok in re.split(r"[\s,，/／;；|()（）\-]+", target_spec or "")
        if len(tok.strip()) >= 2
    ]

    candidates: list[tuple[int, dict[str, Any]]] = []
    seen_urls: set[str] = set()

    for tb in soup.find_all("table"):
        trs = tb.find_all("tr")
        if len(trs) < 2:
            continue
        header_cells = [_clean_space(c.get_text(" ", strip=True)) for c in trs[0].find_all(["th", "td"])]
        if not any("报价" in h or "价格" in h for h in header_cells):
            continue

        for tr in trs[1:60]:
            tds = tr.find_all("td")
            if len(tds) < 4:
                continue
            cols = [_clean_space(td.get_text(" ", strip=True)) for td in tds]
            prod_col = cols[0]
            spec_col = cols[1] if len(cols) > 1 else ""
            brand_col = cols[2] if len(cols) > 2 else ""
            quote_col = cols[3] if len(cols) > 3 else ""
            region_col = cols[5] if len(cols) > 5 else ""
            dealer_col = re.sub(r"\s*VIP\s*$", "", cols[6] if len(cols) > 6 else "", flags=re.IGNORECASE).strip()
            date_col = cols[7] if len(cols) > 7 else ""

            pm = PLAIN_PRICE_RE.search(quote_col) or PRICE_RE.search(quote_col)
            if not pm:
                continue
            price_num = float(pm.group(1).replace(",", ""))
            if price_num <= 0:
                continue
            unit_str = "吨"
            if "/" in quote_col:
                u_part = quote_col.split("/", 1)[1].strip()
                if u_part:
                    unit_str = u_part[:8]

            detail_url = ""
            for a in tr.find_all("a", href=True):
                href = str(a.get("href") or "")
                full_u = valid_http_url(urljoin(base_url, href))
                if full_u and "detail-" in full_u:
                    detail_url = full_u
                    break
                if full_u and not detail_url:
                    detail_url = full_u
            detail_url = detail_url or base_url
            if detail_url in seen_urls:
                continue

            row_hay = f"{prod_col} {spec_col} {brand_col}".lower()
            if spec_tokens and not any(st in row_hay for st in spec_tokens):
                score = 0
            else:
                score = 10 + sum(3 for st in soft_tokens if st in row_hay)

            seen_urls.add(detail_url)
            spec_parts = [p for p in (spec_col, brand_col, region_col, date_col) if p]
            title_parts = [p for p in (brand_col, prod_col, spec_col) if p]
            candidates.append(
                (
                    score,
                    {
                        "platform_label": "生意社现货",
                        "title": " ".join(title_parts)[:160] or prod_col,
                        "price_text": quote_col[:60],
                        "price_cny": price_num,
                        "unit": unit_str,
                        "spec": " · ".join(spec_parts)[:120],
                        "moq": "",
                        "shop_name": dealer_col[:80],
                        "url": detail_url,
                        "extraction_method": "hybrid_dom",
                    },
                )
            )

    if not candidates:
        return []
    matched_grade = [c for sc, c in candidates if sc >= 10]
    if matched_grade:
        return matched_grade[:max_items]
    candidates.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in candidates[:max_items]]


def extract_so_organic_snippets(html: str, max_cards: int = 10) -> list[dict[str, str]]:
    """Extract clean organic search cards and direct `data-mdurl` URLs from 360 Search (`www.so.com/s`)."""
    if not html:
        return []
    soup = BeautifulSoup(html, "html.parser")
    cards: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    for li in soup.select("li.res-list"):
        a = li.select_one("h3 a")
        if not a:
            continue
        raw_url = str(a.get("data-mdurl") or a.get("href") or "").strip()
        url = valid_http_url(raw_url)
        if not url or "so.com/link" in url or url in seen_urls:
            continue
        title = _clean_space(a.get_text(" ", strip=True))
        if not title:
            continue
        for noise in li(["script", "style", "noscript", "svg"]):
            noise.decompose()
        snippet = _clean_space(li.get_text(" ", strip=True))
        snippet = re.sub(r"([¥￥])\s*(\d+)\s*\.\s*(\d{1,4})", r"\1\2.\3", snippet)
        seen_urls.add(url)
        cards.append(
            {
                "title": title[:140],
                "url": url,
                "snippet": snippet[:360],
            }
        )
        if len(cards) >= max_cards:
            break
    return cards


def extract_detail_signals(html: str) -> dict[str, Any]:
    """Deterministically extract attributes, price ladders, SKU matrices & net weight from SSR JSON + DOM."""
    if not html:
        return {
            "attributes": {},
            "price_tiers": [],
            "sku_variants": [],
            "net_weight_kg": None,
            "moq": "",
            "sales_unit": "",
            "shop_name": "",
        }

    # 0. Extract embedded 1688 / Taobao / JD SSR script JSON first (before <script> tags are stripped!)
    embedded = extract_embedded_detail_signals(html)

    soup = BeautifulSoup(html, "html.parser")
    for noise in soup(["script", "style", "svg", "noscript"]):
        noise.decompose()

    attributes: dict[str, str] = dict(embedded.get("attributes") or {})

    # 1. Extract table / dl / li key-value specifications
    for tr in soup.find_all("tr"):
        cells = [_clean_space(c.get_text(" ", strip=True)) for c in tr.find_all(["th", "td"])]
        for idx in range(0, len(cells) - 1, 2):
            k, v = cells[idx].rstrip(":："), cells[idx + 1]
            if 1 <= len(k) <= 18 and 1 <= len(v) <= 80 and any(ak in k for ak in ATTR_KEYWORDS):
                attributes.setdefault(k, v)

    for li in soup.select("li, div.od-pc-attribute-item, dl"):
        txt = _clean_space(li.get_text(" ", strip=True))
        if ":" in txt or "：" in txt:
            parts = re.split(r"[:：]", txt, maxsplit=1)
            k, v = parts[0].strip(), parts[1].strip()
            if 1 <= len(k) <= 16 and 1 <= len(v) <= 60 and any(ak in k for ak in ATTR_KEYWORDS):
                attributes.setdefault(k, v)

    raw_lines = [
        _clean_space(line)
        for line in soup.get_text("\n", strip=True).splitlines()
        if _clean_space(line)
    ]
    full_text = "\n".join(raw_lines)

    # 2. Extract quantity price tiers like "1-9袋 ¥225" / "≥10袋 ¥210" / "10千克及以上 ¥8.50"
    tiers: list[PriceTier] = []
    seen_min: set[float] = set()
    tier_patterns = [
        re.compile(
            r"(?:≥|>=)\s*(\d+(?:\.\d+)?)\s*([袋包桶千克kg公斤吨件个支箱瓶斤]{0,3})(?:及以上|以上)?\s*[¥￥]\s*(\d+(?:\.\d+)?)()"
        ),
        re.compile(
            r"(\d+(?:\.\d+)?)\s*[-~至到]\s*(\d+(?:\.\d+)?)\s*([袋包桶千克kg公斤吨件个支箱瓶斤]{0,3})\s*[¥￥]\s*(\d+(?:\.\d+)?)"
        ),
        re.compile(
            r"(\d+(?:\.\d+)?)\s*([袋包桶千克kg公斤吨件个支箱瓶斤]{1,3})(?:及以上|以上|起批)\s*[¥￥]\s*(\d+(?:\.\d+)?)()"
        ),
        re.compile(
            r"^[¥￥]\s*(\d+(?:\.\d+)?)\s*(?:≥|>=)?\s*(\d+(?:\.\d+)?)\s*(?:[-~至到]\s*(\d+(?:\.\d+)?))?\s*([袋包桶千克kg公斤吨件个支箱瓶斤]{1,3})(?:及以上|以上)?$"
        ),
    ]
    for line in raw_lines:
        for pat_idx, pat in enumerate(tier_patterns):
            for m in pat.finditer(line):
                if pat_idx in (0, 2):
                    low_s, unit_s, price_s, _ = m.groups()
                    high_s = None
                elif pat_idx == 1:
                    low_s, high_s, unit_s, price_s = m.groups()
                else:
                    price_s, low_s, high_s, unit_s = m.groups()
                low_v = float(low_s)
                high_v = float(high_s) if high_s else None
                price_v = float(price_s)
                if low_v <= 0 or price_v <= 0 or low_v in seen_min:
                    continue
                if high_v is not None and high_v < low_v:
                    continue
                seen_min.add(low_v)
                tiers.append(
                    PriceTier(min_qty=low_v, max_qty=high_v, price_cny=price_v, unit=unit_s)
                )
    tiers.sort(key=lambda t: t.min_qty)
    final_tiers = list(embedded.get("price_tiers") or []) or tiers

    # 3. Extract SKU option items (prefer embedded JSON SKUs with exact prices, supplement with DOM)
    sku_variants: list[SkuVariant] = list(embedded.get("sku_variants") or [])
    seen_sku_names: set[str] = {s.name for s in sku_variants}
    for sku_el in soup.select(
        "[class*='sku-item'], [class*='prop-item'], [data-sku-id], .item-selected, .J_TSaleProp li"
    ):
        stxt = _clean_space(sku_el.get_text(" ", strip=True))
        if not (2 <= len(stxt) <= 90) or stxt in seen_sku_names:
            continue
        pm = PRICE_RE.search(stxt)
        p_val = float(pm.group(1).replace(",", "")) if pm else None
        stock_m = re.search(r"(?:库存|可售)\s*(\d+[^\s]*)", stxt)
        seen_sku_names.add(stxt)
        sku_variants.append(
            SkuVariant(
                name=stxt[:70],
                price_cny=p_val,
                stock_text=stock_m.group(0) if stock_m else "",
            )
        )
        if len(sku_variants) >= 20:
            break

    # 4. Infer single-unit net weight in kg from embedded JSON or explicit DOM attributes
    net_weight_kg: float | None = embedded.get("net_weight_kg")
    if net_weight_kg is None:
        for k, v in attributes.items():
            if any(w in k for w in ("净重", "包装规格", "规格", "单位重量", "单件重")):
                w_kg = parse_weight_kg_from_text(v)
                if w_kg:
                    net_weight_kg = w_kg
                    break

    moq_str = str(embedded.get("moq") or "")
    if not moq_str:
        moq_m = MOQ_RE.search(full_text)
        moq_str = f"{moq_m.group(1)}{moq_m.group(2)}起批" if moq_m else ""

    return {
        "attributes": attributes,
        "price_tiers": [t.model_dump() for t in final_tiers[:6]],
        "sku_variants": [s.model_dump() for s in sku_variants],
        "net_weight_kg": net_weight_kg,
        "moq": moq_str,
        "sales_unit": str(embedded.get("sales_unit") or ""),
        "shop_name": str(embedded.get("shop_name") or ""),
    }
