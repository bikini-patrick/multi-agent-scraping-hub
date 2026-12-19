"""Supervisor Agent: volume-aware task decomposition, SQLite cache check, and worker dispatch."""

from __future__ import annotations

import re
import uuid
from typing import Any
from urllib.parse import urlsplit

from llm_client import LLMClient, chat_json_compat
from schemas import CHANNEL_NAMES, HubState, SubTask, now_iso
from storage_hub import QuoteHistoryStore

SUPERVISOR_PROMPT = """你是多智能体商品数据采集中枢的总指挥（Supervisor Agent）。
你的职责是将用户的采购/选品/比价需求拆解为结构化的目标商品清单（含采购量级感知），并为每个已启用的采集渠道生成最合适的检索关键词。

可用采集渠道说明：
- search_grounding：大模型联网广域搜索（适合全网公开B2B报价、近期市场均价、多平台线索发现）
- public_b2b：公开工业品/原料行情网采集（适合化工、塑料、金属、大宗原料在生意社及公开目录页的报价）
- browser_1688：1688 批发平台浏览器智能体（适合源头工厂批发价、阶梯价与起批量，关键词宜简短如"PP T30S 25kg"）
- browser_taobao：淘宝/天猫浏览器智能体（适合打样/零售/小批量采购与成品规格比价）
- browser_jd：京东浏览器智能体（适合标品、品牌工业品与自营现货比价）

采购量级（purchase_scale）分类规则：
- sample_retail：用户明确表示打样、试用、零买、1~5件或几百克~几公斤小样
- bulk_wholesale：用户明确表示大宗量产采购（如 ≥500kg、整吨、≥1000件）
- small_wholesale：常规中小批量采购或未指明具体数量（默认）

严格输出 JSON 对象，格式如下：
{
  "products": [
    {
      "product_name": "标准商品名称",
      "target_spec": "规格/牌号/材质要求（无则留空）",
      "target_unit": "目标对比单价单位（原料用 元/kg，成品/标准件用 元/件）",
      "purchase_qty": null,
      "purchase_scale": "small_wholesale",
      "channel_queries": {
        "search_grounding": "该渠道最优搜索词",
        "public_b2b": "该渠道最优搜索词",
        "browser_1688": "该渠道最优搜索词",
        "browser_taobao": "该渠道最优搜索词",
        "browser_jd": "该渠道最优搜索词"
      }
    }
  ]
}
注意：
1. purchase_qty 填换算到 target_unit 对应量纲的正数（例如买 2 吨且 target_unit 为 元/kg，则填 2000；未提及数量则填 null）。
2. 若处于补采轮次（missing_products 非空），只针对 missing_products 换用同义词/行业俗称/去修饰语生成新搜索词。
3. 最多拆解 6 个核心商品，搜索词精炼不带多余标点。"""

URL_REGEX = re.compile(r"https?://[^\s,，;；\"'<>]+")
FAST_QTY_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(吨|t|千克|公斤|kg|克|g|斤|件|个|支|套|瓶|袋|桶|台|把|只|双|盒|箱)",
    re.IGNORECASE,
)

RAW_MATERIAL_KEYWORDS = (
    "粉",
    "土",
    "砂",
    "矿",
    "颗粒",
    "切片",
    "母粒",
    "再生料",
    "新料",
    "树脂",
    "塑料",
    "橡胶",
    "硅胶",
    "乳液",
    "溶液",
    "溶剂",
    "原液",
    "酸",
    "碱",
    "盐",
    "氧化物",
    "碳酸",
    "硫酸",
    "氯化",
    "氢氧",
    "硅酸",
    "高岭",
    "滑石",
    "石英",
    "长石",
    "重钙",
    "轻钙",
    "炭黑",
    "钛白",
    "石蜡",
    "沥青",
    "甘油",
    "乙醇",
    "丙酮",
    "甲苯",
    "二甲苯",
    "香精",
    "精油",
    "提取物",
    "原料",
    "辅料",
    "助剂",
    "添加剂",
    "催化剂",
    "固化剂",
    "增塑剂",
    "阻燃剂",
    "分散剂",
    "消泡剂",
    "流平剂",
    "偶联剂",
    "填料",
    "颜料",
    "染料",
    "色母",
    "色粉",
    "涂料",
    "油墨",
    "胶水",
    "热熔胶",
    "釉",
    "熔块",
    "坯料",
    "瓷泥",
    "陶泥",
    "浆料",
    "纤维",
    "纱线",
)

RAW_POLYMER_RE = re.compile(
    r"\b(?:PP|PE|HDPE|LDPE|LLDPE|PVC|ABS|PC|PA6|PA66|PET|PBT|POM|EVA|TPE|TPU|PMMA|PS|HIPS|EPS|EPT|FKM|EPDM)\b"
    r"|(?:\d{3,5}\s*目)|(?:\d{2}(?:\.\d+)?%\s*(?:含量|纯度))",
    re.IGNORECASE,
)


def infer_default_target_unit(product_text: str) -> str:
    """Infer '元/kg' for bulk raw materials/chemicals/powders and '元/件' for finished goods."""
    txt = (product_text or "").strip()
    if any(kw in txt for kw in RAW_MATERIAL_KEYWORDS) or RAW_POLYMER_RE.search(txt):
        return "元/kg"
    return "元/件"


def try_fast_single_product_plan(
    user_request: str,
    enabled_channels: list[str],
) -> list[dict[str, Any]] | None:
    """Zero-LLM millisecond task decomposition for straightforward single-product requests on slower local GPUs."""
    clean = URL_REGEX.sub("", user_request or "").strip()
    if not clean or len(clean) > 70:
        return None
    if any(sep in clean for sep in ("和", "以及", "、", "；", ";", "\n")):
        return None

    qty_val: float | None = None
    explicit_unit = ""
    m_q = FAST_QTY_RE.search(clean)
    if m_q:
        raw_n = float(m_q.group(1))
        u = m_q.group(2).lower()
        if u in ("吨", "t"):
            qty_val, explicit_unit = raw_n * 1000.0, "元/kg"
        elif u in ("千克", "公斤", "kg"):
            qty_val, explicit_unit = raw_n, "元/kg"
        elif u in ("克", "g"):
            qty_val, explicit_unit = raw_n / 1000.0, "元/kg"
        elif u == "斤":
            qty_val, explicit_unit = raw_n * 0.5, "元/kg"
        else:
            qty_val, explicit_unit = raw_n, f"元/{m_q.group(2)}"
        clean = (clean[: m_q.start()] + " " + clean[m_q.end() :]).strip()

    core = re.sub(
        r"(?:计划采购|打样采购|采购|购买|询价|查询|比价|采集|对比|批发阶梯价|起订量|起批量|现货单价|报价|价格|与|的)",
        " ",
        clean,
    )
    core = re.sub(r"[「」『』\"'，,。！？!?]+", " ", core)
    core = re.sub(r"\s+", " ", core).strip()
    if len(core) < 2:
        return None

    target_unit = explicit_unit or infer_default_target_unit(core)

    parts = core.split(maxsplit=1)
    pname = parts[0] if len(parts[0]) >= 2 else core
    tspec = parts[1] if len(parts) > 1 and pname != core else ""
    q_str = f"{pname} {tspec}".strip()

    scale = "small_wholesale"
    if qty_val is not None:
        if ("kg" in target_unit and qty_val <= 5) or ("件" in target_unit and qty_val <= 5):
            scale = "sample_retail"
        elif ("kg" in target_unit and qty_val >= 500) or ("件" in target_unit and qty_val >= 1000):
            scale = "bulk_wholesale"

    return [
        {
            "product_name": q_str[:40],
            "target_spec": tspec[:40],
            "target_unit": target_unit,
            "purchase_qty": qty_val,
            "purchase_scale": scale,
            "channel_queries": {ch: q_str for ch in enabled_channels},
        }
    ]


def _classify_direct_url_channel(url: str) -> str:
    host = (urlsplit(url).hostname or "").lower()
    if "1688.com" in host:
        return "browser_1688"
    if "taobao.com" in host or "tmall.com" in host:
        return "browser_taobao"
    if "jd.com" in host:
        return "browser_jd"
    return "direct_url"


def _normalize_scale(val: Any) -> str:
    s = str(val or "").strip().lower()
    if s in ("sample_retail", "small_wholesale", "bulk_wholesale"):
        return s
    return "small_wholesale"


def run_supervisor(
    state: HubState,
    llm: LLMClient,
    history_store: QuoteHistoryStore | None = None,
    emit: Any = None,
) -> dict[str, Any]:
    round_num = int(state.get("round_num", 0)) + 1
    user_request = state.get("user_request", "")
    explicit_items = list(state.get("explicit_items") or [])
    provider = state.get("provider", "qwen")
    enabled_channels = list(
        state.get("enabled_channels")
        or ["search_grounding", "public_b2b", "browser_jd"]
    )
    use_cache = bool(state.get("use_cache", True))
    force_refresh = bool(state.get("force_refresh", False))
    cache_ttl_hours = float(state.get("cache_ttl_hours", 12.0))
    dispatched_keys = set(state.get("dispatched_keys") or [])
    missing_products = list(state.get("missing_products") or [])
    cached_summaries: dict[str, dict[str, Any]] = dict(
        state.get("cached_summaries") or {}
    )

    sup_stream_id = f"sup_r{round_num}"
    if emit:
        emit(
            {
                "agent": "Supervisor 总指挥",
                "event": "planning",
                "stream_id": sup_stream_id,
                "detail": f"第 {round_num} 轮规划启动：正在分析商品规格、采购量级与渠道 {enabled_channels}…",
                "timestamp": now_iso(),
            }
        )

    inline_urls = URL_REGEX.findall(user_request)
    explicit_urls = list(
        dict.fromkeys([*(state.get("direct_urls") or []), *inline_urls])
    )

    if round_num == 1 and explicit_items:
        # Structured API mode (/api/v1/quote with explicit items array)
        raw_products = []
        for it in explicit_items[:6]:
            if not isinstance(it, dict) or not str(it.get("name") or "").strip():
                continue
            nm = str(it["name"]).strip()
            sp = str(it.get("spec") or "").strip()
            un = str(it.get("unit") or "元/kg").strip()
            qty = it.get("quantity")
            qty_f = float(qty) if isinstance(qty, (int, float)) and qty > 0 else None
            scale = "small_wholesale"
            if qty_f is not None:
                if ("kg" in un.lower() and qty_f <= 5) or ("件" in un and qty_f <= 5):
                    scale = "sample_retail"
                elif ("kg" in un.lower() and qty_f >= 500) or ("件" in un and qty_f >= 1000):
                    scale = "bulk_wholesale"
            q_base = f"{nm} {sp}".strip()
            raw_products.append(
                {
                    "product_name": nm,
                    "target_spec": sp,
                    "target_unit": un,
                    "purchase_qty": qty_f,
                    "purchase_scale": scale,
                    "channel_queries": {ch: q_base for ch in enabled_channels},
                }
            )
    else:
        fast_plan = (
            try_fast_single_product_plan(user_request, enabled_channels)
            if (provider == "ollama" and round_num == 1)
            else None
        )
        if fast_plan:
            raw_products = fast_plan
        else:
            plan_payload = {
                "user_request": user_request,
                "enabled_channels": enabled_channels,
                "round": round_num,
                "missing_products": missing_products,
                "previously_tried": list(dispatched_keys),
            }

            def _on_sup_chunk(_raw: str, preview: str) -> None:
                if emit:
                    emit(
                        {
                            "agent": "Supervisor 总指挥",
                            "event": "stream_progress",
                            "stream_id": sup_stream_id,
                            "detail": f"第 {round_num} 轮拆单与检索词规划 · {preview}",
                            "timestamp": now_iso(),
                        }
                    )

            raw_plan = chat_json_compat(
                llm,
                SUPERVISOR_PROMPT,
                plan_payload,
                provider=provider,
                on_chunk=_on_sup_chunk if emit else None,
            )
            raw_products = raw_plan.get("products")
            if not isinstance(raw_products, list) or not raw_products:
                clean_title = URL_REGEX.sub("", user_request).strip()[:60] or "目标采集商品"
                raw_products = [
                    {
                        "product_name": clean_title,
                        "target_spec": "",
                        "target_unit": "元/件",
                        "purchase_qty": None,
                        "purchase_scale": "small_wholesale",
                        "channel_queries": {ch: clean_title for ch in enabled_channels},
                    }
                ]

    target_products: list[dict[str, Any]] = list(state.get("target_products") or [])
    if round_num == 1:
        target_products = []
        for p in raw_products[:6]:
            if not isinstance(p, dict) or not str(p.get("product_name") or "").strip():
                continue
            qty_raw = p.get("purchase_qty")
            qty_val = (
                float(qty_raw)
                if isinstance(qty_raw, (int, float))
                and not isinstance(qty_raw, bool)
                and qty_raw > 0
                else None
            )
            target_products.append(
                {
                    "product_name": str(p["product_name"]).strip(),
                    "target_spec": str(p.get("target_spec") or "").strip(),
                    "target_unit": str(p.get("target_unit") or "元/件").strip(),
                    "purchase_qty": qty_val,
                    "purchase_scale": _normalize_scale(p.get("purchase_scale")),
                }
            )

    logs_out: list[dict[str, Any]] = []
    subtasks: list[dict[str, Any]] = []

    for prod in raw_products[:6]:
        if not isinstance(prod, dict):
            continue
        pname = str(prod.get("product_name") or "").strip()
        if not pname:
            continue
        if round_num > 1 and missing_products and pname not in missing_products:
            continue

        tspec = str(prod.get("target_spec") or "").strip()
        tunit = str(prod.get("target_unit") or "元/件").strip()
        qty_raw = prod.get("purchase_qty")
        qty_val = (
            float(qty_raw)
            if isinstance(qty_raw, (int, float))
            and not isinstance(qty_raw, bool)
            and qty_raw > 0
            else None
        )
        pscale = _normalize_scale(prod.get("purchase_scale"))

        # Check SQLite TTL cache on round 1 unless force_refresh or explicit URLs given
        if (
            round_num == 1
            and use_cache
            and not force_refresh
            and not explicit_urls
            and history_store is not None
        ):
            cached = history_store.get_cached_summary(
                pname, tunit, pscale, ttl_hours=cache_ttl_hours
            )
            if cached and cached.get("offer_count", 0) > 0:
                cached_summaries[pname] = cached
                hit_log = {
                    "timestamp": now_iso(),
                    "agent": "Supervisor 总指挥",
                    "event": "cache_hit",
                    "detail": f"⚡ 「{pname}」命中本地 SQLite 有效报价缓存（{cached['offer_count']} 条，采集于 {cached.get('cached_at', '')[:19]}），跳过重复抓取",
                }
                logs_out.append(hit_log)
                if emit:
                    emit(hit_log)
                continue

        ch_queries = prod.get("channel_queries") or {}
        for ch in enabled_channels:
            if ch not in CHANNEL_NAMES:
                continue
            # Volume-aware channel routing: skip retail-only search if bulk wholesale has B2B channels, or tailor query
            query = str(
                (ch_queries.get(ch) if isinstance(ch_queries, dict) else "") or pname
            ).strip()
            if pscale == "bulk_wholesale" and ch == "browser_1688" and "批发" not in query:
                query = f"{query}".strip()
            dedup_key = f"{pname}::{ch}::{query.lower()}"
            if dedup_key in dispatched_keys:
                if round_num > 1:
                    suffix = "样品 散装" if pscale == "sample_retail" else "现货 批发"
                    query = f"{pname} {suffix}"
                    dedup_key = f"{pname}::{ch}::{query.lower()}"
                if dedup_key in dispatched_keys:
                    continue
            dispatched_keys.add(dedup_key)
            task = SubTask(
                task_id=f"t_{round_num}_{uuid.uuid4().hex[:6]}",
                product_name=pname,
                target_spec=tspec,
                target_unit=tunit,
                purchase_qty=qty_val,
                purchase_scale=pscale,  # type: ignore[arg-type]
                channel=ch,  # type: ignore[arg-type]
                search_query=query,
            )
            subtasks.append(task.model_dump())

    if round_num == 1 and explicit_urls:
        primary_prod = (
            target_products[0]
            if target_products
            else {
                "product_name": "指定链接商品",
                "target_spec": "",
                "target_unit": "元/件",
                "purchase_qty": None,
                "purchase_scale": "small_wholesale",
            }
        )
        for u in explicit_urls[:6]:
            ch = _classify_direct_url_channel(u)
            dedup_key = f"url::{u}"
            if dedup_key in dispatched_keys:
                continue
            dispatched_keys.add(dedup_key)
            task = SubTask(
                task_id=f"t_url_{uuid.uuid4().hex[:6]}",
                product_name=primary_prod["product_name"],
                target_spec=primary_prod["target_spec"],
                target_unit=primary_prod["target_unit"],
                purchase_qty=primary_prod.get("purchase_qty"),
                purchase_scale=primary_prod.get("purchase_scale", "small_wholesale"),  # type: ignore[arg-type]
                channel=ch,  # type: ignore[arg-type]
                search_query=primary_prod["product_name"],
                target_url=u,
            )
            subtasks.append(task.model_dump())

    summary_msg = (
        f"第 {round_num} 轮派单完成：生成 {len(subtasks)} 个并行采集任务"
        + (
            " -> "
            + "、".join(
                f"[{CHANNEL_NAMES.get(t['channel'], t['channel'])}] {t['product_name']}(量级:{t['purchase_scale']})"
                for t in subtasks
            )
            if subtasks
            else "（全部目标商品均已由本地有效缓存满足）"
        )
    )
    log_entry = {
        "timestamp": now_iso(),
        "agent": "Supervisor 总指挥",
        "event": "dispatched",
        "stream_id": sup_stream_id,
        "detail": summary_msg,
    }
    logs_out.append(log_entry)
    if emit:
        emit(log_entry)

    return {
        "round_num": round_num,
        "target_products": target_products,
        "cached_summaries": cached_summaries,
        "subtasks": subtasks,
        "dispatched_keys": sorted(dispatched_keys),
        "needs_retry": False,
        "agent_logs": logs_out,
    }
