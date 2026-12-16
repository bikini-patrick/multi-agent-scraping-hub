"""Pydantic data contracts and LangGraph shared state definitions (v2 with SKU details, volume routing & cache)."""

from __future__ import annotations

import operator
import unicodedata
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, Field

ChannelType = Literal[
    "search_grounding",
    "public_b2b",
    "browser_1688",
    "browser_taobao",
    "browser_jd",
    "direct_url",
]

PurchaseScale = Literal["sample_retail", "small_wholesale", "bulk_wholesale"]

CHANNEL_NAMES: dict[str, str] = {
    "search_grounding": "联网广域检索智能体",
    "public_b2b": "公开行情页采集智能体",
    "browser_1688": "1688 浏览器采集智能体",
    "browser_taobao": "淘宝浏览器采集智能体",
    "browser_jd": "京东浏览器采集智能体",
    "direct_url": "自主探索网页智能体",
}


def now_iso() -> str:
    return datetime.now(UTC).astimezone().isoformat(timespec="seconds")


def norm_product_key(name: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(name or "")).casefold().split())


class PriceTier(BaseModel):
    """Quantity-break price tier extracted from a product detail page."""

    min_qty: float
    max_qty: float | None = None
    price_cny: float
    unit: str = ""


class SkuVariant(BaseModel):
    """Individual SKU option extracted from a product detail page."""

    name: str
    price_cny: float | None = None
    stock_text: str = ""


class SubTask(BaseModel):
    """A single scraping assignment dispatched by the Supervisor to a Worker Agent."""

    task_id: str
    product_name: str = Field(description="标准化商品或原料名称")
    target_spec: str = Field(default="", description="期望的规格、型号、牌号或纯度约束")
    target_unit: str = Field(default="元/件", description="统一核算目标单位，如 元/kg 或 元/件")
    purchase_qty: float | None = Field(default=None, description="目标采购数量（按 target_unit 对应量纲）")
    purchase_scale: PurchaseScale = Field(default="small_wholesale")
    channel: ChannelType
    search_query: str = Field(description="针对该渠道与采购量级优化的检索关键词")
    target_url: str = Field(default="", description="若用户指定了具体网址（含陌生站首页）则填入")
    max_items: int = Field(default=5, ge=1, le=15)


class RawProductOffer(BaseModel):
    """Raw or detail-enriched product offer collected by Worker / Detail Inspector Agents."""

    task_id: str
    product_name: str
    channel: str
    platform_label: str
    title: str
    price_text: str = ""
    price_cny: float | None = None
    unit: str = ""
    spec: str = ""
    moq: str = ""
    moq_num: float | None = None
    net_weight_kg: float | None = None
    stock_text: str = ""
    shop_name: str = ""
    url: str = ""
    extraction_method: Literal["hybrid_dom", "llm_dom", "web_search", "detail_enriched", "cache"] = "llm_dom"
    detail_enriched: bool = False
    price_tiers: list[PriceTier] = Field(default_factory=list)
    sku_variants: list[SkuVariant] = Field(default_factory=list)
    attributes: dict[str, str] = Field(default_factory=dict)
    raw_snippet: str = ""


class VerifiedOffer(BaseModel):
    """Cleaned, unit-normalized, MOQ/tier-matched offer output by the Verifier Agent."""

    product_name: str
    platform_label: str
    title: str
    spec: str = ""
    raw_price: str = ""
    unit_price: float
    unit: str
    moq: str = ""
    moq_compatible: bool = True
    tier_applied: str = ""
    detail_enriched: bool = False
    extraction_method: str = ""
    shop_name: str = ""
    url: str = ""
    confidence: Literal["high", "medium", "low"] = "medium"
    reason: str = ""


class PriceTrendInfo(BaseModel):
    """Historical price trend comparison from local SQLite history."""

    previous_mean: float | None = None
    previous_at: str = ""
    delta_pct: float | None = None
    history_points: int = 0


class ProductSummary(BaseModel):
    """Aggregated multi-channel comparison report for a single target product."""

    product_name: str
    target_unit: str
    purchase_qty: float | None = None
    purchase_scale: str = "small_wholesale"
    from_cache: bool = False
    cached_at: str = ""
    offer_count: int = 0
    detail_inspected_count: int = 0
    min_price: float | None = None
    median_price: float | None = None
    mean_price: float | None = None
    max_price: float | None = None
    outliers_removed: int = 0
    trend: PriceTrendInfo | None = None
    offers: list[VerifiedOffer] = Field(default_factory=list)
    notes: str = ""


class HubState(TypedDict, total=False):
    """LangGraph state shared across Supervisor, Workers, Detail Inspector, and Verifier."""

    user_request: str
    explicit_items: list[dict[str, Any]]
    provider: str
    enabled_channels: list[str]
    direct_urls: list[str]
    headless: bool
    deep_detail: bool
    max_details_per_product: int
    use_cache: bool
    force_refresh: bool
    cache_ttl_hours: float
    round_num: int
    max_rounds: int
    target_products: list[dict[str, Any]]
    cached_summaries: dict[str, dict[str, Any]]
    subtasks: list[dict[str, Any]]
    dispatched_keys: list[str]
    inspected_urls: list[str]
    raw_offers: Annotated[list[dict[str, Any]], operator.add]
    detail_offers: Annotated[list[dict[str, Any]], operator.add]
    worker_errors: Annotated[list[dict[str, Any]], operator.add]
    agent_logs: Annotated[list[dict[str, Any]], operator.add]
    missing_products: list[str]
    needs_retry: bool
    summaries: list[dict[str, Any]]
    final_markdown: str
