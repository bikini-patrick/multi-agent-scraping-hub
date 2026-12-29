"""4-Stage LangGraph Multi-Agent Workflow: Supervisor -> Parallel Workers -> Parallel Detail Inspector -> Verifier."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from agents.supervisor import run_supervisor
from agents.verifier import run_verifier
from agents.worker_browser import run_browser_worker
from agents.worker_detail import inspect_offer_detail, select_detail_candidates
from agents.worker_public import run_public_worker
from agents.worker_search import run_search_worker
from llm_client import LLMClient
from schemas import CHANNEL_NAMES, HubState, SubTask, now_iso
from storage_hub import QuoteHistoryStore
from tools.browser_pool import (
    BrowserPool,
    HumanGateHandler,
    find_local_chromium_binary,
    get_shared_browser_pool,
)

EventEmitter = Callable[[dict[str, Any]], None]


@dataclass
class HubRuntime:
    """Runtime dependencies shared across graph nodes for a scraping session."""

    llm: LLMClient
    browser_pool: BrowserPool | None = None
    history_store: QuoteHistoryStore | None = None
    human_gate_handler: HumanGateHandler | None = None
    emit: EventEmitter | None = None
    cancel_check: Callable[[], bool] | None = None


def build_scraping_graph(runtime: HubRuntime):
    """Compile the 4-stage LangGraph StateGraph with parallel list & detail fan-out."""

    def is_cancelled() -> bool:
        return bool(runtime.cancel_check and runtime.cancel_check())

    def supervisor_node(state: HubState) -> dict[str, Any]:
        if is_cancelled():
            return {"subtasks": [], "needs_retry": False}
        return run_supervisor(
            state,
            runtime.llm,
            history_store=runtime.history_store,
            emit=runtime.emit,
        )

    def dispatch_to_workers(state: HubState) -> list[Send] | str:
        subtasks = state.get("subtasks") or []
        if not subtasks or is_cancelled():
            return "verifier"
        provider = state.get("provider", "qwen")
        return [
            Send("worker", {"subtask": task, "provider": provider})
            for task in subtasks
        ]

    def worker_node(payload: dict[str, Any]) -> dict[str, Any]:
        task = SubTask.model_validate(payload["subtask"])
        provider = payload.get("provider", "qwen")
        agent_name = CHANNEL_NAMES.get(task.channel, task.channel)

        if is_cancelled():
            return {"raw_offers": [], "worker_errors": [], "agent_logs": []}

        w_stream_id = f"wrk_{task.task_id}"
        start_log = {
            "timestamp": now_iso(),
            "agent": agent_name,
            "event": "worker_start",
            "stream_id": w_stream_id,
            "detail": f"开始采集「{task.product_name}」| 检索词: {task.search_query}"
            + (f" | URL: {task.target_url}" if task.target_url else ""),
        }
        if runtime.emit:
            runtime.emit(start_log)

        def _worker_progress(msg: str) -> None:
            if runtime.emit and not is_cancelled():
                runtime.emit(
                    {
                        "timestamp": now_iso(),
                        "agent": agent_name,
                        "event": "stream_progress",
                        "stream_id": w_stream_id,
                        "detail": f"「{task.product_name}」{msg}",
                    }
                )

        offers: list[dict[str, Any]] = []
        err_msg = ""
        try:
            if task.channel == "search_grounding":
                offers, err_msg = run_search_worker(
                    task,
                    runtime.llm,
                    provider=provider,
                    on_progress=_worker_progress,
                )
            elif task.channel == "public_b2b" or (
                task.channel == "direct_url" and runtime.browser_pool is None
            ):
                offers, err_msg = run_public_worker(
                    task,
                    runtime.llm,
                    provider=provider,
                    on_progress=_worker_progress,
                )
            elif task.channel == "direct_url":
                # Try fast static fetch first; if 0 offers, run Autonomous Site Explorer in live browser
                offers, err_msg = run_public_worker(
                    task,
                    runtime.llm,
                    provider=provider,
                    on_progress=_worker_progress,
                )
                if not offers and runtime.browser_pool is not None:
                    offers, err_msg = run_browser_worker(
                        task,
                        runtime.llm,
                        runtime.browser_pool,
                        provider=provider,
                        gate_handler=runtime.human_gate_handler,
                        on_progress=_worker_progress,
                    )
            else:
                offers, err_msg = run_browser_worker(
                    task,
                    runtime.llm,
                    runtime.browser_pool,
                    provider=provider,
                    gate_handler=runtime.human_gate_handler,
                    on_progress=_worker_progress,
                )
        except Exception as exc:
            err_msg = f"执行异常: {exc}"

        errors_out: list[dict[str, Any]] = []
        if err_msg:
            errors_out.append(
                {
                    "task_id": task.task_id,
                    "product_name": task.product_name,
                    "channel": task.channel,
                    "channel_name": agent_name,
                    "error": err_msg,
                }
            )

        hybrid_cnt = sum(1 for o in offers if o.get("extraction_method") == "hybrid_dom")
        mode_hint = f"（DOM原生极速解析 {hybrid_cnt} 条）" if hybrid_cnt else ""
        finish_detail = (
            f"「{task.product_name}」列表采集结束：提取到 {len(offers)} 条候选{mode_hint}"
            + (f"（提示：{err_msg}）" if err_msg else "")
        )
        end_log = {
            "timestamp": now_iso(),
            "agent": agent_name,
            "event": "worker_done" if offers else "worker_empty",
            "stream_id": w_stream_id,
            "detail": finish_detail,
        }
        if runtime.emit:
            runtime.emit(end_log)

        return {
            "raw_offers": offers,
            "worker_errors": errors_out,
            "agent_logs": [start_log, end_log],
        }

    def detail_plan_node(state: HubState) -> dict[str, Any]:
        """Identify top candidate URLs requiring Stage-2 SKU/tier detail page inspection."""
        if (
            is_cancelled()
            or not state.get("deep_detail", True)
            or runtime.browser_pool is None
        ):
            return {"_detail_targets": []}  # type: ignore[typeddict-unknown-key]

        already = set(state.get("inspected_urls") or [])
        candidates = select_detail_candidates(
            list(state.get("raw_offers") or []),
            already_inspected=already,
            max_per_product=int(state.get("max_details_per_product", 2)),
            enabled_channels=list(state.get("enabled_channels") or []),
        )
        new_urls = sorted(
            already | {str(c.get("url") or "") for c in candidates if c.get("url")}
        )
        if candidates and runtime.emit:
            runtime.emit(
                {
                    "timestamp": now_iso(),
                    "agent": "Inspector 详情深采智能体",
                    "event": "detail_plan",
                    "detail": f"已筛选出 {len(candidates)} 个高匹配候选商品，准备点进详情页深采 SKU、净重与阶梯价…",
                }
            )
        return {"inspected_urls": new_urls}

    def dispatch_to_detail_inspectors(state: HubState) -> list[Send] | str:
        if (
            is_cancelled()
            or not state.get("deep_detail", True)
            or runtime.browser_pool is None
        ):
            return "verifier"

        # Determine newly added candidates that do not have detail_offers yet
        done_urls = {
            str(d.get("url") or "") for d in (state.get("detail_offers") or [])
        }
        candidates = select_detail_candidates(
            list(state.get("raw_offers") or []),
            already_inspected=done_urls,
            max_per_product=int(state.get("max_details_per_product", 2)),
            enabled_channels=list(state.get("enabled_channels") or []),
        )
        if not candidates:
            return "verifier"

        prod_meta = {
            p["product_name"]: p for p in (state.get("target_products") or [])
        }
        provider = state.get("provider", "qwen")
        sends: list[Send] = []
        for cand in candidates:
            meta = prod_meta.get(cand.get("product_name", ""), {})
            sends.append(
                Send(
                    "detail_inspector",
                    {
                        "offer": cand,
                        "target_spec": meta.get("target_spec", ""),
                        "target_unit": meta.get("target_unit", "元/件"),
                        "purchase_qty": meta.get("purchase_qty"),
                        "provider": provider,
                    },
                )
            )
        return sends

    def detail_inspector_node(payload: dict[str, Any]) -> dict[str, Any]:
        if is_cancelled():
            return {"detail_offers": [], "agent_logs": []}
        offer = payload["offer"]
        short_title = str(offer.get("title") or offer.get("product_name") or "")[:20]
        det_stream_id = f"det_{abs(hash(str(offer.get('url', '')))) & 0xFFFFFF:06x}"

        if runtime.emit:
            runtime.emit(
                {
                    "timestamp": now_iso(),
                    "agent": "Inspector 详情深采智能体",
                    "event": "detail_start",
                    "stream_id": det_stream_id,
                    "detail": f"准备深采详情「{short_title}」…",
                }
            )

        def _det_progress(msg: str) -> None:
            if runtime.emit and not is_cancelled():
                runtime.emit(
                    {
                        "timestamp": now_iso(),
                        "agent": "Inspector 详情深采智能体",
                        "event": "stream_progress",
                        "stream_id": det_stream_id,
                        "detail": f"「{short_title}」{msg}",
                    }
                )

        enriched, err = inspect_offer_detail(
            offer,
            target_spec=payload.get("target_spec", ""),
            target_unit=payload.get("target_unit", "元/件"),
            purchase_qty=payload.get("purchase_qty"),
            llm=runtime.llm,
            browser_pool=runtime.browser_pool,
            provider=payload.get("provider", "qwen"),
            gate_handler=runtime.human_gate_handler,
            on_progress=_det_progress,
        )
        if enriched:
            tier_cnt = len(enriched.get("price_tiers") or [])
            wt = enriched.get("net_weight_kg")
            log_item = {
                "timestamp": now_iso(),
                "agent": "Inspector 详情深采智能体",
                "event": "detail_done",
                "stream_id": det_stream_id,
                "detail": f"🔍 深采完成「{enriched['title'][:26]}」-> {enriched.get('price_text', '')}"
                + (f" | 净重: {wt}kg" if wt else "")
                + (f" | 阶梯价: {tier_cnt}档" if tier_cnt else ""),
            }
            if runtime.emit:
                runtime.emit(log_item)
            return {"detail_offers": [enriched], "agent_logs": [log_item]}

        log_skip = {
            "timestamp": now_iso(),
            "agent": "Inspector 详情深采智能体",
            "event": "detail_skip",
            "stream_id": det_stream_id,
            "detail": f"详情页深采跳过「{str(offer.get('title', ''))[:22]}」：{err}",
        }
        if runtime.emit:
            runtime.emit(log_skip)
        return {"detail_offers": [], "agent_logs": [log_skip]}

    def verifier_node(state: HubState) -> dict[str, Any]:
        if is_cancelled():
            return {"needs_retry": False}
        return run_verifier(
            state,
            runtime.llm,
            history_store=runtime.history_store,
            emit=runtime.emit,
        )

    def should_retry_edge(state: HubState) -> Literal["supervisor", "__end__"]:
        if is_cancelled():
            return END
        if state.get("needs_retry") and int(state.get("round_num", 1)) < int(
            state.get("max_rounds", 2)
        ):
            return "supervisor"
        return END

    builder = StateGraph(HubState)
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("worker", worker_node)
    builder.add_node("detail_plan", detail_plan_node)
    builder.add_node("detail_inspector", detail_inspector_node)
    builder.add_node("verifier", verifier_node)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        dispatch_to_workers,
        ["worker", "verifier"],
    )
    builder.add_edge("worker", "detail_plan")
    builder.add_conditional_edges(
        "detail_plan",
        dispatch_to_detail_inspectors,
        ["detail_inspector", "verifier"],
    )
    builder.add_edge("detail_inspector", "verifier")
    builder.add_conditional_edges(
        "verifier",
        should_retry_edge,
        {"supervisor": "supervisor", END: END},
    )
    return builder.compile()


def execute_multi_agent_task(
    user_request: str,
    *,
    explicit_items: list[dict[str, Any]] | None = None,
    provider: str = "qwen",
    enabled_channels: list[str] | None = None,
    direct_urls: list[str] | None = None,
    headless: bool = False,
    deep_detail: bool = True,
    max_details_per_product: int = 2,
    use_cache: bool = True,
    force_refresh: bool = False,
    cache_ttl_hours: float = 12.0,
    persistent_browser: bool = True,
    max_rounds: int = 2,
    llm: LLMClient | None = None,
    history_store: QuoteHistoryStore | None = None,
    human_gate_handler: Any = None,
    emit: EventEmitter | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run the 4-stage multi-agent scraping pipeline with persistent browser reuse & SQLite cache."""
    channels = enabled_channels or ["search_grounding", "public_b2b", "browser_jd"]
    # Only launch browser pool when user actually selected at least one browser/direct_url channel or direct URLs!
    needs_browser = (
        any(ch.startswith("browser_") or ch == "direct_url" for ch in channels)
        or bool(direct_urls)
    )

    llm_client = llm or LLMClient()
    store = history_store or QuoteHistoryStore()

    browser_pool: BrowserPool | None = None
    owns_temp_pool = False
    if needs_browser:
        if persistent_browser:
            browser_pool = get_shared_browser_pool(headless=headless)
        else:
            browser_pool = BrowserPool(
                headless=headless,
                human_gate_handler=human_gate_handler,
                persistent=False,
            )
            owns_temp_pool = True

    runtime = HubRuntime(
        llm=llm_client,
        browser_pool=browser_pool,
        history_store=store,
        human_gate_handler=human_gate_handler,
        emit=emit,
        cancel_check=cancel_check,
    )
    graph = build_scraping_graph(runtime)
    initial_state: HubState = {
        "user_request": user_request,
        "explicit_items": explicit_items or [],
        "provider": provider,
        "enabled_channels": channels,
        "direct_urls": direct_urls or [],
        "headless": headless,
        "deep_detail": deep_detail,
        "max_details_per_product": max_details_per_product,
        "use_cache": use_cache,
        "force_refresh": force_refresh,
        "cache_ttl_hours": cache_ttl_hours,
        "round_num": 0,
        "max_rounds": max_rounds,
        "cached_summaries": {},
        "inspected_urls": [],
        "raw_offers": [],
        "detail_offers": [],
        "worker_errors": [],
        "agent_logs": [],
    }
    try:
        return dict(graph.invoke(initial_state))
    finally:
        if owns_temp_pool and browser_pool is not None:
            browser_pool.close(force=True)
