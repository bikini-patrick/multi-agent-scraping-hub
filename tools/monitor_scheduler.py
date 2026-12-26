"""Background autonomous scheduler for Watchlist price patrolling and anomaly Webhook alerts."""

from __future__ import annotations

import json
import logging
import re
import threading
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

from config import PROVIDERS, HubKeyStore
from graph import execute_multi_agent_task
from llm_client import LLMClient, probe_ollama_server
from schemas import CHANNEL_NAMES, now_iso
from storage_hub import QuoteHistoryStore
from tools.webhook_notifier import (
    PLATFORM_LABELS,
    detect_webhook_platform,
    mask_webhook_url,
    send_webhook_notification,
)

log = logging.getLogger(__name__)

TIME_HHMM_RE = re.compile(r"^([01]?\d|2[0-3]):([0-5]\d)$")

DEFAULT_MONITOR_CONFIG: dict[str, Any] = {
    "enabled": False,
    "scheduleMode": "daily",          # "daily" | "interval"
    "dailyTime": "09:00",             # HH:MM local wall-clock time
    "intervalHours": 12.0,            # 0.5 .. 168.0
    "provider": "auto",               # "auto" | "qwen" | "ollama" | "deepseek"
    "channels": ["search_grounding", "public_b2b"],
    "deepDetail": True,
    "dropThresholdPct": 5.0,          # Alert when delta_pct <= -5.0%
    "riseThresholdPct": 8.0,          # Alert when delta_pct >= +8.0%
    "notifyMode": "anomaly_only",     # "anomaly_only" | "always_digest"
    "webhookPlatform": "auto",        # "auto" | "wecom" | "dingtalk" | "feishu" | "custom"
    "lastScheduledSlot": "",          # Prevents duplicate daily runs on the same calendar day
    "lastScheduledAt": "",            # Timestamp of last scheduled trigger
}


def normalize_monitor_config(
    raw: dict[str, Any],
    existing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and merge user-supplied monitor configuration."""
    base = dict(DEFAULT_MONITOR_CONFIG)
    if existing:
        base.update({k: v for k, v in existing.items() if k in DEFAULT_MONITOR_CONFIG})

    if "enabled" in raw:
        base["enabled"] = bool(raw["enabled"])

    sm = str(raw.get("scheduleMode", base["scheduleMode"])).strip().lower()
    base["scheduleMode"] = sm if sm in ("daily", "interval") else "daily"

    dt_raw = str(raw.get("dailyTime", base["dailyTime"])).strip()
    m_tm = TIME_HHMM_RE.match(dt_raw)
    if m_tm:
        base["dailyTime"] = f"{int(m_tm.group(1)):02d}:{int(m_tm.group(2)):02d}"

    if "intervalHours" in raw and raw["intervalHours"] is not None:
        try:
            ih = float(raw["intervalHours"])
            base["intervalHours"] = round(max(0.5, min(ih, 168.0)), 2)
        except (TypeError, ValueError):
            pass

    prov = str(raw.get("provider", base["provider"])).strip().lower()
    base["provider"] = prov if prov in ("auto", *PROVIDERS.keys()) else "auto"

    if isinstance(raw.get("channels"), list):
        chs = [str(c) for c in raw["channels"] if str(c) in CHANNEL_NAMES]
        if chs:
            base["channels"] = chs

    if "deepDetail" in raw:
        base["deepDetail"] = bool(raw["deepDetail"])

    for key, default_v in (("dropThresholdPct", 5.0), ("riseThresholdPct", 8.0)):
        if key in raw and raw[key] is not None:
            try:
                val = abs(float(raw[key]))
                base[key] = round(max(0.5, min(val, 100.0)), 2)
            except (TypeError, ValueError):
                base[key] = default_v

    nm = str(raw.get("notifyMode", base["notifyMode"])).strip().lower()
    base["notifyMode"] = nm if nm in ("anomaly_only", "always_digest") else "anomaly_only"

    wp = str(raw.get("webhookPlatform", base["webhookPlatform"])).strip().lower()
    base["webhookPlatform"] = (
        wp if wp in ("auto", "wecom", "dingtalk", "feishu", "custom") else "auto"
    )

    if "lastScheduledSlot" in raw and isinstance(raw["lastScheduledSlot"], str):
        base["lastScheduledSlot"] = raw["lastScheduledSlot"]
    if "lastScheduledAt" in raw and isinstance(raw["lastScheduledAt"], str):
        base["lastScheduledAt"] = raw["lastScheduledAt"]

    return base


def compute_next_run_time(
    config: dict[str, Any],
    *,
    now_dt: datetime | None = None,
) -> datetime | None:
    """Calculate the next scheduled execution timestamp in local timezone."""
    if not config.get("enabled"):
        return None

    now_local = (now_dt or datetime.now().astimezone()).astimezone()
    mode = config.get("scheduleMode", "daily")

    if mode == "daily":
        hh, mm = (int(x) for x in str(config.get("dailyTime") or "09:00").split(":"))
        today_target = now_local.replace(hour=hh, minute=mm, second=0, microsecond=0)
        today_slot = f"{now_local.strftime('%Y-%m-%d')}@{hh:02d}:{mm:02d}"
        if config.get("lastScheduledSlot") == today_slot:
            return today_target + timedelta(days=1)
        # Allow a 2-hour catch-up window if server was already scheduled for today's time
        if now_local <= today_target + timedelta(hours=2):
            return today_target
        return today_target + timedelta(days=1)

    # Interval mode (every N hours)
    hours = max(0.5, float(config.get("intervalHours") or 12.0))
    last_iso = str(config.get("lastScheduledAt") or "").strip()
    if last_iso:
        try:
            last_dt = datetime.fromisoformat(last_iso).astimezone()
            return last_dt + timedelta(hours=hours)
        except ValueError:
            pass
    return now_local + timedelta(hours=hours)


def evaluate_item_anomalies(
    watch_item: dict[str, Any],
    summary: dict[str, Any],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Compare freshly patrolled summary against thresholds & item target price."""
    offer_cnt = int(summary.get("offer_count") or 0)
    if offer_cnt <= 0:
        return []

    pname = str(watch_item.get("productName") or summary.get("product_name") or "")
    tunit = str(summary.get("target_unit") or watch_item.get("targetUnit") or "元/kg")
    mean_p = summary.get("mean_price")
    min_p = summary.get("min_price")
    trend = summary.get("trend") or {}
    delta_pct = trend.get("delta_pct")
    prev_mean = trend.get("previous_mean")

    offers = summary.get("offers") or []
    best = offers[0] if offers and isinstance(offers[0], dict) else {}
    best_url = str(best.get("url") or "")
    best_shop = str(best.get("shop_name") or best.get("platform_label") or "")

    drop_th = abs(float(config.get("dropThresholdPct") or 5.0))
    rise_th = abs(float(config.get("riseThresholdPct") or 8.0))
    alert_below = watch_item.get("alertBelowPrice")

    anomalies: list[dict[str, Any]] = []

    if (
        isinstance(delta_pct, (int, float))
        and isinstance(prev_mean, (int, float))
        and prev_mean > 0
    ):
        if float(delta_pct) <= -drop_th:
            anomalies.append(
                {
                    "type": "drop",
                    "label": f"大幅降价 {float(delta_pct):.1f}%（抄底信号）",
                    "productName": pname,
                    "unit": tunit,
                    "minPrice": min_p,
                    "meanPrice": mean_p,
                    "previousMean": prev_mean,
                    "deltaPct": float(delta_pct),
                    "shopName": best_shop,
                    "url": best_url,
                }
            )
        elif float(delta_pct) >= rise_th:
            anomalies.append(
                {
                    "type": "rise",
                    "label": f"异常涨价 +{float(delta_pct):.1f}%（成本预警）",
                    "productName": pname,
                    "unit": tunit,
                    "minPrice": min_p,
                    "meanPrice": mean_p,
                    "previousMean": prev_mean,
                    "deltaPct": float(delta_pct),
                    "shopName": best_shop,
                    "url": best_url,
                }
            )

    if (
        isinstance(alert_below, (int, float))
        and alert_below > 0
        and isinstance(min_p, (int, float))
        and float(min_p) <= float(alert_below)
    ):
        anomalies.append(
            {
                "type": "target_hit",
                "label": f"跌破目标抄底价 (最低 ¥{float(min_p):.2f} ≤ 目标 ¥{float(alert_below):.2f})",
                "productName": pname,
                "unit": tunit,
                "minPrice": min_p,
                "meanPrice": mean_p,
                "previousMean": prev_mean,
                "deltaPct": delta_pct,
                "targetPrice": float(alert_below),
                "shopName": best_shop,
                "url": best_url,
            }
        )

    return anomalies


def build_patrol_markdown_report(
    summaries: list[dict[str, Any]],
    anomalies: list[dict[str, Any]],
    *,
    trigger_type: str = "scheduled",
) -> tuple[str, str, str]:
    """Build `(title, markdown_body, severity)` for Webhook push and SQLite audit log."""
    mode_tag = "定时巡检" if trigger_type == "scheduled" else "手动巡检"
    ts_short = now_iso()[:16].replace("T", " ")

    has_rise = any(a["type"] == "rise" for a in anomalies)
    has_drop = any(a["type"] in ("drop", "target_hit") for a in anomalies)
    severity = "rise" if has_rise else ("drop" if has_drop else "normal")

    if anomalies:
        title = f"[行情盯盘预警] 发现 {len(anomalies)} 项价格异动 ({ts_short})"
    else:
        title = f"[行情盯盘日报] {len(summaries)} 项重点原料行情平稳 ({ts_short})"

    lines: list[str] = [
        f"> **{mode_tag}时间**：{ts_short} | **巡检品种**：{len(summaries)} 项 | **触发异动**：{len(anomalies)} 项",
        "",
    ]

    if anomalies:
        lines.append("#### 🔔 重点价格异动明细")
        for a in anomalies:
            icon = "📈" if a["type"] == "rise" else ("🎯" if a["type"] == "target_hit" else "📉")
            p_txt = (
                f"当前均价 **¥{float(a['meanPrice']):.2f}** / 最低 **¥{float(a['minPrice']):.2f}** ({a['unit']})"
                if a.get("meanPrice") is not None and a.get("minPrice") is not None
                else ""
            )
            prev_txt = (
                f"（上期 ¥{float(a['previousMean']):.2f}）"
                if a.get("previousMean") is not None
                else ""
            )
            link_txt = f" [查看货源]({a['url']})" if a.get("url") else ""
            shop_txt = f" · {a['shopName']}" if a.get("shopName") else ""
            lines.append(
                f"- {icon} **{a['productName']}**：{a['label']} — {p_txt}{prev_txt}{shop_txt}{link_txt}"
            )
        lines.append("")

    lines.append("#### 📊 全量盯盘行情汇总")
    for s in summaries:
        pname = s.get("product_name", "")
        tunit = s.get("target_unit", "元/kg")
        cnt = int(s.get("offer_count") or 0)
        if cnt <= 0:
            lines.append(f"- **{pname}** ({tunit})：本次暂未获取到有效报价")
            continue
        tr = s.get("trend") or {}
        dp = tr.get("delta_pct")
        delta_s = f"（{float(dp):+.1f}%）" if isinstance(dp, (int, float)) and dp != 0 else "（持平）"
        best = (s.get("offers") or [{}])[0]
        u_link = f" [来源]({best['url']})" if isinstance(best, dict) and best.get("url") else ""
        lines.append(
            f"- **{pname}**：最低 **¥{float(s['min_price']):.2f}** | 均价 **¥{float(s['mean_price']):.2f}** ({tunit}) {delta_s} · {cnt}条样本{u_link}"
        )

    return title, "\n".join(lines), severity


class WatchlistMonitorScheduler:
    """Thread-safe daemon patrolling Watchlist items on schedule and pushing Webhook alerts."""

    def __init__(
        self,
        key_store: HubKeyStore,
        history_store: QuoteHistoryStore,
        *,
        port_getter: Callable[[], int] | None = None,
        task_runner: Callable[..., dict[str, Any]] | None = None,
        poll_seconds: float = 15.0,
    ) -> None:
        self.key_store = key_store
        self.history_store = history_store
        self.port_getter = port_getter
        self.task_runner = task_runner or execute_multi_agent_task
        self.poll_seconds = poll_seconds

        self._state_lock = threading.RLock()
        self._run_lock = threading.Lock()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._running = False
        self._current_item = ""
        self._done_count = 0
        self._total_count = 0

    def get_config(self) -> dict[str, Any]:
        prefs = self.key_store.get_prefs()
        raw_str = prefs.get("monitor_config_json", "")
        parsed: dict[str, Any] = {}
        if raw_str:
            try:
                obj = json.loads(raw_str)
                if isinstance(obj, dict):
                    parsed = obj
            except json.JSONDecodeError:
                pass
        return normalize_monitor_config(parsed)

    def save_config(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._state_lock:
            existing = self.get_config()
            updated = normalize_monitor_config(payload, existing=existing)

            # When enabling or changing dailyTime AFTER today's time has already passed,
            # mark today's slot as settled so it schedules cleanly for tomorrow's HH:MM
            # instead of firing unexpectedly right upon clicking "Save".
            now_local = datetime.now().astimezone()
            if updated["enabled"]:
                if updated["scheduleMode"] == "daily":
                    time_changed = (
                        not existing.get("enabled")
                        or existing.get("scheduleMode") != "daily"
                        or existing.get("dailyTime") != updated["dailyTime"]
                    )
                    if time_changed:
                        hh, mm = (int(x) for x in updated["dailyTime"].split(":"))
                        today_target = now_local.replace(hour=hh, minute=mm, second=0, microsecond=0)
                        if now_local > today_target + timedelta(minutes=1):
                            updated["lastScheduledSlot"] = (
                                f"{now_local.strftime('%Y-%m-%d')}@{hh:02d}:{mm:02d}"
                            )
                elif updated["scheduleMode"] == "interval":
                    if not existing.get("enabled") or not updated.get("lastScheduledAt"):
                        updated["lastScheduledAt"] = now_local.isoformat(timespec="seconds")

            self.key_store.save_prefs(
                {"monitor_config_json": json.dumps(updated, ensure_ascii=False)}
            )

            # Handle DPAPI-encrypted Webhook URL & optional signing secret
            if payload.get("clearWebhook"):
                self.key_store.save_secret("monitor_webhook_url", "")
                self.key_store.save_secret("monitor_webhook_secret", "")
            else:
                if isinstance(payload.get("webhookUrl"), str) and payload["webhookUrl"].strip():
                    self.key_store.save_secret(
                        "monitor_webhook_url", payload["webhookUrl"].strip()
                    )
                if "webhookSecret" in payload and isinstance(payload["webhookSecret"], str):
                    if payload.get("clearWebhookSecret"):
                        self.key_store.save_secret("monitor_webhook_secret", "")
                    elif payload["webhookSecret"].strip():
                        self.key_store.save_secret(
                            "monitor_webhook_secret", payload["webhookSecret"].strip()
                        )

        self._wake_event.set()
        return self.get_status()

    def _resolve_provider(self, pref_provider: str) -> str:
        if pref_provider in PROVIDERS:
            if pref_provider == "ollama":
                return "ollama"
            keys = self.key_store.load_all()
            if keys.get(pref_provider):
                return pref_provider
        keys = self.key_store.load_all()
        if keys.get("qwen"):
            return "qwen"
        _, ollama_url, _ = self.key_store.get_provider_config("ollama")
        if probe_ollama_server(ollama_url, timeout=1.5)["online"]:
            return "ollama"
        if keys.get("deepseek"):
            return "deepseek"
        return "qwen"

    def get_status(self) -> dict[str, Any]:
        cfg = self.get_config()
        webhook_url = self.key_store.load_secret("monitor_webhook_url")
        webhook_secret = self.key_store.load_secret("monitor_webhook_secret")
        next_dt = compute_next_run_time(cfg)
        resolved_plat = (
            detect_webhook_platform(webhook_url, cfg["webhookPlatform"])
            if webhook_url
            else cfg["webhookPlatform"]
        )
        public_cfg = {
            k: v
            for k, v in cfg.items()
            if k not in ("lastScheduledSlot", "lastScheduledAt")
        }
        runs = self.history_store.list_monitor_runs(limit=10)
        latest_anomalies = runs[0]["anomalyCount"] if runs else 0

        with self._state_lock:
            return {
                "config": public_cfg,
                "webhookConfigured": bool(webhook_url),
                "webhookMasked": mask_webhook_url(webhook_url),
                "hasWebhookSecret": bool(webhook_secret),
                "detectedPlatform": resolved_plat,
                "detectedPlatformLabel": PLATFORM_LABELS.get(resolved_plat, "未配置"),
                "running": self._running,
                "currentItem": self._current_item,
                "doneCount": self._done_count,
                "totalCount": self._total_count,
                "nextRunAt": next_dt.isoformat(timespec="seconds") if next_dt else "",
                "latestAnomalyCount": latest_anomalies,
                "runs": runs,
            }

    def send_test_webhook(self, draft_payload: dict[str, Any] | None = None) -> dict[str, Any]:
        data = draft_payload or {}
        cfg = self.get_config()
        url = str(data.get("webhookUrl") or "").strip() or self.key_store.load_secret(
            "monitor_webhook_url"
        )
        secret = str(data.get("webhookSecret") or "").strip() or self.key_store.load_secret(
            "monitor_webhook_secret"
        )
        platform = str(data.get("webhookPlatform") or cfg["webhookPlatform"] or "auto")
        port = self.port_getter() if self.port_getter else None

        watch_cnt = len(self.history_store.list_watchlist_with_trends(history_points=2))
        md = "\n".join(
            [
                f"> **连通性验证成功** · 当前常驻盯盘品种：**{watch_cnt}** 项",
                f"- **异动告警阈值**：降价 ≥ **{cfg['dropThresholdPct']}%** 抄底提醒 | 涨价 ≥ **+{cfg['riseThresholdPct']}%** 成本预警",
                f"- **定时巡检策略**：{'每日 ' + cfg['dailyTime'] if cfg['scheduleMode'] == 'daily' else '每 ' + str(cfg['intervalHours']) + ' 小时'}",
            ]
        )
        return send_webhook_notification(
            url,
            title="[行情盯盘] 多智能体采集中枢推送连通测试",
            markdown_body=md,
            platform=platform,
            secret=secret,
            severity="normal",
            blocked_local_port=port,
        )

    def trigger_async(self, trigger_type: str = "manual") -> tuple[bool, str]:
        with self._state_lock:
            if self._running:
                return False, f"后台正在巡检「{self._current_item or '盯盘清单'}」，请稍候"
        items = self.history_store.list_watchlist_with_trends(history_points=2)
        if not items:
            return False, "当前盯盘清单为空，请先添加需要盯盘的重点原料或商品"

        t = threading.Thread(
            target=self.run_patrol_sync,
            kwargs={"trigger_type": trigger_type},
            daemon=True,
            name=f"watchlist-patrol-{trigger_type}",
        )
        t.start()
        return True, f"已启动后台静默巡检（共 {len(items)} 项），完成后将自动记录并按规则推送"

    def run_patrol_sync(self, trigger_type: str = "scheduled") -> dict[str, Any]:
        """Execute a full silent (`headless=True`) watchlist patrol, detect anomalies & push webhook."""
        if not self._run_lock.acquire(blocking=False):
            return {"ok": False, "error": "已有巡检任务正在执行"}

        run_id = self.history_store.create_monitor_run(trigger_type=trigger_type)
        cfg = self.get_config()
        watch_items = self.history_store.list_watchlist_with_trends(history_points=5)

        with self._state_lock:
            self._running = True
            self._done_count = 0
            self._total_count = len(watch_items)
            self._current_item = watch_items[0]["productName"] if watch_items else ""

        try:
            if not watch_items:
                return self.history_store.finish_monitor_run(
                    run_id,
                    status="completed",
                    checked_count=0,
                    anomalies=[],
                    notified=False,
                    notify_detail="盯盘清单为空，跳过巡检",
                )

            provider = self._resolve_provider(cfg["provider"])
            channels = list(cfg.get("channels") or ["search_grounding", "public_b2b"])
            deep_detail = bool(cfg.get("deepDetail", True))
            llm_client = LLMClient(self.key_store)

            patrolled_summaries: list[dict[str, Any]] = []
            all_anomalies: list[dict[str, Any]] = []

            for idx, w in enumerate(watch_items):
                if self._stop_event.is_set():
                    break
                pname = str(w["productName"])
                with self._state_lock:
                    self._current_item = pname
                    self._done_count = idx

                try:
                    res = self.task_runner(
                        f"采集商品报价：{pname} {w.get('targetSpec') or ''}".strip(),
                        explicit_items=[
                            {
                                "name": pname,
                                "spec": w.get("targetSpec") or "",
                                "unit": w.get("targetUnit") or "元/kg",
                                "quantity": w.get("purchaseQty"),
                            }
                        ],
                        provider=provider,
                        enabled_channels=channels,
                        headless=True,
                        deep_detail=deep_detail,
                        max_details_per_product=2,
                        use_cache=False,
                        force_refresh=True,
                        persistent_browser=True,
                        max_rounds=1 if provider == "ollama" else 2,
                        llm=llm_client,
                        history_store=self.history_store,
                    )
                    sums = res.get("summaries") or []
                    s_obj = sums[0] if sums else {
                        "product_name": pname,
                        "target_unit": w.get("targetUnit") or "元/kg",
                        "offer_count": 0,
                        "offers": [],
                    }
                except Exception as item_exc:
                    log.warning("Patrol item %s failed: %s", pname, item_exc)
                    s_obj = {
                        "product_name": pname,
                        "target_unit": w.get("targetUnit") or "元/kg",
                        "offer_count": 0,
                        "offers": [],
                        "notes": f"巡检异常: {item_exc}",
                    }

                patrolled_summaries.append(s_obj)
                all_anomalies.extend(evaluate_item_anomalies(w, s_obj, cfg))

                with self._state_lock:
                    self._done_count = idx + 1

            title, md_report, severity = build_patrol_markdown_report(
                patrolled_summaries,
                all_anomalies,
                trigger_type=trigger_type,
            )

            webhook_url = self.key_store.load_secret("monitor_webhook_url")
            webhook_secret = self.key_store.load_secret("monitor_webhook_secret")
            should_push = bool(webhook_url) and (
                cfg.get("notifyMode") == "always_digest" or len(all_anomalies) > 0
            )

            notified = False
            notify_detail = ""
            if should_push:
                port = self.port_getter() if self.port_getter else None
                push_res = send_webhook_notification(
                    webhook_url,
                    title=title,
                    markdown_body=md_report,
                    platform=cfg.get("webhookPlatform", "auto"),
                    secret=webhook_secret,
                    severity=severity,
                    anomalies=all_anomalies,
                    summaries=patrolled_summaries,
                    blocked_local_port=port,
                )
                notified = bool(push_res.get("ok"))
                notify_detail = str(push_res.get("detail") or "")
            elif not webhook_url:
                notify_detail = "未配置外部 Webhook（已保存至看板日志）"
            else:
                notify_detail = "无超阈值价格异动（按策略免打扰）"

            return self.history_store.finish_monitor_run(
                run_id,
                status="completed",
                checked_count=len(patrolled_summaries),
                anomalies=all_anomalies,
                notified=notified,
                notify_detail=notify_detail,
                report_markdown=md_report,
            )
        except Exception as exc:
            log.exception("Watchlist patrol run failed")
            return self.history_store.finish_monitor_run(
                run_id,
                status="failed",
                checked_count=self._done_count,
                anomalies=[],
                notified=False,
                notify_detail=f"巡检执行异常: {exc}",
            )
        finally:
            with self._state_lock:
                self._running = False
                self._current_item = ""
            self._run_lock.release()

    def _mark_schedule_fired(self, cfg: dict[str, Any], now_local: datetime) -> None:
        with self._state_lock:
            latest = self.get_config()
            latest["lastScheduledAt"] = now_local.isoformat(timespec="seconds")
            if cfg.get("scheduleMode") == "daily":
                hh, mm = (int(x) for x in str(cfg.get("dailyTime") or "09:00").split(":"))
                latest["lastScheduledSlot"] = (
                    f"{now_local.strftime('%Y-%m-%d')}@{hh:02d}:{mm:02d}"
                )
            self.key_store.save_prefs(
                {"monitor_config_json": json.dumps(latest, ensure_ascii=False)}
            )

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            self._wake_event.wait(timeout=self.poll_seconds)
            self._wake_event.clear()
            if self._stop_event.is_set():
                break
            try:
                cfg = self.get_config()
                if not cfg.get("enabled"):
                    continue
                now_local = datetime.now().astimezone()
                next_dt = compute_next_run_time(cfg, now_dt=now_local)
                if next_dt is not None and now_local >= next_dt:
                    self._mark_schedule_fired(cfg, now_local)
                    self.run_patrol_sync(trigger_type="scheduled")
            except Exception as exc:
                log.warning("Monitor scheduler loop error: %s", exc)

    def start(self) -> None:
        with self._state_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._loop,
                daemon=True,
                name="watchlist-monitor-scheduler",
            )
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
