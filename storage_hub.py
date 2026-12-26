"""Isolated SQLite storage for multi-agent quote caching and historical price trend tracking."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from config import DATA_DIR
from schemas import PriceTrendInfo, ProductSummary, norm_product_key, now_iso


class QuoteHistoryStore:
    """Manages TTL quote cache snapshots and time-series price trend history."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.path = db_path or (DATA_DIR / "quotes_cache.sqlite3")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS quote_snapshots (
                    cache_key TEXT PRIMARY KEY,
                    norm_name TEXT NOT NULL,
                    product_name TEXT NOT NULL,
                    target_unit TEXT NOT NULL,
                    purchase_scale TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS price_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    norm_name TEXT NOT NULL,
                    product_name TEXT NOT NULL,
                    target_unit TEXT NOT NULL,
                    purchase_qty REAL,
                    purchase_scale TEXT NOT NULL,
                    offer_count INTEGER NOT NULL,
                    min_price REAL,
                    median_price REAL,
                    mean_price REAL,
                    max_price REAL,
                    recorded_at TEXT NOT NULL
                )"""
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_history_norm_unit "
                "ON price_history(norm_name, target_unit, recorded_at)"
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS batch_jobs (
                    job_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL,
                    options_json TEXT NOT NULL,
                    total_count INTEGER NOT NULL,
                    done_count INTEGER NOT NULL DEFAULT 0,
                    failed_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS batch_job_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    product_name TEXT NOT NULL,
                    target_spec TEXT NOT NULL DEFAULT '',
                    target_unit TEXT NOT NULL DEFAULT '元/kg',
                    purchase_qty REAL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    summary_json TEXT,
                    error_text TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL,
                    UNIQUE(job_id, seq)
                )"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS watchlist (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    norm_name TEXT NOT NULL,
                    product_name TEXT NOT NULL,
                    target_spec TEXT NOT NULL DEFAULT '',
                    target_unit TEXT NOT NULL DEFAULT '元/kg',
                    purchase_qty REAL,
                    alert_below_price REAL,
                    created_at TEXT NOT NULL,
                    UNIQUE(norm_name, target_unit)
                )"""
            )
            # Idempotent migration for existing databases created before alert_below_price
            existing_cols = {
                str(r[1]) for r in db.execute("PRAGMA table_info(watchlist)").fetchall()
            }
            if "alert_below_price" not in existing_cols:
                db.execute("ALTER TABLE watchlist ADD COLUMN alert_below_price REAL")

            db.execute(
                """CREATE TABLE IF NOT EXISTS monitor_runs (
                    run_id TEXT PRIMARY KEY,
                    trigger_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    checked_count INTEGER NOT NULL DEFAULT 0,
                    anomaly_count INTEGER NOT NULL DEFAULT 0,
                    notified INTEGER NOT NULL DEFAULT 0,
                    notify_detail TEXT NOT NULL DEFAULT '',
                    anomalies_json TEXT NOT NULL DEFAULT '[]',
                    report_markdown TEXT NOT NULL DEFAULT '',
                    started_at TEXT NOT NULL,
                    finished_at TEXT NOT NULL DEFAULT ''
                )"""
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def make_cache_key(
        product_name: str,
        target_unit: str,
        purchase_scale: str = "small_wholesale",
    ) -> str:
        return f"{norm_product_key(product_name)}::{target_unit.strip().lower()}::{purchase_scale}"

    def get_cached_summary(
        self,
        product_name: str,
        target_unit: str,
        purchase_scale: str = "small_wholesale",
        *,
        ttl_hours: float = 12.0,
    ) -> dict[str, Any] | None:
        if ttl_hours <= 0:
            return None
        ckey = self.make_cache_key(product_name, target_unit, purchase_scale)
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT summary_json, updated_at FROM quote_snapshots WHERE cache_key=?",
                (ckey,),
            ).fetchone()
        if not row:
            return None
        updated_at = str(row["updated_at"] or "")
        try:
            dt = datetime.fromisoformat(updated_at)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            if datetime.now(UTC) - dt.astimezone(UTC) > timedelta(hours=ttl_hours):
                return None
        except ValueError:
            return None
        data = json.loads(row["summary_json"])
        data["from_cache"] = True
        data["cached_at"] = updated_at
        return data

    def record_summary(self, summary: ProductSummary) -> PriceTrendInfo:
        """Compute trend against previous record, persist snapshot & append history point."""
        norm_name = norm_product_key(summary.product_name)
        tunit = summary.target_unit.strip()
        scale = summary.purchase_scale or "small_wholesale"
        ts = now_iso()

        with closing(self._connect()) as db, db:
            prev_rows = db.execute(
                "SELECT mean_price, recorded_at FROM price_history "
                "WHERE norm_name=? AND target_unit=? AND mean_price IS NOT NULL "
                "ORDER BY id DESC LIMIT 20",
                (norm_name, tunit),
            ).fetchall()

            prev_mean: float | None = None
            prev_at = ""
            delta_pct: float | None = None
            if prev_rows:
                prev_mean = float(prev_rows[0]["mean_price"])
                prev_at = str(prev_rows[0]["recorded_at"])
                if summary.mean_price is not None and prev_mean > 0:
                    delta_pct = round(
                        (summary.mean_price - prev_mean) / prev_mean * 100.0, 2
                    )

            trend = PriceTrendInfo(
                previous_mean=prev_mean,
                previous_at=prev_at,
                delta_pct=delta_pct,
                history_points=len(prev_rows) + (1 if summary.offer_count > 0 else 0),
            )
            summary.trend = trend

            if summary.offer_count > 0:
                ckey = self.make_cache_key(summary.product_name, tunit, scale)
                payload_dict = summary.model_dump()
                payload_dict["from_cache"] = False
                payload_dict["cached_at"] = ts
                db.execute(
                    """INSERT OR REPLACE INTO quote_snapshots
                       (cache_key, norm_name, product_name, target_unit, purchase_scale, summary_json, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (
                        ckey,
                        norm_name,
                        summary.product_name,
                        tunit,
                        scale,
                        json.dumps(payload_dict, ensure_ascii=False),
                        ts,
                    ),
                )
                db.execute(
                    """INSERT INTO price_history
                       (norm_name, product_name, target_unit, purchase_qty, purchase_scale,
                        offer_count, min_price, median_price, mean_price, max_price, recorded_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        norm_name,
                        summary.product_name,
                        tunit,
                        summary.purchase_qty,
                        scale,
                        summary.offer_count,
                        summary.min_price,
                        summary.median_price,
                        summary.mean_price,
                        summary.max_price,
                        ts,
                    ),
                )
        return trend

    def list_recent_snapshots(self, limit: int = 30) -> list[dict[str, Any]]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT product_name, target_unit, purchase_scale, summary_json, updated_at "
                "FROM quote_snapshots ORDER BY updated_at DESC LIMIT ?",
                (max(1, min(limit, 200)),),
            ).fetchall()
        results = []
        for r in rows:
            s = json.loads(r["summary_json"])
            results.append(
                {
                    "product_name": r["product_name"],
                    "target_unit": r["target_unit"],
                    "purchase_scale": r["purchase_scale"],
                    "updated_at": r["updated_at"],
                    "offer_count": s.get("offer_count", 0),
                    "min_price": s.get("min_price"),
                    "median_price": s.get("median_price"),
                    "mean_price": s.get("mean_price"),
                    "summary": s,
                }
            )
        return results

    def get_product_history(
        self, product_name: str = "", limit: int = 50
    ) -> list[dict[str, Any]]:
        with closing(self._connect()) as db:
            if product_name.strip():
                rows = db.execute(
                    "SELECT * FROM price_history WHERE norm_name LIKE ? "
                    "ORDER BY id DESC LIMIT ?",
                    (f"%{norm_product_key(product_name)}%", max(1, min(limit, 200))),
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT * FROM price_history ORDER BY id DESC LIMIT ?",
                    (max(1, min(limit, 200)),),
                ).fetchall()
        return [dict(r) for r in rows]

    def clear_cache(self) -> None:
        with closing(self._connect()) as db, db:
            db.execute("DELETE FROM quote_snapshots")

    # ------------------------------------------------------------------
    # Direction 4: Resumable Batch BOM Jobs (SQLite Checkpoint Engine)
    # ------------------------------------------------------------------
    def create_batch_job(
        self,
        title: str,
        items: list[dict[str, Any]],
        options: dict[str, Any],
    ) -> dict[str, Any]:
        job_id = "batch_" + uuid.uuid4().hex[:10]
        ts = now_iso()
        clean_title = (title or f"批量清单 ({len(items)}项)").strip()[:100]
        with closing(self._connect()) as db, db:
            db.execute(
                """INSERT INTO batch_jobs
                   (job_id, title, status, options_json, total_count, done_count, failed_count, created_at, updated_at)
                   VALUES (?, ?, 'pending', ?, ?, 0, 0, ?, ?)""",
                (
                    job_id,
                    clean_title,
                    json.dumps(options, ensure_ascii=False),
                    len(items),
                    ts,
                    ts,
                ),
            )
            for idx, it in enumerate(items):
                pname = str(it.get("name") or it.get("product_name") or "").strip()
                tspec = str(it.get("spec") or it.get("target_spec") or "").strip()
                tunit = str(it.get("unit") or it.get("target_unit") or "元/件").strip()
                pqty = it.get("quantity") if it.get("quantity") is not None else it.get("purchase_qty")
                q_val = float(pqty) if isinstance(pqty, (int, float)) and not isinstance(pqty, bool) and pqty > 0 else None
                db.execute(
                    """INSERT INTO batch_job_items
                       (job_id, seq, product_name, target_spec, target_unit, purchase_qty, status, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)""",
                    (job_id, idx, pname, tspec, tunit, q_val, ts),
                )
        return self.get_batch_job(job_id)  # type: ignore[return-value]

    def get_batch_job(self, job_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as db:
            jrow = db.execute(
                "SELECT * FROM batch_jobs WHERE job_id=?",
                (job_id,),
            ).fetchone()
            if not jrow:
                return None
            irows = db.execute(
                "SELECT * FROM batch_job_items WHERE job_id=? ORDER BY seq ASC",
                (job_id,),
            ).fetchall()

        items_out = []
        summaries_out = []
        for r in irows:
            s_obj = json.loads(r["summary_json"]) if r["summary_json"] else None
            if s_obj:
                summaries_out.append(s_obj)
            items_out.append(
                {
                    "seq": r["seq"],
                    "name": r["product_name"],
                    "spec": r["target_spec"],
                    "unit": r["target_unit"],
                    "quantity": r["purchase_qty"],
                    "status": r["status"],
                    "error": r["error_text"],
                    "summary": s_obj,
                    "updatedAt": r["updated_at"],
                }
            )
        return {
            "jobId": jrow["job_id"],
            "title": jrow["title"],
            "status": jrow["status"],
            "options": json.loads(jrow["options_json"] or "{}"),
            "totalCount": jrow["total_count"],
            "doneCount": jrow["done_count"],
            "failedCount": jrow["failed_count"],
            "createdAt": jrow["created_at"],
            "updatedAt": jrow["updated_at"],
            "items": items_out,
            "summaries": summaries_out,
        }

    def list_batch_jobs(self, limit: int = 12) -> list[dict[str, Any]]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT * FROM batch_jobs ORDER BY updated_at DESC LIMIT ?",
                (max(1, min(limit, 50)),),
            ).fetchall()
        return [
            {
                "jobId": r["job_id"],
                "title": r["title"],
                "status": r["status"],
                "totalCount": r["total_count"],
                "doneCount": r["done_count"],
                "failedCount": r["failed_count"],
                "createdAt": r["created_at"],
                "updatedAt": r["updated_at"],
            }
            for r in rows
        ]

    def save_batch_item_result(
        self,
        job_id: str,
        seq: int,
        *,
        status: str,
        summary: dict[str, Any] | None = None,
        error_text: str = "",
    ) -> dict[str, Any]:
        ts = now_iso()
        s_json = json.dumps(summary, ensure_ascii=False) if summary is not None else None
        with closing(self._connect()) as db, db:
            db.execute(
                """UPDATE batch_job_items
                   SET status=?, summary_json=?, error_text=?, updated_at=?
                   WHERE job_id=? AND seq=?""",
                (status, s_json, error_text[:300], ts, job_id, seq),
            )
            counts = db.execute(
                """SELECT
                       SUM(CASE WHEN status='done' THEN 1 ELSE 0 END) AS d_cnt,
                       SUM(CASE WHEN status='failed' THEN 1 ELSE 0 END) AS f_cnt,
                       SUM(CASE WHEN status='pending' THEN 1 ELSE 0 END) AS p_cnt
                   FROM batch_job_items WHERE job_id=?""",
                (job_id,),
            ).fetchone()
            done_cnt = int(counts["d_cnt"] or 0)
            fail_cnt = int(counts["f_cnt"] or 0)
            pend_cnt = int(counts["p_cnt"] or 0)
            job_status = "completed" if pend_cnt == 0 else "running"
            db.execute(
                """UPDATE batch_jobs
                   SET done_count=?, failed_count=?, status=?, updated_at=?
                   WHERE job_id=?""",
                (done_cnt, fail_cnt, job_status, ts, job_id),
            )
        return {
            "jobId": job_id,
            "seq": seq,
            "doneCount": done_cnt,
            "failedCount": fail_cnt,
            "pendingCount": pend_cnt,
            "jobStatus": job_status,
        }

    def set_batch_job_status(self, job_id: str, status: str) -> None:
        with closing(self._connect()) as db, db:
            db.execute(
                "UPDATE batch_jobs SET status=?, updated_at=? WHERE job_id=?",
                (status, now_iso(), job_id),
            )

    def reset_failed_batch_items(self, job_id: str) -> None:
        with closing(self._connect()) as db, db:
            db.execute(
                "UPDATE batch_job_items SET status='pending', error_text='' WHERE job_id=? AND status='failed'",
                (job_id,),
            )
            db.execute(
                "UPDATE batch_jobs SET failed_count=0, status='pending', updated_at=? WHERE job_id=?",
                (now_iso(), job_id),
            )

    def delete_batch_job(self, job_id: str) -> None:
        with closing(self._connect()) as db, db:
            db.execute("DELETE FROM batch_job_items WHERE job_id=?", (job_id,))
            db.execute("DELETE FROM batch_jobs WHERE job_id=?", (job_id,))

    # ------------------------------------------------------------------
    # Direction 5: Watchlist & Historical Price Trend Curves
    # ------------------------------------------------------------------
    def upsert_watchlist_item(
        self,
        product_name: str,
        target_unit: str = "元/kg",
        target_spec: str = "",
        purchase_qty: float | None = None,
        alert_below_price: float | None = None,
    ) -> dict[str, Any]:
        pname = product_name.strip()[:80]
        if not pname:
            raise ValueError("盯盘原料名称不能为空")
        nkey = norm_product_key(pname)
        tunit = (target_unit or "元/kg").strip()
        tspec = (target_spec or "").strip()[:120]
        q_val = (
            float(purchase_qty)
            if isinstance(purchase_qty, (int, float))
            and not isinstance(purchase_qty, bool)
            and purchase_qty > 0
            else None
        )
        alert_val = (
            float(alert_below_price)
            if isinstance(alert_below_price, (int, float))
            and not isinstance(alert_below_price, bool)
            and alert_below_price > 0
            else None
        )
        ts = now_iso()
        with closing(self._connect()) as db, db:
            db.execute(
                """INSERT INTO watchlist
                   (norm_name, product_name, target_spec, target_unit, purchase_qty, alert_below_price, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(norm_name, target_unit) DO UPDATE SET
                       product_name=excluded.product_name,
                       target_spec=CASE WHEN excluded.target_spec != '' THEN excluded.target_spec ELSE watchlist.target_spec END,
                       purchase_qty=COALESCE(excluded.purchase_qty, watchlist.purchase_qty),
                       alert_below_price=COALESCE(excluded.alert_below_price, watchlist.alert_below_price)""",
                (nkey, pname, tspec, tunit, q_val, alert_val, ts),
            )
        items = self.list_watchlist_with_trends()
        return next(
            (i for i in items if i["normName"] == nkey and i["targetUnit"] == tunit),
            items[0] if items else {},
        )

    def remove_watchlist_item(self, item_id: int) -> None:
        with closing(self._connect()) as db, db:
            db.execute("DELETE FROM watchlist WHERE id=?", (int(item_id),))

    def list_watchlist_with_trends(self, history_points: int = 16) -> list[dict[str, Any]]:
        """Return all watched items enriched with latest snapshot prices and chronological trend series."""
        pts_limit = max(2, min(history_points, 60))
        with closing(self._connect()) as db:
            wrows = db.execute(
                "SELECT * FROM watchlist ORDER BY id DESC"
            ).fetchall()
            out: list[dict[str, Any]] = []
            for w in wrows:
                nkey = w["norm_name"]
                tunit = w["target_unit"]
                hrows = db.execute(
                    """SELECT min_price, median_price, mean_price, max_price, offer_count, recorded_at
                       FROM price_history
                       WHERE norm_name=? AND target_unit=? AND mean_price IS NOT NULL
                       ORDER BY id DESC LIMIT ?""",
                    (nkey, tunit, pts_limit),
                ).fetchall()
                # Reverse into chronological order for SVG chart rendering
                chron = [
                    {
                        "minPrice": r["min_price"],
                        "medianPrice": r["median_price"],
                        "meanPrice": r["mean_price"],
                        "maxPrice": r["max_price"],
                        "offerCount": r["offer_count"],
                        "recordedAt": r["recorded_at"],
                    }
                    for r in reversed(hrows)
                ]
                latest = chron[-1] if chron else None
                prev = chron[-2] if len(chron) >= 2 else None
                delta_pct: float | None = None
                if latest and prev and prev["meanPrice"] and prev["meanPrice"] > 0:
                    delta_pct = round(
                        (float(latest["meanPrice"]) - float(prev["meanPrice"]))
                        / float(prev["meanPrice"])
                        * 100.0,
                        2,
                    )
                out.append(
                    {
                        "id": w["id"],
                        "normName": nkey,
                        "productName": w["product_name"],
                        "targetSpec": w["target_spec"],
                        "targetUnit": tunit,
                        "purchaseQty": w["purchase_qty"],
                        "alertBelowPrice": w["alert_below_price"],
                        "createdAt": w["created_at"],
                        "latestMin": latest["minPrice"] if latest else None,
                        "latestMean": latest["meanPrice"] if latest else None,
                        "latestMedian": latest["medianPrice"] if latest else None,
                        "latestCount": latest["offerCount"] if latest else 0,
                        "lastCheckedAt": latest["recordedAt"] if latest else "",
                        "deltaPct": delta_pct,
                        "series": chron,
                    }
                )
        return out

    # ------------------------------------------------------------------
    # Direction 3: Autonomous Patrol Run History & Anomaly Logs
    # ------------------------------------------------------------------
    def create_monitor_run(self, trigger_type: str = "scheduled") -> str:
        run_id = "mon_" + uuid.uuid4().hex[:10]
        ts = now_iso()
        with closing(self._connect()) as db, db:
            db.execute(
                """INSERT INTO monitor_runs
                   (run_id, trigger_type, status, started_at, finished_at)
                   VALUES (?, ?, 'running', ?, '')""",
                (run_id, trigger_type, ts),
            )
        return run_id

    def finish_monitor_run(
        self,
        run_id: str,
        *,
        status: str = "completed",
        checked_count: int = 0,
        anomalies: list[dict[str, Any]] | None = None,
        notified: bool = False,
        notify_detail: str = "",
        report_markdown: str = "",
    ) -> dict[str, Any]:
        anom_list = anomalies or []
        ts = now_iso()
        with closing(self._connect()) as db, db:
            db.execute(
                """UPDATE monitor_runs
                   SET status=?, checked_count=?, anomaly_count=?, notified=?,
                       notify_detail=?, anomalies_json=?, report_markdown=?, finished_at=?
                   WHERE run_id=?""",
                (
                    status,
                    int(checked_count),
                    len(anom_list),
                    1 if notified else 0,
                    str(notify_detail or "")[:300],
                    json.dumps(anom_list, ensure_ascii=False),
                    str(report_markdown or "")[:12000],
                    ts,
                    run_id,
                ),
            )
        runs = self.list_monitor_runs(limit=1)
        return runs[0] if runs else {"runId": run_id, "status": status}

    def list_monitor_runs(self, limit: int = 15) -> list[dict[str, Any]]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT * FROM monitor_runs ORDER BY started_at DESC, rowid DESC LIMIT ?",
                (max(1, min(limit, 50)),),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                anoms = json.loads(r["anomalies_json"] or "[]")
            except json.JSONDecodeError:
                anoms = []
            out.append(
                {
                    "runId": r["run_id"],
                    "triggerType": r["trigger_type"],
                    "status": r["status"],
                    "checkedCount": r["checked_count"],
                    "anomalyCount": r["anomaly_count"],
                    "notified": bool(r["notified"]),
                    "notifyDetail": r["notify_detail"],
                    "anomalies": anoms,
                    "reportMarkdown": r["report_markdown"],
                    "startedAt": r["started_at"],
                    "finishedAt": r["finished_at"],
                }
            )
        return out
