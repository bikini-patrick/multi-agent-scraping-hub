"""Standalone HTTP + SSE Dashboard & REST Microservice API (v1) for Multi-Agent Hub (Port 8790)."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import sys
import threading
import time
import uuid
import webbrowser
from datetime import datetime
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

HUB_DIR = Path(__file__).resolve().parent
if str(HUB_DIR) not in sys.path:
    sys.path.insert(0, str(HUB_DIR))

from config import PROVIDERS, HubKeyStore, detect_lan_ipv4_addresses
from graph import execute_multi_agent_task
from llm_client import LLMClient, probe_ollama_server
from schemas import CHANNEL_NAMES
from storage_hub import QuoteHistoryStore
from tools.bom_importer import parse_bom_payload
from tools.browser_pool import find_local_chromium_binary, get_shared_browser_pool
from tools.monitor_scheduler import WatchlistMonitorScheduler
from tools.xlsx_exporter import build_comparison_xlsx

STATIC_DIR = HUB_DIR / "static"
SESSION_COOKIE_NAME = "hub_session"
VALID_HOST_RE = re.compile(r"^[A-Za-z0-9.\-\[\]:]+$")


class GateWaiter:
    """Thread synchronization primitive for Web UI Human-in-the-Loop browser confirmation."""

    def __init__(self, info: dict[str, Any]) -> None:
        self.gate_id = "gate_" + uuid.uuid4().hex[:8]
        self.info = info
        self.event = threading.Event()
        self.decision = "skip"


class HubServer(ThreadingHTTPServer):
    def __init__(
        self,
        port: int,
        data_db: Path | None = None,
        quotes_db: Path | None = None,
        *,
        host: str | None = None,
        access_token: str | None = None,
        require_token_on_loopback: bool = False,
        enable_scheduler: bool = True,
    ) -> None:
        self.key_store = HubKeyStore(data_db)
        default_quotes_db = (
            (data_db.parent / "quotes_cache.sqlite3") if data_db is not None else None
        )
        self.history_store = QuoteHistoryStore(quotes_db or default_quotes_db)
        self.lock = threading.Lock()
        self.pending_gates: dict[str, GateWaiter] = {}
        self._session_secret = secrets.token_bytes(32)
        self._cli_token_override = (
            access_token.strip() if access_token is not None else None
        )
        self.require_token_on_loopback = require_token_on_loopback

        prefs = self.key_store.get_prefs()
        resolved_host = (
            (host or "").strip()
            or os.getenv("HUB_HOST", "").strip()
            or ("0.0.0.0" if prefs.get("lan_share_enabled") == "1" else "127.0.0.1")
        )
        self.bind_host = resolved_host
        self.lan_active = resolved_host not in ("127.0.0.1", "localhost", "::1")

        super().__init__((self.bind_host, port), HubHandler)
        self.monitor_scheduler = WatchlistMonitorScheduler(
            self.key_store,
            self.history_store,
            port_getter=lambda: self.server_port,
        )
        if enable_scheduler:
            self.monitor_scheduler.start()

    def get_active_access_token(self) -> str:
        if self._cli_token_override is not None:
            return self._cli_token_override
        return self.key_store.load_secret("lan_access_token")

    def make_session_token(self, raw_token: str) -> str:
        return hmac.new(
            self._session_secret,
            raw_token.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

    def get_lan_urls(self) -> list[str]:
        port = self.server_port
        if self.bind_host not in ("0.0.0.0", "127.0.0.1", "localhost", "::1"):
            return [f"http://{self.bind_host}:{port}/"]
        return [f"http://{ip}:{port}/" for ip in detect_lan_ipv4_addresses()]

    def get_lan_status(self) -> dict[str, Any]:
        prefs = self.key_store.get_prefs()
        raw_pref = prefs.get("lan_share_enabled")
        pref_on = (raw_pref == "1") if raw_pref in ("0", "1") else self.lan_active
        token_set = bool(self.get_active_access_token())
        return {
            "bindHost": self.bind_host,
            "lanActive": self.lan_active,
            "lanPrefEnabled": pref_on,
            "restartNeeded": bool(pref_on != self.lan_active),
            "tokenConfigured": token_set,
            "lanUrls": self.get_lan_urls(),
            "port": self.server_port,
        }

    def server_close(self) -> None:
        try:
            self.monitor_scheduler.stop()
        except Exception:
            pass
        try:
            get_shared_browser_pool().close(force=True)
        except Exception:
            pass
        super().server_close()

    def get_settings_status(self, *, probe_ollama: bool = True) -> dict[str, Any]:
        keys = self.key_store.load_all()
        models = {}
        for p in PROVIDERS:
            _, _, m = self.key_store.get_provider_config(p)
            models[p] = m
        _, ollama_url, ollama_model = self.key_store.get_provider_config("ollama")
        if probe_ollama:
            ollama_info = probe_ollama_server(ollama_url, timeout=1.5, use_cache=False)
        else:
            ollama_info = {"online": False, "baseUrl": ollama_url, "models": [], "error": ""}
        # If configured model isn't in online list yet, reflect actual auto-selected model
        if ollama_info["online"] and ollama_info["models"] and ollama_model not in ollama_info["models"]:
            preferred = next(
                (
                    cand
                    for pref in ("qwen2.5:14b", "qwen2.5:7b", "qwen2.5")
                    for cand in ollama_info["models"]
                    if pref in cand.lower()
                ),
                ollama_info["models"][0],
            )
            models["ollama"] = preferred
            ollama_model = preferred

        snapshots = self.history_store.list_recent_snapshots(limit=50)
        watchlist = self.history_store.list_watchlist_with_trends(history_points=5)
        batch_jobs = self.history_store.list_batch_jobs(limit=10)
        mon_status = self.monitor_scheduler.get_status()
        sessions = get_shared_browser_pool().get_login_statuses(ensure_open=False)
        configured = {p: bool(keys.get(p)) for p in PROVIDERS}
        configured["ollama"] = bool(ollama_info["online"])
        return {
            "configured": configured,
            "models": models,
            "ollama": {
                **ollama_info,
                "selectedModel": ollama_model,
            },
            "channels": CHANNEL_NAMES,
            "browserDetected": bool(find_local_chromium_binary()),
            "cachedCount": len(snapshots),
            "watchlistCount": len(watchlist),
            "monitor": {
                "enabled": bool(mon_status["config"].get("enabled")),
                "running": bool(mon_status["running"]),
                "nextRunAt": mon_status["nextRunAt"],
                "latestAnomalyCount": mon_status["latestAnomalyCount"],
                "webhookConfigured": mon_status["webhookConfigured"],
            },
            "batchJobs": batch_jobs,
            "browserSessions": sessions,
            "lan": self.get_lan_status(),
        }

    def update_keys(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            updates = {
                k: v
                for k, v in payload.items()
                if k in ("qwen", "deepseek") and isinstance(v, str) and v.strip()
            }
            self.key_store.save(updates)
            prefs = {
                k: str(payload[k]).strip()
                for k in ("ollama_base_url", "ollama_model")
                if isinstance(payload.get(k), str) and str(payload[k]).strip()
            }
            if "lan_share_enabled" in payload:
                val = payload.get("lan_share_enabled")
                prefs["lan_share_enabled"] = (
                    "1" if val in (True, 1, "1", "true", "yes") else "0"
                )
            if prefs:
                self.key_store.save_prefs(prefs)
            if payload.get("clear_lan_token"):
                self.key_store.save_secret("lan_access_token", "")
                self._cli_token_override = None
            elif isinstance(payload.get("lan_access_token"), str) and payload["lan_access_token"].strip():
                self.key_store.save_secret(
                    "lan_access_token",
                    payload["lan_access_token"].strip(),
                )
                self._cli_token_override = None
        return self.get_settings_status(probe_ollama=True)

    def register_gate(self, info: dict[str, Any]) -> GateWaiter:
        waiter = GateWaiter(info)
        with self.lock:
            self.pending_gates[waiter.gate_id] = waiter
        return waiter

    def resolve_gate(self, gate_id: str, action: str) -> bool:
        with self.lock:
            waiter = self.pending_gates.pop(gate_id, None)
        if waiter is None:
            return False
        waiter.decision = "continue" if action == "continue" else "skip"
        waiter.event.set()
        return True


class HubHandler(BaseHTTPRequestHandler):
    server: HubServer

    def log_message(self, fmt: str, *args: Any) -> None:
        logging.getLogger("multi_agent_hub").info(fmt, *args)

    def _is_loopback_client(self) -> bool:
        client_ip = str(self.client_address[0] if self.client_address else "")
        return client_ip in ("127.0.0.1", "::1", "::ffff:127.0.0.1")

    def _is_authenticated(self) -> bool:
        active_token = self.server.get_active_access_token()
        if not active_token:
            return True
        if self._is_loopback_client() and not self.server.require_token_on_loopback:
            return True

        auth_hdr = (self.headers.get("Authorization") or "").strip()
        if auth_hdr.lower().startswith("bearer "):
            cand = auth_hdr[7:].strip()
            if cand and hmac.compare_digest(cand.encode("utf-8"), active_token.encode("utf-8")):
                return True

        x_tok = (self.headers.get("X-Hub-Token") or "").strip()
        if x_tok and hmac.compare_digest(x_tok.encode("utf-8"), active_token.encode("utf-8")):
            return True

        raw_cookie = self.headers.get("Cookie") or ""
        if raw_cookie:
            jar = SimpleCookie()
            try:
                jar.load(raw_cookie)
                morsel = jar.get(SESSION_COOKIE_NAME)
                if morsel and morsel.value:
                    expected = self.server.make_session_token(active_token)
                    if hmac.compare_digest(morsel.value, expected):
                        return True
            except Exception:
                pass
        return False

    def _check_origin_and_auth(self, route: str, method: str) -> bool:
        host = (self.headers.get("Host") or "").strip()
        port = self.server.server_port
        origin = self.headers.get("Origin")

        if not self.server.lan_active:
            allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            if host not in allowed_hosts:
                self._send_json(
                    403,
                    {
                        "error": "当前仅开启本机访问模式。如需局域网共享，请在设置中开启局域网访问或运行「启动局域网共享服务.cmd」。"
                    },
                )
                return False
        else:
            expected_suffix = f":{port}"
            valid_host = (
                bool(host)
                and VALID_HOST_RE.match(host) is not None
                and (host.endswith(expected_suffix) or (port == 80 and ":" not in host))
            )
            if not valid_host:
                self._send_json(403, {"error": "非法 Host 请求头"})
                return False

        if origin and origin != f"http://{host}":
            self._send_json(403, {"error": "拒绝跨站请求 (Origin Mismatch)"})
            return False

        # Allow public shell & login endpoints so remote teammates can render UI and submit passcode
        if (method == "GET" and route in ("/", "/index.html", "/favicon.ico", "/api/auth/status")) or (
            method == "POST" and route in ("/api/auth/login", "/api/auth/logout")
        ):
            return True

        if not self._is_authenticated():
            self._send_json(
                401,
                {
                    "error": "该采集中枢已开启团队访问口令保护，请先输入访问口令。",
                    "authRequired": True,
                },
            )
            return False
        return True

    def _security_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'",
        )

    def _send_json(
        self,
        code: int,
        payload: Any,
        *,
        extra_headers: list[tuple[str, str]] | None = None,
    ) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        if extra_headers:
            for hk, hv in extra_headers:
                self.send_header(hk, hv)
        self._security_headers()
        self.end_headers()
        self.wfile.write(raw)

    def _send_binary(
        self,
        code: int,
        raw: bytes,
        *,
        content_type: str,
        download_filename: str,
        ascii_fallback: str = "export.xlsx",
    ) -> None:
        encoded_name = quote(download_filename, safe="")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header(
            "Content-Disposition",
            f'attachment; filename="{ascii_fallback}"; filename*=UTF-8\'\'{encoded_name}',
        )
        self._security_headers()
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        route = parsed.path
        if not self._check_origin_and_auth(route, "GET"):
            return
        query_params = parse_qs(parsed.query)

        if route in ("/", "/index.html"):
            html = (STATIC_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self._security_headers()
            self.end_headers()
            self.wfile.write(html)
        elif route == "/favicon.ico":
            self.send_response(204)
            self._security_headers()
            self.end_headers()
        elif route == "/api/auth/status":
            tok = self.server.get_active_access_token()
            authed = self._is_authenticated()
            self._send_json(
                200,
                {
                    "authRequired": bool(tok) and not authed,
                    "tokenConfigured": bool(tok),
                    "authenticated": authed,
                    "isLoopback": self._is_loopback_client(),
                    "lan": self.server.get_lan_status(),
                },
            )
        elif route == "/api/settings":
            self._send_json(200, self.server.get_settings_status())
        elif route == "/api/ollama/models":
            _, cur_url, cur_model = self.server.key_store.get_provider_config("ollama")
            target_url = (query_params.get("baseUrl") or [cur_url])[0].strip() or cur_url
            info = probe_ollama_server(target_url, timeout=3.5, use_cache=False)
            self._send_json(200, {**info, "selectedModel": cur_model})
        elif route == "/api/browser/sessions":
            probe = (query_params.get("probe") or ["0"])[0] == "1"
            pool = get_shared_browser_pool(headless=False)
            self._send_json(200, pool.get_login_statuses(ensure_open=probe))
        elif route == "/api/batch/jobs":
            job_id = (query_params.get("jobId") or [""])[0].strip()
            if job_id:
                job = self.server.history_store.get_batch_job(job_id)
                if not job:
                    self._send_json(404, {"error": "未找到该批次任务"})
                else:
                    self._send_json(200, {"job": job})
            else:
                self._send_json(
                    200,
                    {"jobs": self.server.history_store.list_batch_jobs(limit=15)},
                )
        elif route == "/api/watchlist":
            self._send_json(
                200,
                {
                    "items": self.server.history_store.list_watchlist_with_trends(
                        history_points=20
                    ),
                    "monitor": self.server.monitor_scheduler.get_status(),
                },
            )
        elif route == "/api/monitor/status":
            self._send_json(200, self.server.monitor_scheduler.get_status())
        elif route in ("/api/history", "/api/v1/history"):
            prod = (query_params.get("product") or [""])[0]
            self._send_json(
                200,
                {
                    "snapshots": self.server.history_store.list_recent_snapshots(limit=30),
                    "history": self.server.history_store.get_product_history(prod, limit=60),
                },
            )
        else:
            self._send_json(404, {"error": "未找到资源"})

    def do_POST(self) -> None:
        route = urlsplit(self.path).path
        if not self._check_origin_and_auth(route, "POST"):
            return
        if self.headers.get_content_type() != "application/json":
            self._send_json(415, {"error": "请求须为 application/json"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        if not (0 < length <= 8 * 1024 * 1024):
            self._send_json(413, {"error": "请求体为空或超过 8MB 限制"})
            return
        try:
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("JSON 根节点须为对象")
            if route == "/api/auth/login":
                active_token = self.server.get_active_access_token()
                submitted = str(data.get("token") or "").strip()
                if not active_token:
                    self._send_json(200, {"ok": True, "authenticated": True})
                    return
                if not submitted or not hmac.compare_digest(
                    submitted.encode("utf-8"),
                    active_token.encode("utf-8"),
                ):
                    time.sleep(0.15)
                    self._send_json(401, {"ok": False, "error": "团队访问口令不正确，请重试"})
                    return
                cookie_val = self.server.make_session_token(active_token)
                cookie_hdr = (
                    f"{SESSION_COOKIE_NAME}={cookie_val}; HttpOnly; SameSite=Strict; "
                    "Path=/; Max-Age=604800"
                )
                self._send_json(
                    200,
                    {"ok": True, "authenticated": True},
                    extra_headers=[("Set-Cookie", cookie_hdr)],
                )
            elif route == "/api/auth/logout":
                clear_hdr = f"{SESSION_COOKIE_NAME}=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0"
                self._send_json(
                    200,
                    {"ok": True},
                    extra_headers=[("Set-Cookie", clear_hdr)],
                )
            elif route in ("/api/export/xlsx", "/api/v1/export/xlsx"):
                xlsx_bytes = build_comparison_xlsx(data)
                ts_tag = datetime.now().strftime("%Y%m%d_%H%M")
                raw_title = re.sub(r'[\\/:*?"<>|\r\n]+', "_", str(data.get("title") or "").strip())
                dl_name = (
                    f"{raw_title[:40]}_{ts_tag}.xlsx"
                    if raw_title
                    else f"采购比价报表_{ts_tag}.xlsx"
                )
                self._send_binary(
                    200,
                    xlsx_bytes,
                    content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    download_filename=dl_name,
                    ascii_fallback=f"procurement_quotes_{ts_tag}.xlsx",
                )
            elif route == "/api/settings":
                self._send_json(200, self.server.update_keys(data))
            elif route == "/api/gate/resolve":
                ok = self.server.resolve_gate(
                    str(data.get("gateId", "")),
                    str(data.get("action", "skip")),
                )
                self._send_json(200, {"ok": ok})
            elif route in ("/api/cache/clear", "/api/v1/cache/clear"):
                self.server.history_store.clear_cache()
                self._send_json(200, {"ok": True})
            elif route == "/api/browser/login":
                platform = str(data.get("platform") or "").strip().lower()
                pool = get_shared_browser_pool(headless=False)
                opened = pool.open_login_window(platform)
                sessions = pool.get_login_statuses(ensure_open=False)
                self._send_json(
                    200,
                    {
                        **opened,
                        "sessions": sessions,
                        "remoteClient": not self._is_loopback_client(),
                    },
                )
            elif route == "/api/browser/logout":
                platform = str(data.get("platform") or "").strip().lower()
                pool = get_shared_browser_pool(headless=False)
                sessions = pool.clear_saved_login(platform)
                self._send_json(200, {"ok": True, "sessions": sessions})
            elif route == "/api/bom/parse":
                items = parse_bom_payload(data)
                self._send_json(200, {"ok": True, "items": items})
            elif route == "/api/batch/create":
                items = data.get("items")
                if not isinstance(items, list) or not items:
                    raise ValueError("请提供非空的批量采购清单 items")
                title = str(data.get("title") or f"批量清单 ({len(items)}项)")
                options = data.get("options") if isinstance(data.get("options"), dict) else {}
                job = self.server.history_store.create_batch_job(title, items, options)
                self._send_json(200, {"ok": True, "job": job})
            elif route == "/api/batch/delete":
                jid = str(data.get("jobId") or "").strip()
                if not jid:
                    raise ValueError("缺少 jobId")
                self.server.history_store.delete_batch_job(jid)
                self._send_json(
                    200,
                    {"ok": True, "jobs": self.server.history_store.list_batch_jobs(limit=15)},
                )
            elif route == "/api/batch/stream":
                self._handle_batch_stream(data)
            elif route == "/api/watchlist":
                item = self.server.history_store.upsert_watchlist_item(
                    product_name=str(data.get("productName") or data.get("name") or ""),
                    target_unit=str(data.get("targetUnit") or data.get("unit") or "元/kg"),
                    target_spec=str(data.get("targetSpec") or data.get("spec") or ""),
                    purchase_qty=data.get("purchaseQty") if data.get("purchaseQty") is not None else data.get("quantity"),
                    alert_below_price=data.get("alertBelowPrice"),
                )
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "item": item,
                        "items": self.server.history_store.list_watchlist_with_trends(history_points=20),
                        "monitor": self.server.monitor_scheduler.get_status(),
                    },
                )
            elif route == "/api/monitor/config":
                mon = self.server.monitor_scheduler.save_config(data)
                self._send_json(200, {"ok": True, "monitor": mon})
            elif route == "/api/monitor/test-webhook":
                res = self.server.monitor_scheduler.send_test_webhook(data)
                self._send_json(200 if res.get("ok") else 400, res)
            elif route == "/api/monitor/run-now":
                if data.get("sync"):
                    run_rec = self.server.monitor_scheduler.run_patrol_sync(
                        trigger_type="manual"
                    )
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "run": run_rec,
                            "monitor": self.server.monitor_scheduler.get_status(),
                        },
                    )
                else:
                    started, msg = self.server.monitor_scheduler.trigger_async(
                        trigger_type="manual"
                    )
                    self._send_json(
                        200 if started else 409,
                        {
                            "ok": started,
                            "message": msg,
                            "monitor": self.server.monitor_scheduler.get_status(),
                        },
                    )
            elif route == "/api/watchlist/remove":
                wid = int(data.get("id") or 0)
                if wid <= 0:
                    raise ValueError("缺少有效的盯盘项 ID")
                self.server.history_store.remove_watchlist_item(wid)
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "items": self.server.history_store.list_watchlist_with_trends(history_points=20),
                    },
                )
            elif route == "/api/v1/quote":
                self._handle_sync_quote_v1(data)
            elif route == "/api/run/stream":
                self._handle_stream_run(data)
            else:
                self._send_json(404, {"error": "未知接口"})
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:
            logging.getLogger(__name__).exception("Hub request error")
            self._send_json(500, {"error": f"服务处理异常: {exc}"})

    def _handle_sync_quote_v1(self, data: dict[str, Any]) -> None:
        """Standardized synchronous microservice API (`POST /api/v1/quote`) for external callers."""
        query = str(data.get("query") or "").strip()
        items = data.get("items") if isinstance(data.get("items"), list) else []
        if not query and not items:
            self._send_json(400, {"error": "请提供 query 或 items 数组"})
            return
        if not query and items:
            query = "采集商品报价: " + "、".join(
                str(i.get("name", "")) for i in items if isinstance(i, dict)
            )
        provider = str(data.get("provider") or "qwen")
        if provider not in PROVIDERS:
            provider = "qwen"
        channels = [
            str(c)
            for c in (data.get("channels") or ["search_grounding", "public_b2b"])
            if str(c) in CHANNEL_NAMES
        ]
        direct_urls = [
            str(u).strip()
            for u in (data.get("directUrls") or [])
            if str(u).strip().startswith(("http://", "https://"))
        ]
        result = execute_multi_agent_task(
            query,
            explicit_items=items,
            provider=provider,
            enabled_channels=channels or ["search_grounding", "public_b2b"],
            direct_urls=direct_urls,
            headless=bool(data.get("headless", True)),
            deep_detail=bool(data.get("deepDetail", True)),
            max_details_per_product=int(data.get("maxDetailsPerProduct", 2)),
            use_cache=bool(data.get("useCache", True)),
            force_refresh=bool(data.get("forceRefresh", False)),
            cache_ttl_hours=float(data.get("cacheTtlHours", 12.0)),
            persistent_browser=True,
            max_rounds=int(data.get("maxRounds", 2)),
            llm=LLMClient(self.server.key_store),
            history_store=self.server.history_store,
        )
        self._send_json(
            200,
            {
                "ok": True,
                "summaries": result.get("summaries", []),
                "rawCount": len(result.get("raw_offers", [])),
                "detailCount": len(result.get("detail_offers", [])),
                "errors": result.get("worker_errors", []),
                "rounds": result.get("round_num", 1),
                "markdown": result.get("final_markdown", ""),
            },
        )

    def _handle_stream_run(self, data: dict[str, Any]) -> None:
        query = str(data.get("query") or "").strip()
        if not query:
            self._send_json(400, {"error": "请输入采集任务描述"})
            return
        provider = str(data.get("provider") or "qwen")
        if provider not in PROVIDERS:
            provider = "qwen"
        channels = [
            str(c)
            for c in (data.get("channels") or ["search_grounding", "public_b2b"])
            if str(c) in CHANNEL_NAMES
        ]
        if not channels:
            self._send_json(400, {"error": "请至少勾选一个采集智能体渠道"})
            return
        direct_urls = [
            str(u).strip()
            for u in (data.get("directUrls") or [])
            if str(u).strip().startswith(("http://", "https://"))
        ]
        headless = bool(data.get("headless", False))
        deep_detail = bool(data.get("deepDetail", True))
        use_cache = bool(data.get("useCache", True))
        force_refresh = bool(data.get("forceRefresh", False))

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("X-Accel-Buffering", "no")
        self._security_headers()
        self.end_headers()

        write_lock = threading.Lock()
        cancelled = threading.Event()

        def send_sse(event: str, payload: Any) -> bool:
            pkt = (
                f"event: {event}\ndata: "
                + json.dumps(payload, ensure_ascii=False)
                + "\n\n"
            ).encode("utf-8")
            with write_lock:
                if cancelled.is_set():
                    return False
                try:
                    self.wfile.write(pkt)
                    self.wfile.flush()
                    return True
                except OSError:
                    cancelled.set()
                    return False

        def web_gate_handler(info: dict[str, Any]) -> str:
            if cancelled.is_set():
                return "skip"
            waiter = self.server.register_gate(info)
            ok = send_sse("human_gate", {"gateId": waiter.gate_id, **info})
            if not ok:
                self.server.resolve_gate(waiter.gate_id, "skip")
                return "skip"
            waiter.event.wait(timeout=300.0)
            self.server.pending_gates.pop(waiter.gate_id, None)
            return waiter.decision

        try:
            result = execute_multi_agent_task(
                query,
                provider=provider,
                enabled_channels=channels,
                direct_urls=direct_urls,
                headless=headless,
                deep_detail=deep_detail,
                max_details_per_product=2,
                use_cache=use_cache,
                force_refresh=force_refresh,
                persistent_browser=True,
                max_rounds=1 if provider == "ollama" else 2,
                llm=LLMClient(self.server.key_store),
                history_store=self.server.history_store,
                human_gate_handler=web_gate_handler,
                emit=lambda log_entry: send_sse("agent_log", log_entry),
                cancel_check=cancelled.is_set,
            )
            if not cancelled.is_set():
                send_sse(
                    "done",
                    {
                        "summaries": result.get("summaries", []),
                        "rawCount": len(result.get("raw_offers", [])),
                        "detailCount": len(result.get("detail_offers", [])),
                        "errors": result.get("worker_errors", []),
                        "rounds": result.get("round_num", 1),
                        "markdown": result.get("final_markdown", ""),
                    },
                )
        except Exception as exc:
            send_sse("error", {"error": str(exc)})

    def _handle_batch_stream(self, data: dict[str, Any]) -> None:
        """Stream resumable BOM batch execution with item-level SQLite checkpointing."""
        job_id = str(data.get("jobId") or "").strip()
        retry_failed = bool(data.get("retryFailed", False))

        if job_id:
            if retry_failed:
                self.server.history_store.reset_failed_batch_items(job_id)
            job = self.server.history_store.get_batch_job(job_id)
            if not job:
                self._send_json(404, {"error": "未找到对应的批次任务，可能已被删除"})
                return
        else:
            items = data.get("items")
            if not isinstance(items, list) or not items:
                self._send_json(400, {"error": "请提供 jobId 或非空的批量物料 items"})
                return
            title = str(data.get("title") or f"批量核价清单 ({len(items)}项)")
            opts = {
                "provider": str(data.get("provider") or "qwen"),
                "channels": [
                    str(c)
                    for c in (data.get("channels") or ["search_grounding", "public_b2b"])
                    if str(c) in CHANNEL_NAMES
                ]
                or ["search_grounding", "public_b2b"],
                "deepDetail": bool(data.get("deepDetail", True)),
                "useCache": bool(data.get("useCache", True)),
                "forceRefresh": bool(data.get("forceRefresh", False)),
                "headless": bool(data.get("headless", False)),
            }
            job = self.server.history_store.create_batch_job(title, items, opts)
            job_id = job["jobId"]

        # Allow caller to override execution options on resume (e.g. forceRefresh or newly checked channels)
        saved_opts = job.get("options") or {}
        provider = str(data.get("provider") or saved_opts.get("provider") or "qwen")
        if provider not in PROVIDERS:
            provider = "qwen"
        channels = [
            str(c)
            for c in (data.get("channels") or saved_opts.get("channels") or ["search_grounding", "public_b2b"])
            if str(c) in CHANNEL_NAMES
        ] or ["search_grounding", "public_b2b"]
        deep_detail = bool(
            data["deepDetail"] if "deepDetail" in data else saved_opts.get("deepDetail", True)
        )
        use_cache = bool(
            data["useCache"] if "useCache" in data else saved_opts.get("useCache", True)
        )
        force_refresh = bool(
            data["forceRefresh"] if "forceRefresh" in data else saved_opts.get("forceRefresh", False)
        )
        headless = bool(
            data["headless"] if "headless" in data else saved_opts.get("headless", False)
        )

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("X-Accel-Buffering", "no")
        self._security_headers()
        self.end_headers()

        write_lock = threading.Lock()
        cancelled = threading.Event()

        def send_sse(event: str, payload: Any) -> bool:
            pkt = (
                f"event: {event}\ndata: "
                + json.dumps(payload, ensure_ascii=False)
                + "\n\n"
            ).encode("utf-8")
            with write_lock:
                if cancelled.is_set():
                    return False
                try:
                    self.wfile.write(pkt)
                    self.wfile.flush()
                    return True
                except OSError:
                    cancelled.set()
                    return False

        def web_gate_handler(info: dict[str, Any]) -> str:
            if cancelled.is_set():
                return "skip"
            waiter = self.server.register_gate(info)
            ok = send_sse("human_gate", {"gateId": waiter.gate_id, **info})
            if not ok:
                self.server.resolve_gate(waiter.gate_id, "skip")
                return "skip"
            waiter.event.wait(timeout=300.0)
            self.server.pending_gates.pop(waiter.gate_id, None)
            return waiter.decision

        self.server.history_store.set_batch_job_status(job_id, "running")
        send_sse("batch_meta", job)

        llm_client = LLMClient(self.server.key_store)
        pending_items = [it for it in job["items"] if it["status"] == "pending"]

        try:
            for item in pending_items:
                if cancelled.is_set():
                    break
                seq = int(item["seq"])
                pname = str(item["name"])
                send_sse(
                    "batch_item_start",
                    {
                        "jobId": job_id,
                        "seq": seq,
                        "name": pname,
                        "spec": item.get("spec") or "",
                        "unit": item.get("unit") or "元/件",
                        "quantity": item.get("quantity"),
                    },
                )
                try:
                    res = execute_multi_agent_task(
                        f"采集商品报价：{pname} {item.get('spec') or ''}".strip(),
                        explicit_items=[
                            {
                                "name": pname,
                                "spec": item.get("spec") or "",
                                "unit": item.get("unit") or "元/件",
                                "quantity": item.get("quantity"),
                            }
                        ],
                        provider=provider,
                        enabled_channels=channels,
                        headless=headless,
                        deep_detail=deep_detail,
                        max_details_per_product=2,
                        use_cache=use_cache,
                        force_refresh=force_refresh,
                        persistent_browser=True,
                        max_rounds=1 if provider == "ollama" else 2,
                        llm=llm_client,
                        history_store=self.server.history_store,
                        human_gate_handler=web_gate_handler,
                        emit=lambda log_entry: send_sse("agent_log", log_entry),
                        cancel_check=cancelled.is_set,
                    )
                    if cancelled.is_set():
                        break
                    sums = res.get("summaries") or []
                    summary_obj = sums[0] if sums else {
                        "product_name": pname,
                        "target_unit": item.get("unit") or "元/件",
                        "purchase_qty": item.get("quantity"),
                        "offer_count": 0,
                        "offers": [],
                        "notes": "未采集到有效报价",
                    }
                    prog = self.server.history_store.save_batch_item_result(
                        job_id,
                        seq,
                        status="done",
                        summary=summary_obj,
                    )
                    send_sse(
                        "batch_item_done",
                        {"progress": prog, "summary": summary_obj},
                    )
                except Exception as item_exc:
                    if cancelled.is_set():
                        break
                    prog = self.server.history_store.save_batch_item_result(
                        job_id,
                        seq,
                        status="failed",
                        error_text=str(item_exc),
                    )
                    send_sse(
                        "batch_item_error",
                        {"progress": prog, "seq": seq, "name": pname, "error": str(item_exc)},
                    )

            if cancelled.is_set():
                self.server.history_store.set_batch_job_status(job_id, "paused")
            else:
                final_job = self.server.history_store.get_batch_job(job_id)
                send_sse("batch_done", {"job": final_job})
        except Exception as exc:
            self.server.history_store.set_batch_job_status(job_id, "paused")
            send_sse("error", {"error": str(exc)})


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    parser = argparse.ArgumentParser(description="独立多智能体协同采集观察台与 API 服务")
    parser.add_argument(
        "--host",
        type=str,
        default="",
        help="监听地址：默认 127.0.0.1（仅本机），传 0.0.0.0 开启局域网团队共享访问",
    )
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="可选的局域网团队访问口令（留空则读取已加密保存的口令或 HUB_ACCESS_TOKEN）",
    )
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()

    with HubServer(
        args.port,
        host=args.host or None,
        access_token=args.token,
    ) as srv:
        local_url = f"http://127.0.0.1:{srv.server_port}/"
        print(f"Multi-Agent Scraping Hub (Local): {local_url}", flush=True)
        if srv.lan_active:
            lan_urls = srv.get_lan_urls()
            tok_hint = "已启用访问口令保护" if srv.get_active_access_token() else "未设口令（建议在设置中配置团队口令）"
            for u in lan_urls:
                print(f"Multi-Agent Scraping Hub (LAN)  : {u} [{tok_hint}]", flush=True)
        if args.open:
            webbrowser.open(local_url)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
