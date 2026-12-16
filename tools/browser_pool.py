"""Persistent, per-domain concurrent DrissionPage browser pool with Human-in-the-Loop."""

from __future__ import annotations

import json
import logging
import os
import shutil
import socket
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from config import BROWSER_PROFILE_DIR, DATA_DIR, _dpapi_transform

log = logging.getLogger(__name__)

SAVED_COOKIE_DOMAINS = (
    "1688.com",
    "taobao.com",
    "tmall.com",
    "alibaba.com",
    "aliyun.com",
    "mmstat.com",
    "jd.com",
    "3.cn",
)

ALLOWED_CDP_COOKIE_KEYS = {
    "name",
    "value",
    "url",
    "domain",
    "path",
    "secure",
    "httpOnly",
    "sameSite",
    "expires",
}

PLATFORM_COOKIE_ROOTS: dict[str, tuple[str, ...]] = {
    "1688": ("1688.com", "alibaba.com"),
    "taobao": ("taobao.com", "tmall.com", "aliyun.com", "mmstat.com"),
    "jd": ("jd.com", "3.cn"),
}


def _allocate_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def sanitize_cookies_for_cdp(raw_cookies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter raw Chromium cookies to target e-commerce domains and valid CDP CookieParam fields."""
    cleaned: list[dict[str, Any]] = []
    for c in raw_cookies:
        if not isinstance(c, dict):
            continue
        name = str(c.get("name") or "").strip()
        domain = str(c.get("domain") or "").strip()
        if not name or not domain:
            continue
        low_dom = domain.lower().lstrip(".")
        if not any(low_dom == d or low_dom.endswith("." + d) for d in SAVED_COOKIE_DOMAINS):
            continue
        item = {
            k: v
            for k, v in c.items()
            if k in ALLOWED_CDP_COOKIE_KEYS and v is not None
        }
        exp = item.get("expires")
        if isinstance(exp, (int, float)):
            if exp <= 0:
                # Session cookies (like Alibaba cookie2 / __cn_logon__ / _tb_token_):
                # omit `expires` or extend slightly so Chromium keeps them across restarts!
                # Extending session auth cookies by 7 days prevents Chromium from purging them on window close,
                # while servers still validate token freshness normally.
                item["expires"] = time.time() + 7 * 86400
        else:
            item.pop("expires", None)
        if item.get("sameSite") not in ("Strict", "Lax", "None"):
            item.pop("sameSite", None)
        if item.get("sameSite") == "None" and not item.get("secure"):
            item.pop("sameSite", None)
        if name.startswith("__Secure-"):
            item["secure"] = True
        if name.startswith("__Host-"):
            # RFC 6265bis / CDP CookieParam: __Host- cookies must specify url, secure=True, path="/", and NO domain.
            item["secure"] = True
            item["path"] = "/"
            item["url"] = f"https://{low_dom}/"
            item.pop("domain", None)
        cleaned.append(item)
    return cleaned


class CookieVault:
    """DPAPI-encrypted persistent cookie vault surviving browser window closes and restarts."""

    def __init__(self, vault_path: Path | None = None) -> None:
        self.path = vault_path or (DATA_DIR / "cookies_vault.bin")
        self._lock = threading.RLock()

    def load(self) -> list[dict[str, Any]]:
        with self._lock:
            if not self.path.exists():
                return []
            try:
                raw = _dpapi_transform(self.path.read_bytes(), decrypt=True)
                data = json.loads(raw.decode("utf-8"))
                if not isinstance(data, list):
                    return []
                now = time.time()
                return [
                    c
                    for c in data
                    if isinstance(c, dict)
                    and not (
                        isinstance(c.get("expires"), (int, float))
                        and 0 < float(c["expires"]) <= now
                    )
                ]
            except Exception as exc:
                log.warning("Failed to load cookie vault: %s", exc)
                return []

    def merge_and_save(self, live_cookies: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Merge newly authenticated platform cookies without wiping existing platforms on browser close."""
        sanitized_new = sanitize_cookies_for_cdp(live_cookies)
        if not sanitized_new:
            return self.load()

        new_status = evaluate_cookies_login_state(sanitized_new)
        # Only overwrite a platform's cookies in the vault when that platform is actively logged in!
        logged_platforms = {
            plat for plat, info in new_status.items() if info.get("loggedIn")
        }
        if not logged_platforms:
            return self.load()

        active_roots = tuple(
            d for p in logged_platforms for d in PLATFORM_COOKIE_ROOTS.get(p, ())
        )

        def _cookie_host(c: dict[str, Any]) -> str:
            dom = str(c.get("domain") or "").lower().lstrip(".")
            if dom:
                return dom
            return (urlsplit(str(c.get("url") or "")).hostname or "").lower()

        with self._lock:
            existing = self.load()
            # Keep existing cookies for platforms NOT in active_roots
            merged: dict[tuple[str, str, str], dict[str, Any]] = {}
            for c in existing:
                dom = _cookie_host(c)
                if not any(dom == r or dom.endswith("." + r) for r in active_roots):
                    key = (dom, str(c.get("path", "/")), str(c.get("name")))
                    merged[key] = c
            # Add fresh cookies for logged-in platforms
            for c in sanitized_new:
                dom = _cookie_host(c)
                if any(dom == r or dom.endswith("." + r) for r in active_roots):
                    key = (dom, str(c.get("path", "/")), str(c.get("name")))
                    merged[key] = c

            final_list = list(merged.values())
            self.path.parent.mkdir(parents=True, exist_ok=True)
            enc = _dpapi_transform(
                json.dumps(final_list, ensure_ascii=False).encode("utf-8"),
                decrypt=False,
            )
            self.path.write_bytes(enc)
            return final_list

    def clear(self, platform: str = "") -> None:
        with self._lock:
            if not platform or not self.path.exists():
                self.path.unlink(missing_ok=True)
                return
            roots = PLATFORM_COOKIE_ROOTS.get(platform, ())
            kept = []
            for c in self.load():
                dom = str(c.get("domain") or "").lower().lstrip(".") or (
                    urlsplit(str(c.get("url") or "")).hostname or ""
                ).lower()
                if not any(dom == r or dom.endswith("." + r) for r in roots):
                    kept.append(c)
            if not kept:
                self.path.unlink(missing_ok=True)
            else:
                enc = _dpapi_transform(
                    json.dumps(kept, ensure_ascii=False).encode("utf-8"),
                    decrypt=False,
                )
                self.path.write_bytes(enc)

PLATFORM_LOGIN_ENTRIES: dict[str, dict[str, str]] = {
    "1688": {
        "label": "1688 批发",
        "login_url": "https://login.1688.com/member/signin.htm?Done=https%3A%2F%2Fwww.1688.com%2F",
        "home_url": "https://www.1688.com/",
        "domain": "1688.com",
    },
    "taobao": {
        "label": "淘宝 / 天猫",
        "login_url": "https://login.taobao.com/member/login.jhtml?redirectURL=https%3A%2F%2Fwww.taobao.com%2F",
        "home_url": "https://www.taobao.com/",
        "domain": "taobao.com",
    },
    "jd": {
        "label": "京东",
        "login_url": "https://passport.jd.com/new/login.aspx?ReturnUrl=https%3A%2F%2Fwww.jd.com%2F",
        "home_url": "https://www.jd.com/",
        "domain": "jd.com",
    },
}


def _decode_cookie_nick(raw_val: str) -> str:
    if not raw_val:
        return ""
    txt = unquote(raw_val)
    if "\\u" in txt:
        try:
            txt = txt.encode("utf-8").decode("unicode_escape")
        except Exception:
            pass
    return txt.strip()[:30]


def evaluate_cookies_login_state(cookies: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Determine login status per platform from Chromium domain cookies."""
    by_plat: dict[str, dict[str, str]] = {"1688": {}, "taobao": {}, "jd": {}}
    for c in cookies:
        if not isinstance(c, dict):
            continue
        dom = str(c.get("domain") or c.get("url") or "").lower()
        name = str(c.get("name") or "")
        val = str(c.get("value") or "")
        if not name or not val:
            continue
        if "1688.com" in dom:
            by_plat["1688"][name] = val
        if "taobao.com" in dom or "tmall.com" in dom:
            by_plat["taobao"][name] = val
        if "jd.com" in dom:
            by_plat["jd"][name] = val

    c1688 = by_plat["1688"]
    ok_1688 = (
        c1688.get("__cn_logon__") == "true"
        or bool(c1688.get("unb"))
        or bool(c1688.get("munb"))
        or bool(c1688.get("_nk_") and c1688.get("cookie2"))
    )
    nick_1688 = _decode_cookie_nick(
        c1688.get("lid") or c1688.get("_nk_") or c1688.get("tracknick") or ""
    )

    ctb = by_plat["taobao"]
    ok_tb = (
        bool(ctb.get("unb"))
        or (ctb.get("_l_g_") and bool(ctb.get("_nk_") or ctb.get("lgc")))
        or bool(ctb.get("lgc") and ctb.get("cookie2") and ctb.get("uc1"))
    )
    nick_tb = _decode_cookie_nick(
        ctb.get("lgc") or ctb.get("_nk_") or ctb.get("tracknick") or ""
    )

    cjd = by_plat["jd"]
    ok_jd = bool(cjd.get("thor") or cjd.get("pt_key") or (cjd.get("pin") and cjd.get("unick")))
    nick_jd = _decode_cookie_nick(cjd.get("unick") or cjd.get("pin") or "")

    return {
        "1688": {"loggedIn": bool(ok_1688), "nick": nick_1688 if ok_1688 else ""},
        "taobao": {"loggedIn": bool(ok_tb), "nick": nick_tb if ok_tb else ""},
        "jd": {"loggedIn": bool(ok_jd), "nick": nick_jd if ok_jd else ""},
    }

HumanGateHandler = Callable[[dict[str, Any]], str]

LOGIN_HOST_PATTERNS = (
    "login.1688.com",
    "login.taobao.com",
    "login.tmall.com",
    "passport.jd.com",
    "safe.jd.com",
    "member.1688.com/member/signin",
)

GATE_URL_PATTERNS = (
    "sec.1688.com",
    "punish",
    "baxia",
    "rgv587",
    "captcha",
    "verify",
)

GATE_TEXT_PATTERNS = (
    "拖动下方滑块",
    "滑动验证",
    "请完成安全验证",
    "人机验证",
    "访问被拒绝",
    "请先登录",
    "扫码登录",
)


def domain_bucket(url: str) -> str:
    """Group subdomains into a single rate-limit bucket (e.g. s.1688.com & detail.1688.com -> 1688.com)."""
    host = (urlsplit(url).hostname or "default").lower()
    for root in ("1688.com", "taobao.com", "tmall.com", "jd.com", "baidu.com"):
        if host == root or host.endswith("." + root):
            return "taobao.com" if root == "tmall.com" else root
    parts = host.split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else host


def find_local_chromium_binary() -> str | None:
    """Locate Chrome or Edge executable on Windows so DrissionPage works out of the box."""
    env_path = os.getenv("CHROME_PATH", "").strip()
    if env_path and Path(env_path).exists():
        return env_path
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    for binary in ("chrome", "msedge", "chromium"):
        found = shutil.which(binary)
        if found:
            return found
    return None


def detect_human_gate(url: str, title: str, snippet: str) -> tuple[bool, str]:
    """Detect whether the current page requires human login or human verification.

    Strictly read-only detection: NEVER solves, clicks, or bypasses any gate.
    """
    low_url = (url or "").lower()
    low_title = (title or "").lower()
    head_text = (snippet or "")[:1500]

    for pat in LOGIN_HOST_PATTERNS:
        if pat in low_url:
            return True, f"站点要求账号登录（检测到跳转至 {pat}）"

    for pat in GATE_URL_PATTERNS:
        if pat in low_url:
            return True, f"站点触发了访问安全验证页面（URL 包含 {pat}）"

    if any(k in low_title for k in ("登录", "安全验证", "验证码", "访问受限")):
        return True, f"页面标题提示需要人工登录或验证（{title}）"

    if len(head_text) < 700:
        for pat in GATE_TEXT_PATTERNS:
            if pat in head_text:
                return True, f"页面提示「{pat}」，需人工在浏览器窗口完成操作"

    return False, ""


class BrowserPool:
    """Persistent local Chromium manager supporting parallel tabs across distinct domains."""

    def __init__(
        self,
        *,
        profile_dir: Path | None = None,
        vault_path: Path | None = None,
        headless: bool = False,
        min_interval_sec: float = 1.8,
        human_gate_handler: HumanGateHandler | None = None,
        persistent: bool = False,
    ) -> None:
        self.profile_dir = (profile_dir or BROWSER_PROFILE_DIR).resolve()
        self.cookie_vault = CookieVault(vault_path)
        self.headless = headless
        self.min_interval_sec = min_interval_sec
        self.human_gate_handler = human_gate_handler
        self.persistent = persistent

        self._cdp_lock = threading.RLock()
        self._domain_meta_lock = threading.Lock()
        self._domain_locks: dict[str, threading.RLock] = {}
        self._domain_last_nav: dict[str, float] = {}
        self._page: Any = None
        self._watcher_active = False

    def _get_domain_lock(self, bucket: str) -> threading.RLock:
        with self._domain_meta_lock:
            lock = self._domain_locks.get(bucket)
            if lock is None:
                lock = threading.RLock()
                self._domain_locks[bucket] = lock
            return lock

    def _pace_domain(self, bucket: str) -> None:
        with self._domain_meta_lock:
            last = self._domain_last_nav.get(bucket, 0.0)
        elapsed = time.monotonic() - last
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)

    def _mark_domain_nav(self, bucket: str) -> None:
        with self._domain_meta_lock:
            self._domain_last_nav[bucket] = time.monotonic()

    def _is_page_alive(self) -> bool:
        if self._page is None:
            return False
        try:
            _ = self._page.tabs_count
            return True
        except Exception:
            self._page = None
            return False

    def _sync_live_cookies_to_vault(self) -> list[dict[str, Any]]:
        """Snapshot live authenticated cookies into DPAPI CookieVault."""
        with self._cdp_lock:
            if not self._is_page_alive():
                return self.cookie_vault.load()
            try:
                live = list(self._page.cookies(all_domains=True, all_info=True) or [])
            except Exception:
                return self.cookie_vault.load()
        return self.cookie_vault.merge_and_save(live)

    def _restore_vault_cookies_into_browser(self, page: Any) -> None:
        """Inject DPAPI-persisted cookies (including session tokens) into newly launched Chromium."""
        saved = self.cookie_vault.load()
        if not saved:
            return
        try:
            page.browser._run_cdp("Storage.setCookies", cookies=saved)
        except Exception:
            # Fallback to per-cookie injection so a single non-standard cookie never blocks auth restoration
            for ck in saved:
                try:
                    page.browser._run_cdp("Storage.setCookies", cookies=[ck])
                except Exception as exc:
                    log.debug("Skipped single cookie %s on restore: %s", ck.get("name"), exc)

    def _start_login_cookie_watcher(self) -> None:
        """Background daemon thread syncing newly logged-in cookies every 1s before user closes Chrome."""
        with self._cdp_lock:
            if self._watcher_active:
                return
            self._watcher_active = True

        def _watch_loop() -> None:
            try:
                while True:
                    time.sleep(1.0)
                    with self._cdp_lock:
                        if not self._is_page_alive():
                            break
                    self._sync_live_cookies_to_vault()
            finally:
                with self._cdp_lock:
                    self._watcher_active = False

        threading.Thread(target=_watch_loop, daemon=True, name="cookie-vault-sync").start()

    def _ensure_browser(self) -> Any:
        with self._cdp_lock:
            if self._is_page_alive():
                return self._page
            from DrissionPage import ChromiumOptions, ChromiumPage
            from DrissionPage._base.chromium import Chromium

            # Clean any dead singleton entries in DrissionPage's internal cache
            for bid, inst in list(Chromium._BROWSERS.items()):
                try:
                    _ = inst.tabs_count
                except Exception:
                    Chromium._BROWSERS.pop(bid, None)

            self.profile_dir.mkdir(parents=True, exist_ok=True)
            last_err: Exception | None = None
            for attempt in range(2):
                co = ChromiumOptions()
                # CRITICAL: NEVER call co.auto_port(True), because DrissionPage's auto_port
                # overwrites user_data_path with a random %TEMP% folder!
                co.auto_port(False)
                co.set_local_port(_allocate_free_port())
                co.set_user_data_path(str(self.profile_dir))
                binary = find_local_chromium_binary()
                if binary:
                    co.set_browser_path(binary)
                if self.headless:
                    co.headless(True)
                co.set_argument("--disable-blink-features=AutomationControlled")
                co.set_argument("--no-first-run")
                try:
                    self._page = ChromiumPage(addr_or_opts=co)
                    self._restore_vault_cookies_into_browser(self._page)
                    return self._page
                except Exception as exc:
                    last_err = exc
                    time.sleep(0.8)
            raise RuntimeError(f"无法启动本地浏览器: {last_err}")

    def check_tab_gate(
        self,
        tab: Any,
        *,
        target_url: str,
        channel: str,
        gate_handler: HumanGateHandler | None = None,
    ) -> tuple[bool, str]:
        """Verify tab is not on a login/CAPTCHA gate; pause for human action if needed.

        Returns (is_clear, abort_reason).
        """
        handler = gate_handler or self.human_gate_handler
        current_url = str(tab.url or target_url)
        title = str(tab.title or "")
        body_ele = tab.ele("tag:body", timeout=1.5)
        plain_preview = str(body_ele.text if body_ele else "")

        gated, reason = detect_human_gate(current_url, title, plain_preview)
        if not gated:
            return True, ""

        if self.headless or handler is None:
            return (
                False,
                reason
                + "（当前为无头或非交互模式，已安全停止，未尝试绕过；请使用可见浏览器模式手动登录/验证）",
            )

        action = handler(
            {
                "channel": channel,
                "target_url": target_url,
                "current_url": current_url,
                "title": title,
                "reason": reason,
            }
        )
        if action != "continue":
            return False, f"用户选择跳过人工验证/登录（{reason}）"

        time.sleep(1.5)
        current_url = str(tab.url or target_url)
        title = str(tab.title or "")
        body_ele = tab.ele("tag:body", timeout=1.5)
        plain_preview = str(body_ele.text if body_ele else "")
        still_gated, reason2 = detect_human_gate(current_url, title, plain_preview)
        if still_gated:
            return False, f"页面仍处于待登录或验证状态（{reason2}），已跳过"
        # User just logged in manually during scraping -> persist cookies immediately!
        self._sync_live_cookies_to_vault()
        return True, ""

    @contextmanager
    def domain_tab(self, url: str):
        """Open a working tab under the target domain's concurrency lock and close tab on exit."""
        bucket = domain_bucket(url)
        dlock = self._get_domain_lock(bucket)
        with dlock:
            self._pace_domain(bucket)
            page = self._ensure_browser()
            with self._cdp_lock:
                tab = page.new_tab(url)
            try:
                yield tab
            finally:
                self._mark_domain_nav(bucket)
                with self._cdp_lock:
                    try:
                        if page.tabs_count > 1:
                            tab.close()
                    except Exception:
                        pass

    def fetch_rendered_page(
        self,
        url: str,
        *,
        channel: str,
        scroll_steps: int = 2,
        wait_sec: float = 1.8,
        click_sku_label: str = "",
        gate_handler: HumanGateHandler | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Navigate to a URL in a per-domain rate-limited tab and return rendered HTML."""
        if on_progress:
            on_progress(f"正在打开网页标签：{url[:64]}…")
        with self.domain_tab(url) as tab:
            tab.wait.doc_loaded(timeout=20)
            if on_progress:
                t_preview = str(tab.title or "").strip()[:22]
                on_progress(
                    f"文档已响应{f'（{t_preview}）' if t_preview else ''}，等待动态组件渲染…"
                )
            time.sleep(wait_sec)

            is_clear, abort_reason = self.check_tab_gate(
                tab,
                target_url=url,
                channel=channel,
                gate_handler=gate_handler,
            )
            if not is_clear:
                return {
                    "ok": False,
                    "gated": True,
                    "url": str(tab.url or url),
                    "title": str(tab.title or ""),
                    "reason": abort_reason,
                    "html": "",
                }

            # Optional read-only SKU option tab switch on detail pages when requested
            if click_sku_label:
                if on_progress:
                    on_progress(f"检测到多规格，正在切换大货规格「{click_sku_label}」…")
                try:
                    for sel in (
                        "[class*='sku-item']",
                        "[class*='prop-item']",
                        "[data-sku-id]",
                        ".J_TSaleProp li",
                    ):
                        matched = False
                        for el in (tab.eles(f"css:{sel}", timeout=0.6) or [])[:20]:
                            txt = str(el.text or "").strip()
                            if txt and click_sku_label.lower() in txt.lower():
                                el.click(by_js=True)
                                time.sleep(0.55)
                                matched = True
                                break
                        if matched:
                            break
                except Exception:
                    pass

            total_scrolls = max(0, scroll_steps)
            for idx_s in range(total_scrolls):
                if on_progress:
                    on_progress(f"正在滚动加载动态商品区块 ({idx_s + 1}/{total_scrolls})…")
                tab.scroll.down(700)
                time.sleep(0.5)

            html_out = str(tab.html or "")
            final_url = str(tab.url or url)
            final_title = str(tab.title or "")

        # Persist any sliding-session cookie refresh after page visit
        self._sync_live_cookies_to_vault()
        return {
            "ok": True,
            "gated": False,
            "url": final_url,
            "title": final_title,
            "html": html_out,
            "reason": "",
        }

    def open_login_window(self, platform: str) -> dict[str, Any]:
        """Open or focus a visible browser tab for the user to log into 1688 / Taobao / JD."""
        meta = PLATFORM_LOGIN_ENTRIES.get(platform)
        if not meta:
            raise ValueError(f"不支持的登录平台: {platform}")
        with self._cdp_lock:
            if self.headless and self._is_page_alive():
                self._sync_live_cookies_to_vault()
                self.close(force=True)
            self.headless = False
            page = self._ensure_browser()

            statuses = self.get_login_statuses(ensure_open=False)
            already_ok = statuses["platforms"].get(platform, {}).get("loggedIn", False)
            target_url = meta["home_url"] if already_ok else meta["login_url"]

            tab = page.new_tab(target_url)
            try:
                tab.set.activate()
            except Exception:
                pass
            self._start_login_cookie_watcher()
            return {
                "ok": True,
                "platform": platform,
                "label": meta["label"],
                "url": target_url,
                "alreadyLoggedIn": already_ok,
            }

    def get_login_statuses(self, *, ensure_open: bool = False) -> dict[str, Any]:
        """Inspect live browser cookies AND persisted DPAPI CookieVault."""
        with self._cdp_lock:
            alive = self._is_page_alive()
            if not alive and ensure_open:
                self._ensure_browser()
                alive = self._is_page_alive()

            if alive:
                merged_cookies = self._sync_live_cookies_to_vault()
                return {
                    "browserOpen": True,
                    "profileSaved": True,
                    "platforms": evaluate_cookies_login_state(merged_cookies),
                }

            vault_cookies = self.cookie_vault.load()
            return {
                "browserOpen": False,
                "profileSaved": bool(vault_cookies) or (self.profile_dir / "Default").exists(),
                "platforms": evaluate_cookies_login_state(vault_cookies),
            }

    def clear_saved_login(self, platform: str = "") -> dict[str, Any]:
        """Clear saved cookies from DPAPI vault (and active browser if open)."""
        self.cookie_vault.clear(platform)
        with self._cdp_lock:
            if self._is_page_alive():
                try:
                    self._page.set.cookies.clear()
                except Exception:
                    pass
        return self.get_login_statuses(ensure_open=False)

    def close(self, *, force: bool = False) -> None:
        if self._is_page_alive():
            self._sync_live_cookies_to_vault()
        if self.persistent and not force:
            return
        with self._cdp_lock:
            if self._page is not None:
                try:
                    self._page.quit()
                except Exception:
                    pass
                self._page = None


_SHARED_POOL_LOCK = threading.Lock()
_SHARED_POOL: BrowserPool | None = None


def get_shared_browser_pool(*, headless: bool = False) -> BrowserPool:
    """Return a persistent singleton BrowserPool so Chrome/Edge stays warm across tasks."""
    global _SHARED_POOL
    with _SHARED_POOL_LOCK:
        if _SHARED_POOL is not None and _SHARED_POOL.headless != headless:
            _SHARED_POOL.close(force=True)
            _SHARED_POOL = None
        if _SHARED_POOL is None:
            _SHARED_POOL = BrowserPool(headless=headless, persistent=True)
        return _SHARED_POOL
