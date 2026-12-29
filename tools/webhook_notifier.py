"""Multi-platform Webhook notifier supporting WeCom (企业微信), DingTalk (钉钉), Feishu (飞书) & Custom JSON."""

from __future__ import annotations

import base64
import hashlib
import hmac
import time
from typing import Any
from urllib.parse import quote_plus, urlsplit, urlunsplit

import httpx

from config import detect_lan_ipv4_addresses
from schemas import now_iso

PLATFORM_LABELS: dict[str, str] = {
    "wecom": "企业微信机器人",
    "dingtalk": "钉钉群机器人",
    "feishu": "飞书群机器人",
    "custom": "自定义 Webhook",
}

DOMESTIC_IM_DOMAINS = (
    "weixin.qq.com",
    "dingtalk.com",
    "feishu.cn",
)


def detect_webhook_platform(url: str, explicit_platform: str = "auto") -> str:
    """Identify target IM webhook protocol from explicit choice or URL hostname."""
    plat = (explicit_platform or "auto").strip().lower()
    if plat in ("wecom", "dingtalk", "feishu", "custom"):
        return plat
    host = (urlsplit(url or "").hostname or "").lower()
    if "qyapi.weixin.qq.com" in host or "weixin.qq.com" in host:
        return "wecom"
    if "dingtalk.com" in host:
        return "dingtalk"
    if "feishu.cn" in host or "larksuite.com" in host:
        return "feishu"
    return "custom"


def mask_webhook_url(url: str) -> str:
    """Mask sensitive webhook token/key segments for safe UI display."""
    cleaned = (url or "").strip()
    if not cleaned:
        return ""
    try:
        parts = urlsplit(cleaned)
        if not parts.scheme or not parts.netloc:
            return "****"
        if parts.query:
            tail = parts.query[-4:] if len(parts.query) >= 4 else "****"
            return f"{parts.scheme}://{parts.netloc}{parts.path}?****{tail}"
        segs = [s for s in parts.path.split("/") if s]
        if segs:
            last = segs[-1]
            masked_last = ("****" + last[-4:]) if len(last) > 6 else "****"
            prefix = "/".join(segs[:-1])
            new_path = f"/{prefix}/{masked_last}" if prefix else f"/{masked_last}"
            return f"{parts.scheme}://{parts.netloc}{new_path}"
        return f"{parts.scheme}://{parts.netloc}/****"
    except Exception:
        return "****"


def validate_webhook_target(url: str, *, blocked_local_port: int | None = None) -> str:
    """Validate webhook URL format and block accidental self-recursion onto HubServer's own port."""
    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError("Webhook 地址不能为空")
    parts = urlsplit(cleaned)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("Webhook 地址必须是以 http:// 或 https:// 开头的有效 URL")
    local_hosts = {"127.0.0.1", "localhost", "::1", "0.0.0.0", *detect_lan_ipv4_addresses()}
    if (
        blocked_local_port
        and parts.hostname in local_hosts
        and parts.port == blocked_local_port
    ):
        raise ValueError("Webhook 地址不能指向采集中枢自身监听端口")
    return cleaned


def _sign_dingtalk_url(url: str, secret: str, timestamp_ms: int | None = None) -> str:
    ts = str(timestamp_ms if timestamp_ms is not None else int(time.time() * 1000))
    str_to_sign = f"{ts}\n{secret}"
    mac = hmac.new(
        secret.encode("utf-8"),
        str_to_sign.encode("utf-8"),
        digestmod=hashlib.sha256,
    ).digest()
    sign = quote_plus(base64.b64encode(mac))
    parts = urlsplit(url)
    sep = "&" if parts.query else ""
    new_query = f"{parts.query}{sep}timestamp={ts}&sign={sign}"
    return urlunsplit((parts.scheme, parts.netloc, parts.path, new_query, parts.fragment))


def _sign_feishu_payload(secret: str, timestamp_sec: int | None = None) -> tuple[str, str]:
    ts = str(timestamp_sec if timestamp_sec is not None else int(time.time()))
    str_to_sign = f"{ts}\n{secret}"
    mac = hmac.new(str_to_sign.encode("utf-8"), digestmod=hashlib.sha256).digest()
    return ts, base64.b64encode(mac).decode("utf-8")


def _truncate_utf8_bytes(text: str, max_bytes: int = 3800) -> str:
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    clipped = raw[: max_bytes - 30].decode("utf-8", errors="ignore")
    return clipped + "\n> ...(内容过长已截断)"


def build_webhook_request(
    url: str,
    *,
    title: str,
    markdown_body: str,
    platform: str = "auto",
    secret: str = "",
    severity: str = "normal",
    anomalies: list[dict[str, Any]] | None = None,
    summaries: list[dict[str, Any]] | None = None,
) -> tuple[str, str, dict[str, Any]]:
    """Construct `(resolved_platform, final_url, json_payload)` for the target webhook."""
    resolved = detect_webhook_platform(url, platform)
    clean_secret = (secret or "").strip()
    final_url = url.strip()

    if resolved == "wecom":
        full_md = _truncate_utf8_bytes(f"### {title}\n{markdown_body}", max_bytes=3900)
        payload: dict[str, Any] = {
            "msgtype": "markdown",
            "markdown": {"content": full_md},
        }
        return resolved, final_url, payload

    if resolved == "dingtalk":
        if clean_secret:
            final_url = _sign_dingtalk_url(final_url, clean_secret)
        payload = {
            "msgtype": "markdown",
            "markdown": {
                "title": title[:60],
                "text": f"### {title}\n\n{markdown_body}",
            },
        }
        return resolved, final_url, payload

    if resolved == "feishu":
        header_tpl = (
            "red"
            if severity == "rise"
            else ("green" if severity == "drop" else "turquoise")
        )
        payload = {
            "msg_type": "interactive",
            "card": {
                "header": {
                    "template": header_tpl,
                    "title": {"tag": "plain_text", "content": title[:80]},
                },
                "elements": [
                    {"tag": "markdown", "content": markdown_body[:4000]},
                ],
            },
        }
        if clean_secret:
            ts, sign = _sign_feishu_payload(clean_secret)
            payload["timestamp"] = ts
            payload["sign"] = sign
        return resolved, final_url, payload

    # Custom JSON webhook (for n8n / ERP / Bark / internal services)
    payload = {
        "event": "watchlist_price_patrol",
        "title": title,
        "severity": severity,
        "markdown": markdown_body,
        "anomalies": anomalies or [],
        "summaries": summaries or [],
        "timestamp": now_iso(),
    }
    return resolved, final_url, payload


def send_webhook_notification(
    url: str,
    *,
    title: str,
    markdown_body: str,
    platform: str = "auto",
    secret: str = "",
    severity: str = "normal",
    anomalies: list[dict[str, Any]] | None = None,
    summaries: list[dict[str, Any]] | None = None,
    blocked_local_port: int | None = None,
    timeout: float = 12.0,
) -> dict[str, Any]:
    """Deliver price alert or patrol digest to WeCom / DingTalk / Feishu / Custom Webhook."""
    checked_url = validate_webhook_target(url, blocked_local_port=blocked_local_port)
    resolved, final_url, payload = build_webhook_request(
        checked_url,
        title=title,
        markdown_body=markdown_body,
        platform=platform,
        secret=secret,
        severity=severity,
        anomalies=anomalies,
        summaries=summaries,
    )
    label = PLATFORM_LABELS.get(resolved, resolved)
    host = (urlsplit(final_url).hostname or "").lower()
    bypass_proxy = any(d in host for d in DOMESTIC_IM_DOMAINS) or host in (
        "127.0.0.1",
        "localhost",
    )

    try:
        with httpx.Client(timeout=timeout, trust_env=not bypass_proxy) as client:
            resp = client.post(
                final_url,
                headers={"Content-Type": "application/json; charset=utf-8"},
                json=payload,
            )
    except httpx.HTTPError as exc:
        return {
            "ok": False,
            "platform": resolved,
            "platformLabel": label,
            "detail": f"{label}网络请求失败: {type(exc).__name__}",
        }

    if resp.status_code >= 400:
        return {
            "ok": False,
            "platform": resolved,
            "platformLabel": label,
            "detail": f"{label}返回 HTTP {resp.status_code}: {resp.text[:160]}",
        }

    # Check IM-specific JSON business error codes (WeCom/DingTalk `errcode`, Feishu `code`)
    try:
        data = resp.json()
    except ValueError:
        data = {}

    if isinstance(data, dict):
        if resolved in ("wecom", "dingtalk") and int(data.get("errcode", 0) or 0) != 0:
            return {
                "ok": False,
                "platform": resolved,
                "platformLabel": label,
                "detail": f"{label}推送被拒 (errcode={data.get('errcode')}): {data.get('errmsg', '')}",
            }
        if resolved == "feishu":
            f_code = data.get("code", data.get("StatusCode", 0))
            if int(f_code or 0) != 0:
                return {
                    "ok": False,
                    "platform": resolved,
                    "platformLabel": label,
                    "detail": f"{label}推送被拒 (code={f_code}): {data.get('msg') or data.get('StatusMessage', '')}",
                }

    return {
        "ok": True,
        "platform": resolved,
        "platformLabel": label,
        "detail": f"已成功推送至{label}",
    }
