"""Isolated configuration and Windows DPAPI key storage for Multi-Agent Hub."""

from __future__ import annotations

import ctypes
import logging
import os
import socket
import sqlite3
from contextlib import closing
from ctypes import wintypes
from pathlib import Path

HUB_ROOT = Path(__file__).resolve().parent
DATA_DIR = HUB_ROOT / "data"
BROWSER_PROFILE_DIR = HUB_ROOT / ".browser_profile"

log = logging.getLogger(__name__)

PROVIDERS: dict[str, dict[str, str]] = {
    "qwen": {
        "env_key": "DASHSCOPE_API_KEY",
        "base_url_env": "QWEN_BASE_URL",
        "default_base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model_env": "QWEN_MODEL",
        "default_model": "qwen-plus",
        "label": "通义千问 Qwen",
    },
    "deepseek": {
        "env_key": "DEEPSEEK_API_KEY",
        "base_url_env": "DEEPSEEK_BASE_URL",
        "default_base_url": "https://api.deepseek.com",
        "model_env": "DEEPSEEK_MODEL",
        "default_model": "deepseek-chat",
        "label": "DeepSeek",
    },
    "ollama": {
        "env_key": "OLLAMA_API_KEY",
        "base_url_env": "OLLAMA_BASE_URL",
        "default_base_url": "http://127.0.0.1:11434",
        "model_env": "OLLAMA_MODEL",
        "default_model": "qwen2.5:7b",
        "label": "Ollama 局域网/本地",
    },
}


def load_dotenv_if_exists(dotenv_path: Path | None = None) -> None:
    path = dotenv_path or (HUB_ROOT / ".env")
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


class _Blob(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_ubyte))]


def _dpapi_transform(data: bytes, *, decrypt: bool = False) -> bytes:
    if os.name != "nt":
        return data
    crypt = ctypes.WinDLL("crypt32", use_last_error=True)
    free = ctypes.WinDLL("kernel32").LocalFree
    free.argtypes = [ctypes.c_void_p]
    free.restype = ctypes.c_void_p
    raw = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    src, dst = _Blob(len(raw), raw), _Blob()
    fn = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    ptr = ctypes.POINTER(_Blob)
    fn.argtypes = [
        ptr,
        ctypes.c_void_p,
        ptr,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ptr,
    ]
    fn.restype = wintypes.BOOL
    try:
        if not fn(ctypes.byref(src), None, None, None, None, 1, ctypes.byref(dst)):
            raise ctypes.WinError(ctypes.get_last_error())
        return ctypes.string_at(dst.data, dst.size)
    finally:
        ctypes.memset(raw, 0, len(raw))
        if dst.data:
            ctypes.memset(dst.data, 0, dst.size)
            free(dst.data)


def detect_lan_ipv4_addresses() -> list[str]:
    """Discover non-loopback IPv4 addresses of this host (primary outbound NIC first)."""
    ips: list[str] = []

    def _add(cand: str) -> None:
        ip = (cand or "").strip()
        if (
            not ip
            or ip.startswith("127.")
            or ip.startswith("169.254.")
            or ip == "0.0.0.0"
            or ":" in ip
        ):
            return
        if ip not in ips:
            ips.append(ip)

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            _add(s.getsockname()[0])
    except OSError:
        pass

    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            addr = info[4][0]
            if isinstance(addr, str):
                _add(addr)
    except OSError:
        pass

    # Prioritize standard office/home LAN subnets (192.168.x.x) ahead of WSL/Hyper-V (.1) or TUN virtual adapters
    def _ip_rank(ip: str) -> tuple[int, int]:
        ends_dot_one = 1 if ip.endswith(".1") else 0
        if ip.startswith("192.168."):
            return (0, ends_dot_one)
        if ip.startswith("10."):
            return (1, ends_dot_one)
        return (2, ends_dot_one)

    ips.sort(key=_ip_rank)
    return ips


class HubKeyStore:
    """Isolated SQLite + DPAPI key store for Multi-Agent Hub."""

    def __init__(self, db_path: Path | None = None) -> None:
        load_dotenv_if_exists()
        self.path = db_path or (DATA_DIR / "hub_settings.sqlite3")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS api_keys ("
                "provider TEXT PRIMARY KEY, encrypted BLOB NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS hub_prefs ("
                "pref_key TEXT PRIMARY KEY, pref_val TEXT NOT NULL)"
            )

    def get_prefs(self) -> dict[str, str]:
        with closing(sqlite3.connect(self.path)) as db:
            return {
                str(k): str(v)
                for k, v in db.execute("SELECT pref_key, pref_val FROM hub_prefs")
            }

    def save_prefs(self, prefs: dict[str, str]) -> None:
        allowed = {
            "ollama_base_url",
            "ollama_model",
            "monitor_config_json",
            "lan_share_enabled",
        }
        rows = [
            (k, str(v).strip()[:4000])
            for k, v in prefs.items()
            if k in allowed and isinstance(v, str) and str(v).strip()
        ]
        if rows:
            with closing(sqlite3.connect(self.path)) as db, db:
                db.executemany(
                    "INSERT OR REPLACE INTO hub_prefs (pref_key, pref_val) VALUES (?, ?)",
                    rows,
                )

    def save_secret(self, secret_name: str, value: str) -> None:
        """Encrypt and persist a sensitive secret (such as a Webhook URL, signing key, or LAN access token) via Windows DPAPI."""
        allowed_secrets = {
            "monitor_webhook_url",
            "monitor_webhook_secret",
            "lan_access_token",
        }
        if secret_name not in allowed_secrets:
            raise ValueError(f"不支持的密钥项: {secret_name}")
        cleaned = (value or "").strip()
        with closing(sqlite3.connect(self.path)) as db, db:
            if not cleaned:
                db.execute("DELETE FROM api_keys WHERE provider=?", (secret_name,))
                return
            if len(cleaned) > 2048:
                raise ValueError(f"{secret_name} 长度超出限制")
            enc = _dpapi_transform(cleaned.encode("utf-8"), decrypt=False)
            db.execute(
                "INSERT OR REPLACE INTO api_keys (provider, encrypted) VALUES (?, ?)",
                (secret_name, enc),
            )

    def load_secret(self, secret_name: str) -> str:
        """Load and decrypt a DPAPI-protected secret."""
        env_map = {
            "monitor_webhook_url": "HUB_WEBHOOK_URL",
            "monitor_webhook_secret": "HUB_WEBHOOK_SECRET",
            "lan_access_token": "HUB_ACCESS_TOKEN",
        }
        val = os.getenv(env_map.get(secret_name, ""), "").strip()
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                "SELECT encrypted FROM api_keys WHERE provider=?",
                (secret_name,),
            ).fetchone()
        if row and row[0]:
            try:
                dec = _dpapi_transform(row[0], decrypt=True).decode("utf-8").strip()
                if dec:
                    val = dec
            except (OSError, UnicodeDecodeError) as exc:
                log.warning("Failed to decrypt secret %s: %s", secret_name, exc)
        return val

    def load_all(self) -> dict[str, str]:
        keys: dict[str, str] = {}
        for provider, meta in PROVIDERS.items():
            env_val = os.getenv(meta["env_key"], "").strip()
            if env_val:
                keys[provider] = env_val
        with closing(sqlite3.connect(self.path)) as db:
            for provider, blob in db.execute(
                "SELECT provider, encrypted FROM api_keys"
            ):
                if provider not in PROVIDERS:
                    continue
                try:
                    val = _dpapi_transform(blob, decrypt=True).decode("ascii").strip()
                    if val:
                        keys[provider] = val
                except (OSError, UnicodeDecodeError) as exc:
                    log.warning("Failed to decrypt hub key for %s: %s", provider, exc)
        return keys

    def save(self, updates: dict[str, str]) -> None:
        rows = []
        for provider, value in updates.items():
            if provider not in PROVIDERS or not isinstance(value, str):
                continue
            cleaned = value.strip()
            if not cleaned:
                continue
            if len(cleaned) > 2048 or not all("!" <= c <= "~" for c in cleaned):
                raise ValueError(f"{provider} API Key 格式无效")
            rows.append((provider, _dpapi_transform(cleaned.encode("ascii"))))
        if rows:
            with closing(sqlite3.connect(self.path)) as db, db:
                db.executemany(
                    "INSERT OR REPLACE INTO api_keys (provider, encrypted) VALUES (?, ?)",
                    rows,
                )

    def get_provider_config(self, provider: str) -> tuple[str, str, str]:
        if provider not in PROVIDERS:
            raise ValueError(f"不支持的模型服务: {provider}")
        meta = PROVIDERS[provider]
        if provider == "ollama":
            prefs = self.get_prefs()
            raw_url = (
                prefs.get("ollama_base_url")
                or os.getenv(meta["base_url_env"], "")
                or meta["default_base_url"]
            ).strip().rstrip("/")
            # Strip trailing /v1 if user pasted OpenAI-style URL so native /api/chat & /api/tags always resolve cleanly
            if raw_url.endswith("/v1"):
                raw_url = raw_url[:-3].rstrip("/")
            model = (
                prefs.get("ollama_model")
                or os.getenv(meta["model_env"], "")
                or meta["default_model"]
            ).strip()
            return "ollama", raw_url, model
        keys = self.load_all()
        api_key = keys.get(provider, "")
        base_url = os.getenv(meta["base_url_env"], meta["default_base_url"]).rstrip("/")
        model = os.getenv(meta["model_env"], meta["default_model"]).strip()
        return api_key, base_url, model
