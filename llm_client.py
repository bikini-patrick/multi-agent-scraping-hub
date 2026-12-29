"""Unified OpenAI-compatible LLM client for Qwen and DeepSeek with JSON & Search support."""

from __future__ import annotations

import inspect
import json
import re
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

import httpx
from openai import APIStatusError, OpenAI

from config import HubKeyStore


def extract_json_dict(text: str | dict[str, Any]) -> dict[str, Any]:
    """Robustly parse a JSON object from LLM text output."""
    if isinstance(text, dict):
        return text
    raw = str(text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*```$", "", raw).strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(raw[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("模型未返回有效的 JSON 对象")


_PREVIEW_KV_RE = re.compile(
    r'"(product_name|title|price_text|selected_sku_spec|reason|notes)"\s*:\s*"([^"\\]{1,60})'
)
_PREVIEW_UPRICE_RE = re.compile(r'"unit_price"\s*:\s*(\d+(?:\.\d+)?)')


def format_json_stream_preview(partial_text: str) -> str:
    """Turn a growing partial JSON buffer from an LLM stream into a readable live progress summary."""
    n_chars = len(partial_text)
    matches = _PREVIEW_KV_RE.findall(partial_text)
    if not matches:
        clean_tail = re.sub(r'[\s{}\[\]"]+', " ", partial_text[-48:]).strip()
        return f"流式生成中 ({n_chars} 字)" + (f" · {clean_tail}" if clean_tail else "…")

    snippets: list[str] = []
    last_title = ""
    for k, val in matches[-6:]:
        v = re.sub(r"\[ref_\d+\]", "", val).strip()
        if not v:
            continue
        if k in ("product_name", "title", "selected_sku_spec"):
            last_title = v[:22]
            if last_title not in snippets:
                snippets.append(last_title)
        elif k == "price_text":
            if last_title and snippets and snippets[-1] == last_title:
                snippets[-1] = f"{last_title} ({v[:16]})"
            else:
                snippets.append(v[:18])
        elif k in ("reason", "notes"):
            snippets.append(v[:28])

    uprices = _PREVIEW_UPRICE_RE.findall(partial_text)
    price_hint = f" · 已核定 {len(uprices)} 条单价" if uprices else ""
    joined = " / ".join(snippets[-3:])
    return f"流式输出 ({n_chars} 字){price_hint}" + (f"：{joined}" if joined else "…")


StreamChunkCallback = Callable[[str, str], None]

_OLLAMA_PROBE_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def probe_ollama_server(
    base_url: str,
    timeout: float = 2.5,
    *,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Query an Ollama host's `/api/tags` to check connectivity and list downloaded models."""
    clean_url = (base_url or "http://127.0.0.1:11434").strip().rstrip("/")
    if clean_url.endswith("/v1"):
        clean_url = clean_url[:-3].rstrip("/")

    now_t = time.monotonic()
    if use_cache and clean_url in _OLLAMA_PROBE_CACHE:
        ts, cached_res = _OLLAMA_PROBE_CACHE[clean_url]
        if now_t - ts < 45.0:
            return cached_res

    try:
        # trust_env=False bypasses Windows system HTTP proxies on local/LAN 192.168.x.x requests!
        with httpx.Client(timeout=timeout, trust_env=False) as http:
            resp = http.get(f"{clean_url}/api/tags")
            resp.raise_for_status()
            data = resp.json()
        models = [
            str(m.get("name") or "").strip()
            for m in (data.get("models") or [])
            if isinstance(m, dict)
            and str(m.get("name") or "").strip()
            and "embed" not in str(m.get("name") or "").lower()
        ]
        res = {"online": True, "baseUrl": clean_url, "models": models, "error": ""}
        _OLLAMA_PROBE_CACHE[clean_url] = (now_t, res)
        return res
    except Exception as exc:
        return {
            "online": False,
            "baseUrl": clean_url,
            "models": [],
            "error": f"{type(exc).__name__}: {exc}",
        }


DOMESTIC_DIRECT_LLM_HOSTS = (
    "aliyuncs.com",
    "deepseek.com",
    "127.0.0.1",
    "localhost",
)


def _should_bypass_env_proxy(base_url: str) -> bool:
    """Bypass Windows system HTTP proxies for domestic Chinese cloud LLM APIs & LAN hosts."""
    host = (urlsplit(base_url or "").hostname or "").lower()
    if not host:
        return False
    if any(h in host for h in DOMESTIC_DIRECT_LLM_HOSTS):
        return True
    return host.startswith(("192.168.", "10.", "172."))


class LLMClient:
    """Lightweight OpenAI-compatible client supporting structured JSON and Qwen online search."""

    def __init__(self, key_store: HubKeyStore | None = None) -> None:
        self.key_store = key_store or HubKeyStore()

    def _ollama_chat_json(
        self,
        system_prompt: str,
        content: str,
        *,
        base_url: str,
        model: str,
        temperature: float = 0.1,
        on_chunk: StreamChunkCallback | None = None,
    ) -> dict[str, Any]:
        """Call local/LAN Ollama `/api/chat` with GBNF grammar-enforced JSON, non-thinking mode & NDJSON streaming."""
        clean_base = base_url.rstrip("/")
        if clean_base.endswith("/v1"):
            clean_base = clean_base[:-3].rstrip("/")

        # Verify model availability and gracefully pick best installed model if configured tag isn't pulled yet
        actual_model = model
        probe = probe_ollama_server(clean_base, timeout=3.0)
        if not probe["online"]:
            raise RuntimeError(
                f"无法连接局域网/本地 Ollama 服务 ({clean_base})，请确认目标主机 Ollama 已运行且放行 11434 端口。"
            )
        installed = probe["models"]
        if installed and actual_model not in installed:
            # Prefer qwen2.5:14b -> qwen2.5:7b -> any qwen2.5 -> first available model
            preferred = next(
                (
                    cand
                    for pref in ("qwen2.5:14b", "qwen2.5:7b", "qwen2.5")
                    for cand in installed
                    if pref in cand.lower()
                ),
                installed[0],
            )
            actual_model = preferred

        payload: dict[str, Any] = {
            "model": actual_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            "format": "json",
            "keep_alive": "30m",
            "stream": bool(on_chunk is not None),
            "options": {
                "temperature": temperature,
                "num_ctx": 4096,
                "num_predict": 650,
            },
        }
        # Disable lengthy <think> chains on Qwen3/Qwen3.5/R1 models for fast structured scraping
        if any(k in actual_model.lower() for k in ("qwen3", "r1", "qwq")):
            payload["think"] = False

        # trust_env=False ensures direct Gigabit LAN TCP without routing 192.168.x.x through local HTTP proxies
        with httpx.Client(timeout=180.0, trust_env=False) as http:
            if on_chunk is not None:
                chunks_acc: list[str] = []
                last_emit_t = 0.0
                with http.stream("POST", f"{clean_base}/api/chat", json=payload) as resp:
                    if resp.status_code == 400 and "think" in payload:
                        payload.pop("think", None)
                    else:
                        resp.raise_for_status()
                        for raw_line in resp.iter_lines():
                            line = raw_line.strip()
                            if not line:
                                continue
                            try:
                                pkt = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            delta = str((pkt.get("message") or {}).get("content") or "")
                            if delta:
                                chunks_acc.append(delta)
                                now_t = time.monotonic()
                                if now_t - last_emit_t >= 0.09:
                                    so_far = "".join(chunks_acc)
                                    on_chunk(so_far, format_json_stream_preview(so_far))
                                    last_emit_t = now_t
                        full_txt = "".join(chunks_acc) or "{}"
                        on_chunk(full_txt, format_json_stream_preview(full_txt))
                        return extract_json_dict(full_txt)

            # Non-streaming (or retry after dropping `think` on older Ollama versions)
            payload["stream"] = False
            resp = http.post(f"{clean_base}/api/chat", json=payload)
            if resp.status_code == 400 and "think" in payload:
                payload.pop("think", None)
                resp = http.post(f"{clean_base}/api/chat", json=payload)
            resp.raise_for_status()
            body = resp.json()
            msg_txt = str((body.get("message") or {}).get("content") or "{}")
            if on_chunk is not None:
                on_chunk(msg_txt, format_json_stream_preview(msg_txt))
            return extract_json_dict(msg_txt)

    def chat_json(
        self,
        system_prompt: str,
        user_payload: Any,
        *,
        provider: str = "qwen",
        enable_search: bool = False,
        temperature: float = 0.1,
        on_chunk: StreamChunkCallback | None = None,
    ) -> dict[str, Any]:
        actual_provider = provider
        api_key, base_url, model = self.key_store.get_provider_config(actual_provider)

        content = (
            user_payload
            if isinstance(user_payload, str)
            else json.dumps(user_payload, ensure_ascii=False)
        )

        if actual_provider == "ollama":
            return self._ollama_chat_json(
                system_prompt,
                content,
                base_url=base_url,
                model=model,
                temperature=temperature,
                on_chunk=on_chunk,
            )

        # If online search is requested, prefer Qwen if Qwen key is configured.
        if enable_search and actual_provider != "qwen":
            qwen_key, qwen_url, qwen_model = self.key_store.get_provider_config("qwen")
            if qwen_key:
                actual_provider, api_key, base_url, model = (
                    "qwen",
                    qwen_key,
                    qwen_url,
                    qwen_model,
                )
            else:
                enable_search = False

        if not api_key:
            # Fallback to the other cloud provider if configured
            alt = "deepseek" if actual_provider == "qwen" else "qwen"
            alt_key, alt_url, alt_model = self.key_store.get_provider_config(alt)
            if alt_key:
                actual_provider, api_key, base_url, model = (
                    alt,
                    alt_key,
                    alt_url,
                    alt_model,
                )
                if actual_provider != "qwen":
                    enable_search = False
            else:
                raise RuntimeError(
                    f"未配置 {provider} API Key，请在面板设置中填入云端密钥，或切换为局域网 Ollama 模型。"
                )

        bypass_proxy = _should_bypass_env_proxy(base_url)
        http_cli = httpx.Client(timeout=90.0, trust_env=not bypass_proxy)
        client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=90.0,
            max_retries=1,
            http_client=http_cli,
        )

        try:
            return self._chat_json_with_openai(
                client,
                system_prompt,
                content,
                actual_provider=actual_provider,
                model=model,
                enable_search=enable_search,
                temperature=temperature,
                on_chunk=on_chunk,
            )
        finally:
            http_cli.close()

    def _chat_json_with_openai(
        self,
        client: OpenAI,
        system_prompt: str,
        content: str,
        *,
        actual_provider: str,
        model: str,
        enable_search: bool,
        temperature: float,
        on_chunk: StreamChunkCallback | None,
    ) -> dict[str, Any]:

        if enable_search and actual_provider == "qwen":
            # DashScope online search attempts with graceful fallback
            search_Attempts = [
                {
                    "enable_thinking": False,
                    "enable_search": True,
                    "search_options": {"forced_search": True, "enable_source": True},
                },
                {"enable_thinking": False, "enable_search": True},
            ]
            last_exc: Exception | None = None
            for extra in search_Attempts:
                try:
                    if on_chunk is not None:
                        stream_s = client.chat.completions.create(
                            model="qwen-plus" if "vl" in model else model,
                            messages=[
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": content},
                            ],
                            temperature=temperature,
                            extra_body=extra,
                            stream=True,
                        )
                        s_chunks: list[str] = []
                        last_t = 0.0
                        for pkt in stream_s:
                            if not pkt.choices:
                                continue
                            dt = pkt.choices[0].delta.content or ""
                            if not dt:
                                continue
                            s_chunks.append(dt)
                            nt = time.monotonic()
                            if nt - last_t >= 0.09:
                                sf = "".join(s_chunks)
                                on_chunk(sf, format_json_stream_preview(sf))
                                last_t = nt
                        full_s = "".join(s_chunks) or "{}"
                        on_chunk(full_s, format_json_stream_preview(full_s))
                        return extract_json_dict(full_s)

                    resp = client.chat.completions.create(
                        model="qwen-plus" if "vl" in model else model,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": content},
                        ],
                        temperature=temperature,
                        extra_body=extra,
                    )
                    msg = resp.choices[0].message.content or "{}"
                    return extract_json_dict(msg)
                except APIStatusError as exc:
                    last_exc = exc
                    if exc.status_code in (400, 404):
                        continue
                    raise
            if last_exc:
                raise last_exc

        extra_body = {"enable_thinking": False} if actual_provider == "qwen" else None
        if on_chunk is not None:
            stream = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": content},
                ],
                temperature=temperature,
                response_format={"type": "json_object"},
                extra_body=extra_body,
                stream=True,
            )
            chunks: list[str] = []
            last_emit_t = 0.0
            for pkt in stream:
                if not pkt.choices:
                    continue
                delta = pkt.choices[0].delta.content or ""
                if not delta:
                    continue
                chunks.append(delta)
                now_t = time.monotonic()
                if now_t - last_emit_t >= 0.09:
                    so_far = "".join(chunks)
                    on_chunk(so_far, format_json_stream_preview(so_far))
                    last_emit_t = now_t
            full_msg = "".join(chunks) or "{}"
            on_chunk(full_msg, format_json_stream_preview(full_msg))
            return extract_json_dict(full_msg)

        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            temperature=temperature,
            response_format={"type": "json_object"},
            extra_body=extra_body,
        )
        msg = resp.choices[0].message.content or "{}"
        return extract_json_dict(msg)

    def qwen_search_with_sources(
        self,
        system_prompt: str,
        user_payload: Any,
        *,
        temperature: float = 0.1,
        on_chunk: StreamChunkCallback | None = None,
        on_sources: Callable[[list[dict[str, Any]]], None] | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Call DashScope native generation API (with SSE streaming when on_chunk is set) to preserve search_results URLs."""
        api_key, base_url, model = self.key_store.get_provider_config("qwen")
        if not api_key:
            raise RuntimeError("未配置 Qwen API Key")

        parts = urlsplit(base_url)
        host_root = f"{parts.scheme}://{parts.netloc}" if parts.netloc else "https://dashscope.aliyuncs.com"
        native_url = f"{host_root}/api/v1/services/aigc/text-generation/generation"
        search_model = "qwen-plus" if ("vl" in model or not model) else model
        content = (
            user_payload
            if isinstance(user_payload, str)
            else json.dumps(user_payload, ensure_ascii=False)
        )

        params: dict[str, Any] = {
            "result_format": "message",
            "temperature": temperature,
            "enable_thinking": False,
            "enable_search": True,
            "search_options": {
                "forced_search": True,
                "enable_source": True,
                "enable_citation": True,
                "citation_format": "[ref_<number>]",
            },
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        if on_chunk is not None:
            params["incremental_output"] = True
            headers["X-DashScope-SSE"] = "enable"
            body_sse = {
                "model": search_model,
                "input": {
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": content},
                    ]
                },
                "parameters": params,
            }
            chunks_acc: list[str] = []
            search_results_sse: list[dict[str, Any]] = []
            notified_sources = False
            last_emit_t = 0.0

            with httpx.Client(
                timeout=90.0,
                trust_env=not _should_bypass_env_proxy(native_url),
            ) as http:
                with http.stream("POST", native_url, headers=headers, json=body_sse) as resp:
                    if resp.status_code != 200:
                        parsed = self.chat_json(
                            system_prompt,
                            user_payload,
                            provider="qwen",
                            enable_search=True,
                            on_chunk=on_chunk,
                        )
                        return parsed, []
                    for raw_line in resp.iter_lines():
                        line = raw_line.strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str:
                            continue
                        try:
                            evt = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        out_obj = evt.get("output") or {}
                        s_res = (out_obj.get("search_info") or {}).get("search_results")
                        if isinstance(s_res, list) and s_res:
                            search_results_sse = s_res
                            if not notified_sources and on_sources is not None:
                                notified_sources = True
                                on_sources(search_results_sse)
                        ch_list = out_obj.get("choices") or []
                        delta_txt = (
                            ch_list[0].get("message", {}).get("content", "")
                            if ch_list
                            else out_obj.get("text", "")
                        )
                        if delta_txt:
                            chunks_acc.append(str(delta_txt))
                            now_t = time.monotonic()
                            if now_t - last_emit_t >= 0.09:
                                so_far = "".join(chunks_acc)
                                on_chunk(so_far, format_json_stream_preview(so_far))
                                last_emit_t = now_t

            full_sse_text = "".join(chunks_acc) or "{}"
            on_chunk(full_sse_text, format_json_stream_preview(full_sse_text))
            return extract_json_dict(full_sse_text), search_results_sse

        body = {
            "model": search_model,
            "input": {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": content},
                ]
            },
            "parameters": params,
        }
        with httpx.Client(
            timeout=90.0,
            trust_env=not _should_bypass_env_proxy(native_url),
        ) as http:
            resp = http.post(native_url, headers=headers, json=body)
        if resp.status_code != 200:
            # Fallback to compatible mode if custom proxy does not expose native path
            parsed = self.chat_json(
                system_prompt, user_payload, provider="qwen", enable_search=True
            )
            return parsed, []

        data = resp.json()
        output = data.get("output") or {}
        choices = output.get("choices") or []
        msg_text = (
            choices[0].get("message", {}).get("content", "{}")
            if choices
            else output.get("text", "{}")
        )
        search_results = (output.get("search_info") or {}).get("search_results") or []
        return extract_json_dict(msg_text), search_results


def chat_json_compat(
    llm: Any,
    system_prompt: str,
    user_payload: Any,
    *,
    provider: str = "qwen",
    enable_search: bool = False,
    temperature: float = 0.1,
    on_chunk: StreamChunkCallback | None = None,
) -> dict[str, Any]:
    """Invoke `llm.chat_json` passing `on_chunk` when supported by the implementation."""
    if on_chunk is not None:
        try:
            sig = inspect.signature(llm.chat_json)
            if "on_chunk" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                return llm.chat_json(
                    system_prompt,
                    user_payload,
                    provider=provider,
                    enable_search=enable_search,
                    temperature=temperature,
                    on_chunk=on_chunk,
                )
        except (TypeError, ValueError):
            pass
    return llm.chat_json(
        system_prompt,
        user_payload,
        provider=provider,
        enable_search=enable_search,
        temperature=temperature,
    )
