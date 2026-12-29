"""Clean raw HTML into token-efficient text while preserving product URLs and tables."""

from __future__ import annotations

import re
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup

NOISE_TAGS = (
    "script",
    "style",
    "noscript",
    "svg",
    "canvas",
    "iframe",
    "footer",
    "header",
    "nav",
    "aside",
    "meta",
    "link",
)

_SPLIT_PRICE_FIX_RE = re.compile(r"([¥￥])\s*(\d+)\s*\.\s*(\d{1,4})")


def decode_html_bytes(raw_bytes: bytes, declared_encoding: str | None = None) -> str:
    """Safely decode UTF-8 or GBK/GB18030 HTML responses without mojibake."""
    if not raw_bytes:
        return ""
    head_ascii = raw_bytes[:2048].decode("ascii", errors="ignore").lower()
    if any(cs in head_ascii for cs in ("charset=gb2312", "charset=gbk", "charset=gb18030", 'charset="gb')):
        return raw_bytes.decode("gb18030", errors="replace")
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        if declared_encoding:
            try:
                return raw_bytes.decode(declared_encoding)
            except (LookupError, UnicodeDecodeError):
                pass
        return raw_bytes.decode("gb18030", errors="replace")


def valid_http_url(url: str) -> str:
    cleaned = str(url or "").strip()
    if not cleaned:
        return ""
    if cleaned.startswith("//"):
        cleaned = "https:" + cleaned
    if cleaned.startswith(("http://", "https://")):
        try:
            parts = urlsplit(cleaned)
            if parts.hostname:
                return cleaned
        except ValueError:
            return ""
    return ""


def html_to_compact_blocks(
    html: str,
    *,
    base_url: str = "",
    max_chars: int = 18000,
) -> str:
    """Convert raw HTML into compact, link-preserving text blocks for LLM extraction."""
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(NOISE_TAGS):
        tag.decompose()

    # Inline meaningful anchor hrefs so the LLM can extract real product URLs
    seen_hrefs: set[str] = set()
    for a in soup.find_all("a", href=True):
        # Prefer direct target URL attributes (e.g. 360 Search data-mdurl) over tracking redirects
        raw_href = str(a.get("data-mdurl") or a.get("href") or "").strip()
        if not raw_href or raw_href.startswith(("javascript:", "#", "mailto:", "tel:")):
            continue
        full_url = valid_http_url(urljoin(base_url, raw_href) if base_url else raw_href)
        if not full_url:
            continue
        # Trim tracking query bloat while keeping key IDs
        label = " ".join(a.get_text(" ", strip=True).split())
        if len(label) < 2:
            title_attr = " ".join(
                str(a.get("title") or a.get("aria-label") or "").split()
            )
            if len(title_attr) >= 2:
                label = title_attr
            elif any(
                d in full_url
                for d in ("detail.1688.com/offer/", "item.taobao.com", "detail.tmall.com", "item.jd.com")
            ):
                label = "商品详情链接"
            else:
                continue
        short_url = _trim_tracking_params(full_url)
        if short_url not in seen_hrefs or len(label) >= 6:
            seen_hrefs.add(short_url)
            a.replace_with(f" [{label}]({short_url}) ")

    # Preserve table rows on single lines for quote tables (e.g. 生意社 / B2B price lists)
    for tr in soup.find_all("tr"):
        cells = [
            " ".join(td.get_text(" ", strip=True).split())
            for td in tr.find_all(["th", "td"])
        ]
        cells = [c for c in cells if c]
        if cells:
            tr.replace_with("\n| " + " | ".join(cells) + " |\n")

    raw_text = soup.get_text("\n", strip=True)
    lines: list[str] = []
    for line in raw_text.splitlines():
        compact = re.sub(r"\s+", " ", line).strip()
        compact = _SPLIT_PRICE_FIX_RE.sub(r"\1\2.\3", compact)
        if not compact:
            continue
        if lines and lines[-1] == compact:
            continue
        lines.append(compact)

    joined = "\n".join(lines)
    if len(joined) <= max_chars:
        return joined
    # If page has long top navigation/category menus before the main data table, keep top context + price/table lines
    head_budget = max_chars // 2
    head_part = joined[:head_budget]
    tail_lines = [
        ln
        for ln in joined[head_budget:].splitlines()
        if ("|" in ln or _PRICE_SIGNAL_RE.search(ln))
    ]
    if tail_lines:
        tail_part = "\n".join(tail_lines)[: max_chars - head_budget - 2]
        return f"{head_part}\n{tail_part}"[:max_chars]
    return joined[:max_chars]


def _trim_tracking_params(url: str) -> str:
    """Keep essential product query params (id, offerId, skuId) and drop huge tracking strings."""
    if len(url) <= 160 or "?" not in url:
        return url
    base, _, query = url.partition("?")
    kept = []
    for pair in query.split("&"):
        key = pair.split("=", 1)[0].lower()
        if key in {"id", "offerid", "skuid", "spuno", "item_id", "itemid", "q", "keyword"}:
            kept.append(pair)
    return f"{base}?{'&'.join(kept)}" if kept else base


_PRICE_SIGNAL_RE = re.compile(
    r"(?:[¥￥]\s*\d|\d+(?:,\d{3})*(?:\.\d+)?\s*元|RMB\s*\d|CNY\s*\d|\d+(?:\.\d+)?\s*/\s*(?:吨|t|kg|千克|公斤|袋|包|桶|件|个|斤))",
    re.IGNORECASE,
)


def extract_price_dense_blocks(cleaned_text: str, *, max_chars: int = 2000) -> str:
    """Keep only lines containing real price digits (plus their immediate title/link context).

    Cuts prompt tokens by ~80% for older local GPUs (like Maxwell Quadro M4000) and returns ''
    when a scraped page contains zero price signals at all.
    """
    if not cleaned_text:
        return ""
    lines = [ln.strip() for ln in cleaned_text.splitlines() if ln.strip()]
    kept: list[str] = []
    added_idx: set[int] = set()
    price_hits = 0

    for idx, ln in enumerate(lines):
        if ln.startswith("=== 来源:"):
            kept.append(ln)
            added_idx.add(idx)
            continue
        if _PRICE_SIGNAL_RE.search(ln):
            price_hits += 1
            # Include immediate preceding line if it holds a title or markdown link
            if idx > 0 and (idx - 1) not in added_idx and not lines[idx - 1].startswith("=== 来源:"):
                kept.append(lines[idx - 1][:220])
                added_idx.add(idx - 1)
            if idx not in added_idx:
                kept.append(ln[:280])
                added_idx.add(idx)
            # Include immediate following line if current line has price but link is on next line
            if (
                "](" not in ln
                and idx + 1 < len(lines)
                and "](" in lines[idx + 1]
                and (idx + 1) not in added_idx
            ):
                kept.append(lines[idx + 1][:220])
                added_idx.add(idx + 1)

        if sum(len(x) + 1 for x in kept) >= max_chars:
            break

    if price_hits == 0:
        return ""
    return "\n".join(kept)[:max_chars]
