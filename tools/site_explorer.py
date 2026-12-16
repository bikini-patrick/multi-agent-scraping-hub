"""Autonomous Site Explorer: navigates unknown e-commerce/B2B websites via bounded DOM actions."""

from __future__ import annotations

import time
from typing import Any

from llm_client import LLMClient
from tools.browser_pool import BrowserPool, HumanGateHandler
from tools.dom_cleaner import html_to_compact_blocks

EXPLORER_PLAN_PROMPT = """你是陌生电商与工业品网站自主导航智能体（Autonomous Site Explorer Agent）。
你正在真实浏览器中访问一个未知结构的网页，目标是在该网站上找到目标商品（target_product）的价格列表或商品详情。
输入包含：
- 当前页面 URL、标题与正文摘要（page_preview）
- 当前页面上可交互元素的编号列表（interactive_elements，包含 input 搜索框、button 按钮、a 链接）

请选择下一步唯一动作，严格输出 JSON 对象：
- 若当前页面已经展示了目标商品的多条价格/商品列表，输出：
  {"action": "extract_now", "reason": "当前页已包含目标商品报价"}
- 若需要在某个搜索输入框中输入关键词并回车提交，输出：
  {"action": "search_input", "element_id": 0, "query": "精炼搜索词", "submit_button_id": null, "reason": "在站内搜索框检索"}
- 若需要点击某个分类、搜索按钮、价格排序或高度匹配的商品详情链接，输出：
  {"action": "click", "element_id": 3, "reason": "点击进入商品列表或详情"}
- 若页面完全无关且无搜索入口，输出：
  {"action": "abort", "reason": "该页面无相关商品及搜索入口"}"""

SEARCH_HINTS = ("search", "keyword", "kw", "query", "搜索", "查找", "品名", "型号", "产品", "原料")


def collect_interactive_elements(tab: Any, max_elements: int = 28) -> list[dict[str, Any]]:
    """Collect visible inputs, buttons, and key navigation links from a live DrissionPage tab."""
    elements: list[dict[str, Any]] = []
    idx = 0

    # 1. Text / search inputs
    try:
        inputs = tab.eles("xpath://input[not(@type='hidden' or @type='password' or @type='checkbox' or @type='radio')]")
    except Exception:
        inputs = []
    for inp in inputs[:10]:
        try:
            placeholder = str(inp.attr("placeholder") or "").strip()
            name = str(inp.attr("name") or inp.attr("id") or "").strip()
            aria = str(inp.attr("aria-label") or "").strip()
            elements.append(
                {
                    "id": idx,
                    "tag": "input",
                    "placeholder": placeholder[:50],
                    "name": name[:40],
                    "label": aria[:40],
                    "_ref": inp,
                }
            )
            idx += 1
        except Exception:
            continue

    # 2. Buttons & submit inputs
    try:
        buttons = tab.eles("xpath://button | //input[@type='submit' or @type='button']")
    except Exception:
        buttons = []
    for btn in buttons[:10]:
        try:
            txt = " ".join(str(btn.text or btn.attr("value") or btn.attr("aria-label") or "").split())
            if not txt:
                continue
            elements.append(
                {
                    "id": idx,
                    "tag": "button",
                    "text": txt[:40],
                    "_ref": btn,
                }
            )
            idx += 1
            if idx >= max_elements:
                return elements
        except Exception:
            continue

    # 3. Prominent links (search/sort/product links)
    try:
        links = tab.eles("tag:a")
    except Exception:
        links = []
    for a in links[:60]:
        if idx >= max_elements:
            break
        try:
            txt = " ".join(str(a.text or a.attr("title") or "").split())
            href = str(a.attr("href") or "")
            if len(txt) < 2 or href.startswith(("javascript:", "#")):
                continue
            elements.append(
                {
                    "id": idx,
                    "tag": "a",
                    "text": txt[:50],
                    "href": href[:90],
                    "_ref": a,
                }
            )
            idx += 1
        except Exception:
            continue

    return elements


def find_obvious_search_input(elements: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Fast heuristic: find an unmistakable site search input without spending an LLM call."""
    for el in elements:
        if el.get("tag") != "input":
            continue
        meta = f"{el.get('placeholder', '')} {el.get('name', '')} {el.get('label', '')}".lower()
        if any(h in meta for h in SEARCH_HINTS) or meta.strip() == "q":
            return el
    return None


def explore_unknown_site(
    url: str,
    *,
    product_name: str,
    search_query: str,
    browser_pool: BrowserPool,
    llm: LLMClient,
    provider: str = "qwen",
    max_steps: int = 3,
    gate_handler: HumanGateHandler | None = None,
) -> dict[str, Any]:
    """Open an unknown website and autonomously search/navigate to product listings if needed."""
    steps_taken: list[str] = []

    with browser_pool.domain_tab(url) as tab:
        tab.wait.doc_loaded(timeout=20)
        time.sleep(1.6)

        for step in range(max_steps):
            is_clear, abort_reason = browser_pool.check_tab_gate(
                tab,
                target_url=url,
                channel="direct_url",
                gate_handler=gate_handler,
            )
            if not is_clear:
                return {
                    "ok": False,
                    "gated": True,
                    "url": str(tab.url or url),
                    "reason": abort_reason,
                    "html": "",
                    "steps": steps_taken,
                }

            html_now = str(tab.html or "")
            preview = html_to_compact_blocks(
                html_now, base_url=str(tab.url or url), max_chars=4500
            )
            # Check if current page already shows target product + price symbols
            core_token = product_name.strip().split()[0].lower() if product_name.strip() else ""
            has_product = bool(core_token and core_token in preview.lower())
            has_prices = sum(1 for sym in ("¥", "￥", "元/") if sym in preview) >= 1

            if has_product and has_prices and step > 0:
                steps_taken.append("检测到商品列表与报价已加载，进入结构化抽取")
                break

            elements = collect_interactive_elements(tab)
            if not elements:
                break

            # Step 0 fast-path: if page doesn't show target product + prices yet, and has an obvious search box
            if step == 0 and not (has_product and has_prices):
                fast_inp = find_obvious_search_input(elements)
                if fast_inp is not None:
                    try:
                        ref = fast_inp["_ref"]
                        ref.clear()
                        ref.input(search_query + "\n")
                        steps_taken.append(f"自动定位站内搜索框并输入「{search_query}」回车检索")
                        time.sleep(2.2)
                        # If browser opened search results in a new tab, switch to latest tab
                        latest = tab.browser.latest_tab
                        if latest and latest != tab:
                            tab = latest
                        continue
                    except Exception:
                        pass

            # Ask LLM Explorer to plan the next DOM action
            public_els = [
                {k: v for k, v in e.items() if k != "_ref"} for e in elements
            ]
            plan = llm.chat_json(
                EXPLORER_PLAN_PROMPT,
                {
                    "current_url": str(tab.url or url),
                    "page_title": str(tab.title or ""),
                    "target_product": product_name,
                    "search_query": search_query,
                    "step": step + 1,
                    "page_preview": preview[:3000],
                    "interactive_elements": public_els,
                },
                provider=provider,
            )
            action = str(plan.get("action") or "extract_now")
            if action in ("extract_now", "abort"):
                steps_taken.append(f"导航决策: {action} ({plan.get('reason', '')})")
                break

            el_map = {e["id"]: e for e in elements}
            target_el = el_map.get(plan.get("element_id"))
            if not target_el:
                break

            try:
                if action == "search_input":
                    q_txt = str(plan.get("query") or search_query).strip()
                    ref = target_el["_ref"]
                    ref.clear()
                    sub_btn = el_map.get(plan.get("submit_button_id"))
                    if sub_btn:
                        ref.input(q_txt)
                        sub_btn["_ref"].click()
                    else:
                        ref.input(q_txt + "\n")
                    steps_taken.append(f"站内搜索输入「{q_txt}」")
                    time.sleep(2.2)
                elif action == "click":
                    target_el["_ref"].click()
                    steps_taken.append(
                        f"点击元素「{target_el.get('text') or target_el.get('href', '')}」"
                    )
                    time.sleep(2.0)
                latest = tab.browser.latest_tab
                if latest and latest != tab:
                    tab = latest
            except Exception as exc:
                steps_taken.append(f"交互动作异常已回退直接提取: {exc}")
                break

        for _ in range(2):
            try:
                tab.scroll.down(700)
                time.sleep(0.5)
            except Exception:
                break

        return {
            "ok": True,
            "gated": False,
            "url": str(tab.url or url),
            "title": str(tab.title or ""),
            "html": str(tab.html or ""),
            "reason": "",
            "steps": steps_taken,
        }
