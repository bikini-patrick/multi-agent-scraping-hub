"""Comprehensive offline unit & integration tests for Multi-Agent Scraping Hub v2."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
from urllib.request import Request, urlopen

HUB_DIR = Path(__file__).resolve().parent.parent
if str(HUB_DIR) not in sys.path:
    sys.path.insert(0, str(HUB_DIR))

from agents.verifier import (
    apply_quantity_tier,
    check_moq_compatibility,
    filter_price_outliers,
)
from agents.worker_browser import build_browser_url
from config import HubKeyStore
from graph import HubRuntime, build_scraping_graph
from mcp_server import handle_rpc_request
from schemas import HubState, ProductSummary, SubTask, VerifiedOffer
from storage_hub import QuoteHistoryStore
from tools.browser_pool import BrowserPool, detect_human_gate, domain_bucket
from tools.dom_cleaner import decode_html_bytes, html_to_compact_blocks
from tools.hybrid_extractors import (
    extract_1688_search_cards,
    extract_detail_signals,
    extract_jd_search_cards,
    extract_taobao_search_cards,
)
from tools.site_explorer import explore_unknown_site, find_obvious_search_input
from web_server import HubServer


class FakeLLM:
    """Deterministic fake LLM driving Supervisor, Workers, Detail Inspector, and Verifier."""

    def __init__(self, key_store: HubKeyStore) -> None:
        self.key_store = key_store
        self.calls: list[str] = []

    def chat_json(
        self,
        system_prompt: str,
        user_payload: Any,
        *,
        provider: str = "qwen",
        enable_search: bool = False,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        data = (
            json.loads(user_payload)
            if isinstance(user_payload, str)
            else user_payload
        )
        if "Supervisor Agent" in system_prompt:
            self.calls.append(f"supervisor_r{data.get('round')}")
            if data.get("round") == 1:
                return {
                    "products": [
                        {
                            "product_name": "PP T30S",
                            "target_spec": "注塑级",
                            "target_unit": "元/kg",
                            "purchase_qty": 500.0,
                            "purchase_scale": "bulk_wholesale",
                            "channel_queries": {
                                "search_grounding": "PP T30S 价格",
                                "public_b2b": "聚丙烯 T30S",
                                "browser_1688": "PP T30S",
                            },
                        },
                        {
                            "product_name": "特种氟橡胶",
                            "target_spec": "耐高温",
                            "target_unit": "元/kg",
                            "purchase_qty": 10.0,
                            "purchase_scale": "small_wholesale",
                            "channel_queries": {
                                "search_grounding": "特种氟橡胶初查无果词",
                                "public_b2b": "特种氟橡胶初查无果词",
                            },
                        },
                    ]
                }
            return {
                "products": [
                    {
                        "product_name": "特种氟橡胶",
                        "target_spec": "耐高温",
                        "target_unit": "元/kg",
                        "purchase_qty": 10.0,
                        "purchase_scale": "small_wholesale",
                        "channel_queries": {
                            "search_grounding": "FKM 氟橡胶生胶 报价",
                            "public_b2b": "FKM 氟橡胶生胶",
                        },
                    }
                ]
            }

        if "Worker Search Agent" in system_prompt:
            q = str(data.get("search_query", ""))
            self.calls.append("worker_search")
            if "初查无果词" in q:
                return {"offers": []}
            if "FKM" in q:
                return {
                    "offers": [
                        {
                            "platform_label": "化工网",
                            "title": "FKM 26型氟橡胶生胶",
                            "price_text": "¥185/kg",
                            "price_cny": 185.0,
                            "unit": "kg",
                            "spec": "25kg/箱",
                            "url": "https://example.com/fkm-1",
                        }
                    ]
                }
            return {
                "offers": [
                    {
                        "platform_label": "1688公开页",
                        "title": "中石化 PP T30S 拉丝注塑级",
                        "price_text": "¥250/袋",
                        "price_cny": 250.0,
                        "unit": "袋",
                        "spec": "",
                        "moq": "2袋起批",
                        "url": "https://detail.1688.com/offer/1001.html",
                    },
                    {
                        "platform_label": "某异常商家",
                        "title": "PP T30S 防拍专链",
                        "price_text": "¥9999/kg",
                        "price_cny": 9999.0,
                        "unit": "kg",
                        "spec": "防拍",
                        "url": "https://example.com/outlier",
                    },
                ]
            }

        if "Worker Public Web Agent" in system_prompt:
            self.calls.append("worker_public")
            if data.get("target_product") == "特种氟橡胶":
                return {"offers": []}
            return {
                "offers": [
                    {
                        "platform_label": "生意社",
                        "title": "聚丙烯 PP T30S 现货基准价",
                        "price_text": "7800元/吨",
                        "price_cny": 7800.0,
                        "unit": "吨",
                        "spec": "国标优等品",
                        "url": "https://www.100ppi.com/price/pp-1.html",
                    },
                    {
                        "platform_label": "公开B2B",
                        "title": "镇海炼化 PP T30S 颗粒",
                        "price_text": "¥8.20/kg",
                        "price_cny": 8.2,
                        "unit": "kg",
                        "spec": "25kg装",
                        "url": "https://www.bing.com/search?q=pp",
                    },
                ]
            }

        if "Verifier Agent" in system_prompt:
            self.calls.append(f"verifier_{data.get('product_name')}")
            cands = data.get("candidates") or []
            verified = []
            for c in cands:
                title = str(c.get("title") or "")
                eff_price = float(c.get("effective_price_cny") or 0)
                unit = str(c.get("unit") or "")
                net_kg = c.get("net_weight_kg")
                if unit == "吨":
                    uprice = eff_price / 1000.0
                    reason = f"{eff_price}元/吨 ÷ 1000 = {uprice}元/kg"
                elif isinstance(net_kg, (int, float)) and net_kg > 0 and unit in ("袋", "包"):
                    uprice = eff_price / float(net_kg)
                    reason = f"详情深采 {eff_price}元 ÷ {net_kg}kg = {uprice}元/kg"
                elif unit == "袋":
                    uprice = eff_price / 25.0
                    reason = f"{eff_price}元 ÷ 25kg = {uprice}元/kg"
                else:
                    uprice = eff_price
                    reason = "按元/kg直接核定"
                verified.append(
                    {
                        "id": c["id"],
                        "unit_price": uprice,
                        "unit": "元/kg",
                        "spec": c.get("spec") or "",
                        "confidence": "high",
                        "reason": reason + f" ({title[:10]})",
                    }
                )
            return {"verified": verified, "notes": "跨渠道核价完成"}

        return {}


class MultiAgentHubV2Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmp_dir = Path(self.tmp.name)
        self.db_path = self.tmp_dir / "hub_settings.sqlite3"
        self.quotes_db = self.tmp_dir / "quotes_cache.sqlite3"
        self.store = HubKeyStore(self.db_path)
        self.store.save({"qwen": "sk-test-qwen-key"})
        self.history_store = QuoteHistoryStore(self.quotes_db)

    def test_1688_gbk_url_encoding_and_gbk_html_decoding(self) -> None:
        t_1688 = SubTask(
            task_id="t1",
            product_name="滑石粉",
            channel="browser_1688",
            search_query="滑石粉",
        )
        _, url_1688 = build_browser_url(t_1688)
        self.assertIn("keywords=%BB%AC%CA%AF%B7%DB", url_1688)
        self.assertNotIn("%E6%BB%91", url_1688)

        gbk_bytes = '<html><meta charset="gbk"><body>滑石粉 1250目 报价</body></html>'.encode(
            "gbk"
        )
        self.assertIn("滑石粉 1250目 报价", decode_html_bytes(gbk_bytes))

    def test_dom_cleaner_and_compliant_human_gate(self) -> None:
        raw_html = """
        <html><head><script>var s=1;</script></head><body>
            <a href="https://detail.1688.com/offer/888.html?spm=a261y.9999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999" title="PP T30S 聚丙烯原料"></a>
            <table><tr><td>T30S</td><td>7850元/吨</td></tr></table>
        </body></html>
        """
        cleaned = html_to_compact_blocks(raw_html, base_url="https://s.1688.com")
        self.assertIn("[PP T30S 聚丙烯原料](https://detail.1688.com/offer/888.html)", cleaned)
        self.assertIn("| T30S | 7850元/吨 |", cleaned)

        gated, _ = detect_human_gate("https://login.1688.com/signin", "登录", "")
        self.assertTrue(gated)

    def test_per_domain_bucket_and_persistent_browser_pool(self) -> None:
        self.assertEqual(domain_bucket("https://s.1688.com/selloffer/x"), "1688.com")
        self.assertEqual(domain_bucket("https://detail.1688.com/offer/1.html"), "1688.com")
        self.assertEqual(domain_bucket("https://search.jd.com/Search"), "jd.com")
        self.assertEqual(domain_bucket("https://detail.tmall.com/item.htm"), "taobao.com")

        pool = BrowserPool(persistent=True)
        lock_1688 = pool._get_domain_lock("1688.com")
        lock_jd = pool._get_domain_lock("jd.com")
        self.assertIsNot(lock_1688, lock_jd)

        fake_page = MagicMock()
        pool._page = fake_page
        pool.close(force=False)
        fake_page.quit.assert_not_called()
        pool.close(force=True)
        fake_page.quit.assert_called_once()

    def test_hybrid_zero_token_dom_extractors_and_detail_signals(self) -> None:
        html_1688 = """
        <div class="card">
            <a href="https://detail.1688.com/offer/556677.html" title="中石化 PP T30S 聚丙烯颗粒"></a>
            <span>¥215.00</span><span>2袋起批</span>
        </div>
        <div class="card">
            <a href="https://detail.1688.com/offer/556688.html" title="镇海炼化 PP T30S 注塑级"></a>
            <span>¥220.00</span><span>10袋起批</span>
        </div>
        """
        cards_1688 = extract_1688_search_cards(html_1688)
        self.assertEqual(len(cards_1688), 2)
        self.assertEqual(cards_1688[0]["price_cny"], 215.0)
        self.assertEqual(cards_1688[0]["moq"], "2袋起批")
        self.assertEqual(cards_1688[0]["extraction_method"], "hybrid_dom")

        html_jd = """
        <li class="gl-item" data-sku="10001234">
            <div class="p-name"><a><em>304不锈钢保温杯 500ml</em></a></div>
            <div class="p-price"><i>39.90</i></div>
            <div class="p-shop"><a>京东自营旗舰店</a></div>
        </li>
        """
        cards_jd = extract_jd_search_cards(html_jd)
        self.assertEqual(len(cards_jd), 1)
        self.assertEqual(cards_jd[0]["price_cny"], 39.9)
        self.assertEqual(cards_jd[0]["url"], "https://item.jd.com/10001234.html")

        html_tb = """
        <div class="item">
            <a href="//item.taobao.com/item.htm?id=998877" title="304保温杯便携水杯"></a>
            <span>¥29.80</span>
        </div>
        """
        cards_tb = extract_taobao_search_cards(html_tb)
        self.assertEqual(len(cards_tb), 1)
        self.assertEqual(cards_tb[0]["url"], "https://item.taobao.com/item.htm?id=998877")

        detail_html = """
        <div>
            <table><tr><th>包装规格</th><td>25kg/袋</td><th>牌号</th><td>T30S</td></tr></table>
            <div>1-9袋 ¥225.00</div>
            <div>≥10袋 ¥200.00</div>
            <div>2袋起批</div>
        </div>
        """
        sig = extract_detail_signals(detail_html)
        self.assertEqual(sig["net_weight_kg"], 25.0)
        self.assertEqual(len(sig["price_tiers"]), 2)
        self.assertEqual(sig["price_tiers"][1]["price_cny"], 200.0)
        self.assertEqual(sig["moq"], "2袋起批")

    def test_detail_inspector_tier_selection_moq_and_sqlite_cache_trend(self) -> None:
        fake_llm = FakeLLM(self.store)
        mock_pool = MagicMock(spec=BrowserPool)
        # Detail page HTML for https://detail.1688.com/offer/1001.html:
        # 25kg/bag, 1-9 bags ¥250, >=10 bags ¥200! At purchase_qty=500kg (20 bags) -> hits ¥200/25kg = ¥8.0/kg!
        mock_pool.fetch_rendered_page.return_value = {
            "ok": True,
            "gated": False,
            "url": "https://detail.1688.com/offer/1001.html",
            "title": "PP T30S 详情页",
            "html": """
                <table><tr><th>单件净重</th><td>25kg</td><th>牌号</th><td>T30S</td></tr></table>
                <div>2-9袋 ¥250.00</div>
                <div>≥10袋 ¥200.00</div>
                <div>2袋起批</div>
            """,
            "reason": "",
        }

        class DummyResp:
            status_code = 200
            content = ("<html><body><table><tr><td>PP T30S</td><td>7800元/吨</td></tr></table>" + ("报价数据 " * 30) + "</body></html>").encode("utf-8")
            encoding = "utf-8"
            url = "https://www.100ppi.com/price/pp-1.html"
            text = content.decode("utf-8")

        with patch("httpx.Client.get", return_value=DummyResp()):
            runtime = HubRuntime(
                llm=fake_llm,  # type: ignore[arg-type]
                browser_pool=mock_pool,
                history_store=self.history_store,
            )
            graph = build_scraping_graph(runtime)
            state: HubState = {
                "user_request": "采购 500kg PP T30S 和 10kg 特种氟橡胶",
                "provider": "qwen",
                "enabled_channels": ["search_grounding", "public_b2b"],
                "deep_detail": True,
                "max_details_per_product": 2,
                "use_cache": True,
                "force_refresh": False,
                "cache_ttl_hours": 12.0,
                "round_num": 0,
                "max_rounds": 2,
                "cached_summaries": {},
                "inspected_urls": [],
                "raw_offers": [],
                "detail_offers": [],
                "worker_errors": [],
                "agent_logs": [],
            }
            out = graph.invoke(state)

        self.assertEqual(out["round_num"], 2)
        self.assertEqual(len(out["detail_offers"]), 1)
        summaries = {s["product_name"]: s for s in out["summaries"]}
        pp_sum = summaries["PP T30S"]
        self.assertEqual(pp_sum["detail_inspected_count"], 1)
        # Detail-enriched 1001.html hit >=10袋 ¥200 / 25kg = ¥8.0/kg (down from list price ¥250/25kg=¥10.0)!
        deep_offer = next(o for o in pp_sum["offers"] if o["detail_enriched"])
        self.assertAlmostEqual(deep_offer["unit_price"], 8.0)
        self.assertIn("命中 ≥10袋 阶梯价", deep_offer["tier_applied"])

        # Second invocation with use_cache=True hits SQLite cache immediately with ZERO new worker calls!
        fake_llm.calls.clear()
        mock_pool.fetch_rendered_page.reset_mock()
        out_cached = graph.invoke(state)
        self.assertTrue(out_cached["summaries"][0]["from_cache"])
        mock_pool.fetch_rendered_page.assert_not_called()
        self.assertNotIn("worker_search", fake_llm.calls)

        # Verify historical price trend delta calculation & MOQ compatibility check
        s2 = ProductSummary(
            product_name="PP T30S",
            target_unit="元/kg",
            purchase_scale="bulk_wholesale",
            offer_count=2,
            min_price=7.0,
            median_price=7.2,
            mean_price=7.2,
            max_price=7.4,
        )
        trend = self.history_store.record_summary(s2)
        self.assertIsNotNone(trend.delta_pct)
        self.assertLess(trend.delta_pct or 0, 0)  # Price dropped from ~8.0 to 7.2

        self.assertFalse(
            check_moq_compatibility({"moq": "2吨起批"}, purchase_qty=5.0, target_unit="元/kg")
        )
        self.assertTrue(
            check_moq_compatibility({"moq": "2袋起批", "net_weight_kg": 25.0}, purchase_qty=500.0, target_unit="元/kg")
        )

    def test_autonomous_site_explorer_fast_search(self) -> None:
        inp_el = MagicMock()
        inp_el.attr.side_effect = lambda k: {"placeholder": "输入产品型号搜索", "name": "kw"}.get(k, "")
        elements = [{"id": 0, "tag": "input", "placeholder": "输入产品型号搜索", "name": "kw", "label": "", "_ref": inp_el}]
        found = find_obvious_search_input(elements)
        self.assertIsNotNone(found)

        fake_tab = MagicMock()
        fake_tab.url = "https://mall.example.com"
        fake_tab.title = "某工业商城"
        # Step 0 has no product; after input(), Step 1 shows product & price!
        fake_tab.html = "<html><body><input placeholder='搜索产品'></body></html>"
        fake_tab.eles.side_effect = [
            [inp_el],  # inputs
            [],        # buttons
            [],        # links
        ]

        def after_input(txt: str) -> None:
            fake_tab.html = "<html><body><div>PP T30S 报价 ¥8.50/kg</div></body></html>"

        inp_el.input.side_effect = after_input
        fake_tab.browser.latest_tab = fake_tab

        pool = MagicMock(spec=BrowserPool)
        pool.check_tab_gate.return_value = (True, "")
        pool.domain_tab.return_value.__enter__.return_value = fake_tab

        res = explore_unknown_site(
            "https://mall.example.com",
            product_name="PP T30S",
            search_query="PP T30S",
            browser_pool=pool,
            llm=FakeLLM(self.store),  # type: ignore[arg-type]
        )
        self.assertTrue(res["ok"])
        self.assertIn("¥8.50/kg", res["html"])
        inp_el.input.assert_called_once_with("PP T30S\n")

    def test_rest_api_v1_and_mcp_server_protocol(self) -> None:
        fake_llm = FakeLLM(self.store)

        class DummyResp:
            status_code = 200
            content = ("<html><body>" + ("PP T30S 现货 ¥8.2/kg " * 20) + "</body></html>").encode("utf-8")
            encoding = "utf-8"
            url = "https://www.100ppi.com/price/pp-1.html"
            text = content.decode("utf-8")

        with (
            HubServer(0, self.db_path, self.quotes_db) as srv,
            patch("web_server.LLMClient", return_value=fake_llm),
            patch("httpx.Client.get", return_value=DummyResp()),
        ):
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{srv.server_port}"
            try:
                # 1. Test POST /api/v1/quote microservice endpoint
                req_v1 = Request(
                    base + "/api/v1/quote",
                    data=json.dumps(
                        {
                            "items": [
                                {"name": "PP T30S", "spec": "注塑级", "unit": "元/kg", "quantity": 1000}
                            ],
                            "channels": ["search_grounding", "public_b2b"],
                            "deepDetail": False,
                        }
                    ).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(req_v1, timeout=15) as rv:
                    v1_data = json.loads(rv.read())
                self.assertTrue(v1_data["ok"])
                self.assertEqual(v1_data["summaries"][0]["product_name"], "PP T30S")

                # 2. Test GET /api/v1/history
                with urlopen(base + "/api/v1/history?product=PP", timeout=5) as rh:
                    hist_data = json.loads(rh.read())
                self.assertGreaterEqual(len(hist_data["snapshots"]), 1)
                self.assertGreaterEqual(len(hist_data["history"]), 1)
            finally:
                srv.shutdown()
                t.join()

        # 3. Test MCP Server JSON-RPC 2.0 protocol handlers
        init_resp = handle_rpc_request(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            self.history_store,
        )
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "multi-agent-scraping-hub")  # type: ignore[index]

        tools_resp = handle_rpc_request(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            self.history_store,
        )
        tool_names = [t["name"] for t in tools_resp["result"]["tools"]]  # type: ignore[index]
        self.assertIn("multi_agent_quote", tool_names)
        self.assertIn("query_price_history", tool_names)

        call_resp = handle_rpc_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "query_price_history", "arguments": {"product_name": "PP"}},
            },
            self.history_store,
        )
        self.assertFalse(call_resp["result"]["isError"])  # type: ignore[index]
        mcp_payload = json.loads(call_resp["result"]["content"][0]["text"])  # type: ignore[index]
        self.assertGreaterEqual(len(mcp_payload["history"]), 1)


    def test_pre_scraping_login_cookie_detection_and_endpoints(self) -> None:
        from tools.browser_pool import evaluate_cookies_login_state

        empty_state = evaluate_cookies_login_state([])
        self.assertFalse(empty_state["1688"]["loggedIn"])
        self.assertFalse(empty_state["taobao"]["loggedIn"])
        self.assertFalse(empty_state["jd"]["loggedIn"])

        logged_cookies = [
            {"domain": ".1688.com", "name": "__cn_logon__", "value": "true"},
            {"domain": ".1688.com", "name": "lid", "value": "buyer_demo"},
            {"domain": ".taobao.com", "name": "unb", "value": "220012345"},
            {"domain": ".taobao.com", "name": "lgc", "value": "tb_user"},
            {"domain": ".jd.com", "name": "thor", "value": "token_xyz"},
            {"domain": ".jd.com", "name": "unick", "value": "jd_buyer"},
        ]
        st = evaluate_cookies_login_state(logged_cookies)
        self.assertTrue(st["1688"]["loggedIn"])
        self.assertEqual(st["1688"]["nick"], "buyer_demo")
        self.assertTrue(st["taobao"]["loggedIn"])
        self.assertEqual(st["taobao"]["nick"], "tb_user")
        self.assertTrue(st["jd"]["loggedIn"])
        self.assertEqual(st["jd"]["nick"], "jd_buyer")

        mock_pool = MagicMock(spec=BrowserPool)
        mock_pool.get_login_statuses.return_value = {
            "browserOpen": True,
            "profileSaved": True,
            "platforms": st,
        }
        mock_pool.open_login_window.return_value = {
            "ok": True,
            "platform": "1688",
            "label": "1688 批发",
            "url": "https://login.1688.com/",
            "alreadyLoggedIn": False,
        }
        with (
            HubServer(0, self.db_path, self.quotes_db) as srv,
            patch("web_server.get_shared_browser_pool", return_value=mock_pool),
        ):
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{srv.server_port}"
            try:
                with urlopen(base + "/api/browser/sessions", timeout=5) as r:
                    sess = json.loads(r.read())
                self.assertTrue(sess["platforms"]["1688"]["loggedIn"])

                req_login = Request(
                    base + "/api/browser/login",
                    data=json.dumps({"platform": "1688"}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(req_login, timeout=5) as rl:
                    login_res = json.loads(rl.read())
                self.assertTrue(login_res["ok"])
                mock_pool.open_login_window.assert_called_once_with("1688")

                mock_pool.clear_saved_login.return_value = {
                    "browserOpen": False,
                    "profileSaved": False,
                    "platforms": empty_state,
                }
                req_logout = Request(
                    base + "/api/browser/logout",
                    data=json.dumps({"platform": ""}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(req_logout, timeout=5) as ro:
                    logout_res = json.loads(ro.read())
                self.assertTrue(logout_res["ok"])
                mock_pool.clear_saved_login.assert_called_once_with("")
            finally:
                srv.shutdown()
                t.join()

    def test_cookie_vault_dpapi_persistence_across_browser_close(self) -> None:
        import time
        from tools.browser_pool import CookieVault, sanitize_cookies_for_cdp

        vault_file = self.tmp_dir / "cookies_vault.bin"
        vault = CookieVault(vault_file)

        # Simulate session-only auth cookies (expires=-1) + __Host- cookie + unauthenticated JD cookie
        raw_cookies = [
            {"name": "__cn_logon__", "value": "true", "domain": ".1688.com", "path": "/", "expires": -1},
            {"name": "cookie2", "value": "top_secret_1688_token", "domain": ".1688.com", "path": "/", "httpOnly": True, "sameSite": "None", "secure": True, "expires": -1},
            {"name": "lid", "value": "factory_buyer", "domain": ".1688.com", "path": "/", "expires": -1},
            {"name": "__Host-csrf", "value": "host_val", "domain": "www.1688.com", "path": "/", "secure": True, "expires": -1},
            {"name": "unb", "value": "22008899", "domain": ".taobao.com", "path": "/", "expires": -1},
            {"name": "lgc", "value": "tb_shopper", "domain": ".taobao.com", "path": "/", "expires": -1},
            {"name": "__jda", "value": "guest_tracker", "domain": ".jd.com", "path": "/", "expires": -1},
        ]
        sanitized = sanitize_cookies_for_cdp(raw_cookies)
        host_ck = next(c for c in sanitized if c["name"] == "__Host-csrf")
        self.assertNotIn("domain", host_ck)
        self.assertEqual(host_ck["url"], "https://www.1688.com/")

        saved = vault.merge_and_save(raw_cookies)
        self.assertGreaterEqual(len(saved), 6)
        self.assertTrue(vault_file.exists())

        # Verify DPAPI encryption: plaintext token must NOT appear in raw bytes on disk
        self.assertNotIn(b"top_secret_1688_token", vault_file.read_bytes())

        # Verify session cookies received extended future expiry (> now)
        loaded = vault.load()
        c2 = next(c for c in loaded if c["name"] == "cookie2")
        self.assertEqual(c2["value"], "top_secret_1688_token")
        self.assertGreater(c2["expires"], time.time() + 86400)

        # Simulate browser closed (new BrowserPool instance, _page is None):
        # 1) Status still reports 1688 & Taobao loggedIn=True while browserOpen=False
        pool_closed = BrowserPool(
            profile_dir=self.tmp_dir / "prof",
            vault_path=vault_file,
            persistent=True,
        )
        st_closed = pool_closed.get_login_statuses(ensure_open=False)
        self.assertFalse(st_closed["browserOpen"])
        self.assertTrue(st_closed["platforms"]["1688"]["loggedIn"])
        self.assertEqual(st_closed["platforms"]["1688"]["nick"], "factory_buyer")
        self.assertTrue(st_closed["platforms"]["taobao"]["loggedIn"])
        self.assertFalse(st_closed["platforms"]["jd"]["loggedIn"])

        # 2) Opening a fresh browser restores vault cookies via CDP Storage.setCookies
        fake_page = MagicMock()
        pool_closed._restore_vault_cookies_into_browser(fake_page)
        fake_page.browser._run_cdp.assert_called_once()
        call_args = fake_page.browser._run_cdp.call_args
        self.assertEqual(call_args[0][0], "Storage.setCookies")
        self.assertGreaterEqual(len(call_args[1]["cookies"]), 6)

        # 3) Selective platform clear (clear only 1688, keep Taobao) & full clear
        st_after_1688_clear = pool_closed.clear_saved_login("1688")
        self.assertFalse(st_after_1688_clear["platforms"]["1688"]["loggedIn"])
        self.assertTrue(st_after_1688_clear["platforms"]["taobao"]["loggedIn"])

        st_after_all_clear = pool_closed.clear_saved_login("")
        self.assertFalse(st_after_all_clear["platforms"]["taobao"]["loggedIn"])
        self.assertFalse(vault_file.exists())

    def test_embedded_ssr_json_sku_matrix_and_bulk_sku_selection(self) -> None:
        from agents.worker_detail import inspect_offer_detail
        from schemas import SkuVariant
        from tools.hybrid_extractors import extract_detail_signals, select_best_sku_variant

        # 1. 1688 detail page with window.__INIT_DATA containing sample trap SKU + 25kg bulk SKU
        init_1688 = {
            "globalData": {
                "sellerMixConfig": {"companyName": "宁波源头石化有限公司"},
                "orderParamModel": {"beginAmount": 2, "unit": "袋"},
                "freightInfo": {"unitWeight": 25.0},
                "productFeatureList": [
                    {"name": "牌号", "value": "T30S"},
                    {"name": "级别", "value": "注塑级"},
                ],
                "skuModel": {
                    "skuMap": {
                        "100g样品试用装": {
                            "specAttrs": "100g样品试用装",
                            "price": "18.00",
                            "canBookCount": 999,
                        },
                        "25kg/袋&gt;T30S注塑级": {
                            "specAttrs": "25kg/袋&gt;T30S注塑级",
                            "price": "215.00",
                            "discountPrice": "200.00",
                            "canBookCount": 600,
                        },
                    }
                },
            }
        }
        html_1688 = (
            "<html><head><script>window.__INIT_DATA = "
            + json.dumps(init_1688, ensure_ascii=False)
            + ";</script></head><body><div>默认显示 ¥18.00</div></body></html>"
        )
        sig = extract_detail_signals(html_1688)
        self.assertEqual(sig["shop_name"], "宁波源头石化有限公司")
        self.assertEqual(sig["moq"], "2袋起批")
        self.assertEqual(sig["net_weight_kg"], 25.0)
        self.assertEqual(sig["attributes"]["牌号"], "T30S")
        self.assertEqual(len(sig["sku_variants"]), 2)

        skus = [SkuVariant.model_validate(s) for s in sig["sku_variants"]]
        best_sku, best_kg = select_best_sku_variant(
            skus,
            target_spec="T30S 注塑级",
            target_unit="元/kg",
            purchase_qty=500.0,
        )
        self.assertIsNotNone(best_sku)
        assert best_sku is not None
        self.assertIn("25kg/袋", best_sku.name)
        self.assertEqual(best_sku.price_cny, 200.0)
        self.assertEqual(best_kg, 25.0)

        # Verify 0-token detail inspector fast path selects ¥200 / 25kg bulk SKU without calling LLM
        zero_call_llm = MagicMock()
        mock_pool = MagicMock(spec=BrowserPool)
        mock_pool.fetch_rendered_page.return_value = {
            "ok": True,
            "gated": False,
            "url": "https://detail.1688.com/offer/202688.html",
            "title": "PP T30S",
            "html": html_1688,
            "reason": "",
        }
        enriched, err = inspect_offer_detail(
            {
                "task_id": "t1",
                "product_name": "PP T30S",
                "channel": "browser_1688",
                "platform_label": "1688批发",
                "title": "PP T30S 聚丙烯颗粒",
                "price_text": "¥18.00",
                "price_cny": 18.0,
                "unit": "袋",
                "url": "https://detail.1688.com/offer/202688.html",
            },
            target_spec="T30S 注塑级",
            target_unit="元/kg",
            purchase_qty=500.0,
            llm=zero_call_llm,
            browser_pool=mock_pool,
        )
        self.assertEqual(err, "")
        assert enriched is not None
        self.assertEqual(enriched["price_cny"], 200.0)
        self.assertEqual(enriched["net_weight_kg"], 25.0)
        self.assertEqual(enriched["shop_name"], "宁波源头石化有限公司")
        zero_call_llm.chat_json.assert_not_called()

        # 2. Taobao TShop.Setup skuBase + sku2info extraction
        tb_json = {
            "skuBase": {
                "props": [
                    {
                        "pid": "1627207",
                        "values": [
                            {"vid": "101", "name": "500g试用分装"},
                            {"vid": "102", "name": "20kg整桶装"},
                        ],
                    }
                ],
                "skus": [
                    {"skuId": "9001", "propPath": "1627207:101"},
                    {"skuId": "9002", "propPath": "1627207:102"},
                ],
            },
            "skuCore": {
                "sku2info": {
                    "9001": {"price": {"priceText": "25.00"}, "quantity": 100},
                    "9002": {"price": {"priceText": "280.00"}, "quantity": 45},
                }
            },
        }
        html_tb = f"<html><script>TShop.Setup({json.dumps(tb_json)});</script><body></body></html>"
        sig_tb = extract_detail_signals(html_tb)
        self.assertEqual(len(sig_tb["sku_variants"]), 2)
        tb_skus = [SkuVariant.model_validate(s) for s in sig_tb["sku_variants"]]
        best_tb, best_tb_kg = select_best_sku_variant(
            tb_skus, target_spec="", target_unit="元/kg", purchase_qty=100.0
        )
        assert best_tb is not None
        self.assertEqual(best_tb.name, "20kg整桶装")
        self.assertEqual(best_tb.price_cny, 280.0)
        self.assertEqual(best_tb_kg, 20.0)

    def test_xlsx_csv_bom_import_and_resumable_batch_checkpoint_stream(self) -> None:
        import base64
        import io
        import zipfile

        # 1. Build an authentic minimal OpenXML .xlsx in memory (with sparse cells & ton->kg normalization)
        xlsx_buf = io.BytesIO()
        with zipfile.ZipFile(xlsx_buf, "w") as zf:
            zf.writestr(
                "xl/sharedStrings.xml",
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                "<si><t>原料名称</t></si>"
                "<si><t>目标规格</t></si>"
                "<si><t>采购量</t></si>"
                "<si><t>单位</t></si>"
                "<si><t>PP T30S</t></si>"
                "<si><t>注塑级</t></si>"
                "<si><t>吨</t></si>"
                "<si><t>特种氟橡胶</t></si>"
                "<si><t>kg</t></si>"
                "</sst>",
            )
            zf.writestr(
                "xl/worksheets/sheet1.xml",
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
                '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c><c r="C1" t="s"><v>2</v></c><c r="D1" t="s"><v>3</v></c></row>'
                '<row r="2"><c r="A2" t="s"><v>4</v></c><c r="B2" t="s"><v>5</v></c><c r="C2"><v>0.5</v></c><c r="D2" t="s"><v>6</v></c></row>'
                '<row r="3"><c r="A3" t="s"><v>7</v></c><c r="C3"><v>10</v></c><c r="D3" t="s"><v>8</v></c></row>'
                "</sheetData></worksheet>",
            )
        b64_xlsx = base64.b64encode(xlsx_buf.getvalue()).decode("ascii")

        # 2. Also build a GB18030-encoded Chinese Windows Excel CSV
        gbk_csv = "品名,规格,数量,单位\r\n滑石粉,1250目,300,千克\r\n".encode("gb18030")
        b64_csv = base64.b64encode(gbk_csv).decode("ascii")

        fake_llm = FakeLLM(self.store)

        class DummyResp:
            status_code = 200
            content = ("<html><body>" + ("PP T30S 现货 ¥8.2/kg " * 20) + "</body></html>").encode("utf-8")
            encoding = "utf-8"
            url = "https://www.100ppi.com/price/pp-1.html"
            text = content.decode("utf-8")

        with (
            HubServer(0, self.db_path, self.quotes_db) as srv,
            patch("web_server.LLMClient", return_value=fake_llm),
            patch("httpx.Client.get", return_value=DummyResp()),
        ):
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{srv.server_port}"
            try:
                # Parse .xlsx
                req_xlsx = Request(
                    base + "/api/bom/parse",
                    data=json.dumps({"fileName": "bom.xlsx", "fileBase64": b64_xlsx}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(req_xlsx, timeout=5) as rx:
                    parsed_xlsx = json.loads(rx.read())["items"]
                self.assertEqual(len(parsed_xlsx), 2)
                self.assertEqual(parsed_xlsx[0]["name"], "PP T30S")
                self.assertEqual(parsed_xlsx[0]["quantity"], 500.0)  # 0.5吨 -> 500kg
                self.assertEqual(parsed_xlsx[0]["unit"], "元/kg")
                self.assertEqual(parsed_xlsx[1]["name"], "特种氟橡胶")
                self.assertEqual(parsed_xlsx[1]["spec"], "")  # Sparse B3 skipped cleanly!
                self.assertEqual(parsed_xlsx[1]["quantity"], 10.0)

                # Parse GB18030 .csv
                req_csv = Request(
                    base + "/api/bom/parse",
                    data=json.dumps({"fileName": "bom.csv", "fileBase64": b64_csv}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(req_csv, timeout=5) as rc:
                    parsed_csv = json.loads(rc.read())["items"]
                self.assertEqual(parsed_csv[0]["name"], "滑石粉")
                self.assertEqual(parsed_csv[0]["spec"], "1250目")
                self.assertEqual(parsed_csv[0]["quantity"], 300.0)

                # Create batch job & simulate interruption after item #0 already finished
                job = srv.history_store.create_batch_job(
                    "断点测试批次",
                    parsed_xlsx,
                    {"channels": ["search_grounding"], "deepDetail": False},
                )
                jid = job["jobId"]
                srv.history_store.save_batch_item_result(
                    jid,
                    0,
                    status="done",
                    summary={
                        "product_name": "PP T30S",
                        "target_unit": "元/kg",
                        "purchase_qty": 500.0,
                        "offer_count": 1,
                        "min_price": 8.0,
                        "median_price": 8.0,
                        "mean_price": 8.0,
                        "max_price": 8.0,
                        "offers": [],
                    },
                )
                srv.history_store.set_batch_job_status(jid, "paused")

                # Resume via POST /api/batch/stream -> must skip item #0 and only scrape item #1 ("特种氟橡胶")!
                fake_llm.calls.clear()
                req_resume = Request(
                    base + "/api/batch/stream",
                    data=json.dumps(
                        {
                            "jobId": jid,
                            "channels": ["search_grounding"],
                            "deepDetail": False,
                        }
                    ).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(req_resume, timeout=15) as rs:
                    sse_text = rs.read().decode("utf-8")
                self.assertIn("event: batch_done", sse_text)
                # Item #0 ("PP T30S") was NOT re-verified; only item #1 ("特种氟橡胶") ran!
                self.assertNotIn("verifier_PP T30S", fake_llm.calls)
                self.assertIn("verifier_特种氟橡胶", fake_llm.calls)

                completed_job = srv.history_store.get_batch_job(jid)
                assert completed_job is not None
                self.assertEqual(completed_job["status"], "completed")
                self.assertEqual(completed_job["doneCount"], 2)
                self.assertEqual(len(completed_job["summaries"]), 2)
            finally:
                srv.shutdown()
                t.join()

    def test_watchlist_dashboard_and_chronological_trend_series(self) -> None:
        # Record 2 historical snapshots for 滑石粉 showing a -10% drop (2.00 -> 1.80)
        self.history_store.record_summary(
            ProductSummary(
                product_name="滑石粉",
                target_unit="元/kg",
                offer_count=3,
                min_price=1.9,
                median_price=2.0,
                mean_price=2.0,
                max_price=2.1,
            )
        )
        self.history_store.record_summary(
            ProductSummary(
                product_name="滑石粉",
                target_unit="元/kg",
                offer_count=4,
                min_price=1.7,
                median_price=1.8,
                mean_price=1.8,
                max_price=1.9,
            )
        )

        with HubServer(0, self.db_path, self.quotes_db) as srv:
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{srv.server_port}"
            try:
                req_add = Request(
                    base + "/api/watchlist",
                    data=json.dumps(
                        {
                            "productName": "滑石粉",
                            "targetSpec": "1250目",
                            "targetUnit": "元/kg",
                            "purchaseQty": 300,
                        }
                    ).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(req_add, timeout=5) as ra:
                    add_res = json.loads(ra.read())
                self.assertTrue(add_res["ok"])

                with urlopen(base + "/api/watchlist", timeout=5) as rl:
                    w_items = json.loads(rl.read())["items"]
                self.assertEqual(len(w_items), 1)
                w0 = w_items[0]
                self.assertEqual(w0["productName"], "滑石粉")
                self.assertAlmostEqual(w0["latestMean"], 1.8)
                self.assertAlmostEqual(w0["deltaPct"], -10.0)
                self.assertEqual([p["meanPrice"] for p in w0["series"]], [2.0, 1.8])

                req_rm = Request(
                    base + "/api/watchlist/remove",
                    data=json.dumps({"id": w0["id"]}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(req_rm, timeout=5) as rr:
                    rm_res = json.loads(rr.read())
                self.assertEqual(len(rm_res["items"]), 0)
            finally:
                srv.shutdown()
                t.join()

    def test_token_streaming_preview_and_fine_grained_agent_progress_events(self) -> None:
        from graph import execute_multi_agent_task
        from llm_client import format_json_stream_preview

        partial = '{"offers":[{"title":"中石化 PP T30S","price_text":"¥215/袋"},{"title":"镇海炼化 T30S"'
        prev = format_json_stream_preview(partial)
        self.assertIn("流式输出", prev)
        self.assertIn("中石化 PP T30S (¥215/袋)", prev)

        base_fake = FakeLLM(self.store)

        class StreamingFakeLLM:
            def __init__(self, key_store: HubKeyStore) -> None:
                self.key_store = key_store

            def chat_json(
                self,
                system_prompt: str,
                user_payload: Any,
                *,
                provider: str = "qwen",
                enable_search: bool = False,
                temperature: float = 0.1,
                on_chunk: Any = None,
            ) -> dict[str, Any]:
                res = base_fake.chat_json(
                    system_prompt,
                    user_payload,
                    provider=provider,
                    enable_search=enable_search,
                    temperature=temperature,
                )
                if on_chunk is not None:
                    txt = json.dumps(res, ensure_ascii=False)
                    mid = max(1, len(txt) // 2)
                    on_chunk(txt[:mid], format_json_stream_preview(txt[:mid]))
                    on_chunk(txt, format_json_stream_preview(txt))
                return res

        emitted: list[dict[str, Any]] = []

        class DummyResp:
            status_code = 200
            content = ("<html><body>" + ("PP T30S 现货 ¥8.2/kg " * 20) + "</body></html>").encode("utf-8")
            encoding = "utf-8"
            url = "https://www.100ppi.com/price/pp-1.html"
            text = content.decode("utf-8")

        with patch("httpx.Client.get", return_value=DummyResp()):
            execute_multi_agent_task(
                "采购 500kg PP T30S",
                enabled_channels=["public_b2b"],
                deep_detail=False,
                use_cache=False,
                max_rounds=1,
                llm=StreamingFakeLLM(self.store),  # type: ignore[arg-type]
                history_store=self.history_store,
                emit=emitted.append,
            )

        progress_events = [e for e in emitted if e.get("event") == "stream_progress"]
        self.assertGreaterEqual(len(progress_events), 4)
        stream_ids = {e.get("stream_id") for e in progress_events}
        self.assertIn("sup_r1", stream_ids)
        self.assertIn("ver_r1", stream_ids)
        self.assertTrue(any(str(sid).startswith("wrk_") for sid in stream_ids))

    def test_ollama_provider_prefs_and_streaming_chat_json(self) -> None:
        from llm_client import LLMClient

        self.store.save_prefs(
            {
                "ollama_base_url": "http://127.0.0.1:11434/v1",
                "ollama_model": "qwen2.5:7b",
            }
        )
        key, url, model = self.store.get_provider_config("ollama")
        self.assertEqual(key, "ollama")
        self.assertEqual(url, "http://127.0.0.1:11434")  # /v1 normalized cleanly
        self.assertEqual(model, "qwen2.5:7b")

        client = LLMClient(self.store)

        class FakeStreamResp:
            status_code = 200

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def raise_for_status(self) -> None:
                pass

            def iter_lines(self):
                yield json.dumps({"message": {"content": '{"offers": [{"title": "局域网Ollama抽取", '}, "done": False})
                yield json.dumps({"message": {"content": '"price_text": "¥8.50/kg"}]}'}, "done": True})

        chunks_seen: list[str] = []
        with (
            patch(
                "llm_client.probe_ollama_server",
                return_value={
                    "online": True,
                    "baseUrl": "http://127.0.0.1:11434",
                    "models": ["qwen2.5:7b"],
                    "error": "",
                },
            ),
            patch("httpx.Client.stream", return_value=FakeStreamResp()),
        ):
            out = client.chat_json(
                "You are an extractor.",
                {"test": 1},
                provider="ollama",
                on_chunk=lambda _raw, prev: chunks_seen.append(prev),
            )

        self.assertEqual(out["offers"][0]["title"], "局域网Ollama抽取")
        self.assertGreaterEqual(len(chunks_seen), 1)
        self.assertIn("流式输出", chunks_seen[-1])

    def test_ollama_turbo_price_filter_fast_plan_and_unit_verify(self) -> None:
        from agents.supervisor import try_fast_single_product_plan
        from agents.verifier import try_deterministic_unit_conversion
        from agents.worker_browser import _matches_product_tokens
        from tools.dom_cleaner import extract_price_dense_blocks

        # Compound Chinese term "长石透明釉料" must match rearranged real 1688/Taobao titles without LLM fallback!
        self.assertTrue(
            _matches_product_tokens(
                "进口透明长石粉批发适用于陶瓷熔块玻璃釉料用途",
                "长石透明釉料",
                "长石透明釉料",
            )
        )
        self.assertFalse(
            _matches_product_tokens("新款苹果手机壳防摔保护套", "长石透明釉料", "长石透明釉料")
        )

        noisy_page = "\n".join(
            [
                "=== 来源: 公开行情 ===",
                "网站首页 关于我们 联系方式 隐私声明",
                "行业新闻资讯专栏 " * 40,
                "[水洗高岭土 1250目 陶瓷级](https://example.com/kaolin-1)",
                "现货批发报价 1350元/吨 25kg/袋起批",
                "底部版权所有 2026 " * 30,
            ]
        )
        dense = extract_price_dense_blocks(noisy_page, max_chars=1200)
        self.assertIn("1350元/吨", dense)
        self.assertIn("https://example.com/kaolin-1", dense)
        self.assertLess(len(dense), len(noisy_page) // 3)
        self.assertEqual(extract_price_dense_blocks("全篇没有任何数字和金额文本"), "")

        plan = try_fast_single_product_plan(
            "采购 500kg 水洗高岭土 1250目", ["browser_1688", "public_b2b"]
        )
        assert plan is not None
        self.assertEqual(plan[0]["purchase_qty"], 500.0)
        self.assertEqual(plan[0]["target_unit"], "元/kg")
        # Multi-item request delegates to LLM (returns None)
        self.assertIsNone(
            try_fast_single_product_plan("采购 500kg PP T30S 和 200kg 滑石粉", ["public_b2b"])
        )

        up_ton, r_ton = try_deterministic_unit_conversion(
            {
                "title": "水洗高岭土 1250目",
                "spec": "优等品",
                "price_text": "1350元/吨",
                "effective_price_cny": 1350.0,
                "unit": "吨",
                "net_weight_kg": None,
            },
            product_name="水洗高岭土",
            target_unit="元/kg",
        )
        self.assertAlmostEqual(up_ton, 1.35)
        self.assertIn("÷ 1000", r_ton)

        up_bag, _ = try_deterministic_unit_conversion(
            {
                "title": "水洗高岭土 25kg/袋",
                "spec": "",
                "price_text": "¥45/袋",
                "effective_price_cny": 45.0,
                "unit": "袋",
                "net_weight_kg": 25.0,
            },
            product_name="水洗高岭土",
            target_unit="元/kg",
        )
        self.assertAlmostEqual(up_bag, 1.8)

    def test_public_b2b_split_decimal_form_preservation_and_so_mdurl(self) -> None:
        from tools.hybrid_extractors import extract_so_organic_snippets

        # 1. ASP.NET <form> body must NOT be stripped by html_to_compact_blocks
        form_html = (
            '<html><body><form id="form1">'
            '<a href="https://www.gys.cn/pp/123.html">PP T30S 现货</a>'
            "<span>报价 ¥ 0 . 45 /kg</span></form></body></html>"
        )
        cleaned_form = html_to_compact_blocks(form_html)
        self.assertIn("[PP T30S 现货](https://www.gys.cn/pp/123.html)", cleaned_form)
        self.assertIn("¥0.45", cleaned_form)

        # 2. 1688 split-tag decimal price (<span>¥</span><strong>0</strong><span>.45</span>) + supplier
        jiage_html = """
        <article class="pcCardContainer">
            <a aria-label="超细滑石粉1250目工业级" href="https://detail.1688.com/offer/825322900978.html">
                <div class="pcTitleText" title="超细滑石粉1250目工业级">超细滑石粉1250目工业级</div>
                <span class="pcPrice--zDRjSvbl"><span>¥</span><strong>0</strong><span>.45</span></span>
                <span data-testid="product-supplier" title="灵寿县诚明矿产品加工厂">灵寿县诚明矿产品加工厂</span>
            </a>
        </article>
        """
        cards = extract_1688_search_cards(jiage_html)
        self.assertEqual(len(cards), 1)
        self.assertAlmostEqual(cards[0]["price_cny"], 0.45)
        self.assertEqual(cards[0]["shop_name"], "灵寿县诚明矿产品加工厂")

        # 3. 360 Search organic card parser must resolve real data-mdurl instead of so.com/link redirect
        so_html = """
        <ul>
            <li class="res-list">
                <h3><a href="https://www.so.com/link?m=xyz" data-mdurl="https://www.gys.cn/boliyongzhuji/5253944370.html">1500目陶瓷釉料透明长石粉</a></h3>
                <div>价格：￥5.50 品牌名：源磊粉体</div>
            </li>
        </ul>
        """
        so_cards = extract_so_organic_snippets(so_html)
        self.assertEqual(len(so_cards), 1)
        self.assertEqual(so_cards[0]["url"], "https://www.gys.cn/boliyongzhuji/5253944370.html")
        self.assertIn("￥5.50", so_cards[0]["snippet"])

    def test_finished_goods_default_piece_unit_and_verifier_unit_self_correction(self) -> None:
        from agents.supervisor import try_fast_single_product_plan
        from agents.verifier import _should_auto_switch_to_piece_unit

        # 1. Finished goods without explicit unit ("热水壶") must default to "元/件", while raw powders default to "元/kg"
        kettle_plan = try_fast_single_product_plan("热水壶", ["browser_1688", "public_b2b"])
        assert kettle_plan is not None
        self.assertEqual(kettle_plan[0]["target_unit"], "元/件")

        kaolin_plan = try_fast_single_product_plan("水洗高岭土", ["browser_1688", "public_b2b"])
        assert kaolin_plan is not None
        self.assertEqual(kaolin_plan[0]["target_unit"], "元/kg")

        # 2. Even if Supervisor guessed "元/kg", Verifier self-corrects to "元/件" when all candidates are piece-sold
        piece_candidates = [
            {"title": "万利达电热水壶 2.3L", "price_text": "¥15.55/件", "unit": "件", "net_weight_kg": None},
            {"title": "美的电烧水壶家用", "price_text": "¥49.90/个", "unit": "个", "net_weight_kg": None},
            {"title": "养生壶办公煮茶器", "price_text": "¥24.65/件", "unit": "件", "net_weight_kg": None},
        ]
        self.assertTrue(
            _should_auto_switch_to_piece_unit("热水壶", [], "热水壶", "元/kg", piece_candidates)
        )
        # Never override when user explicitly asked for kg/吨!
        self.assertFalse(
            _should_auto_switch_to_piece_unit("采购 50kg 热水壶", [], "热水壶", "元/kg", piece_candidates)
        )

    def test_webhook_protocols_dpapi_secrets_and_autonomous_monitor_patrol(self) -> None:
        from datetime import datetime
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from tools.monitor_scheduler import (
            WatchlistMonitorScheduler,
            compute_next_run_time,
            evaluate_item_anomalies,
            normalize_monitor_config,
        )
        from tools.webhook_notifier import (
            build_webhook_request,
            detect_webhook_platform,
            mask_webhook_url,
            validate_webhook_target,
        )

        # 1. Auto-detection, URL masking, self-port SSRF guard & multi-IM signing protocols
        self.assertEqual(
            detect_webhook_platform("https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=abcd123456"),
            "wecom",
        )
        self.assertEqual(
            detect_webhook_platform("https://oapi.dingtalk.com/robot/send?access_token=xyz987654"),
            "dingtalk",
        )
        self.assertEqual(
            detect_webhook_platform("https://open.feishu.cn/open-apis/bot/v2/hook/tok_secret_99"),
            "feishu",
        )
        masked = mask_webhook_url("https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=super_secret_token_8899")
        self.assertNotIn("super_secret_token", masked)
        self.assertIn("****8899", masked)

        with self.assertRaises(ValueError):
            validate_webhook_target("http://127.0.0.1:8790/api/settings", blocked_local_port=8790)

        # DingTalk HMAC-SHA256 URL signature
        plat_dt, url_dt, body_dt = build_webhook_request(
            "https://oapi.dingtalk.com/robot/send?access_token=tok123",
            title="[行情盯盘] 降价提醒",
            markdown_body="滑石粉降价 -8%",
            secret="SECtestsecret123",
        )
        self.assertEqual(plat_dt, "dingtalk")
        self.assertIn("timestamp=", url_dt)
        self.assertIn("sign=", url_dt)
        self.assertEqual(body_dt["msgtype"], "markdown")

        # Feishu interactive card + HMAC-SHA256 payload signature
        plat_fs, _, body_fs = build_webhook_request(
            "https://open.feishu.cn/open-apis/bot/v2/hook/fs123",
            title="[行情盯盘] 涨价预警",
            markdown_body="PP T30S 异常涨价 +11%",
            secret="feishu_sec_key",
            severity="rise",
        )
        self.assertEqual(plat_fs, "feishu")
        self.assertEqual(body_fs["msg_type"], "interactive")
        self.assertEqual(body_fs["card"]["header"]["template"], "red")
        self.assertIn("sign", body_fs)
        self.assertIn("timestamp", body_fs)

        # 2. Daily & Interval schedule calculation + Anomaly evaluation
        now_morning = datetime.fromisoformat("2026-12-26T08:30:00+08:00")
        cfg_daily = normalize_monitor_config({"enabled": True, "scheduleMode": "daily", "dailyTime": "09:00"})
        nxt = compute_next_run_time(cfg_daily, now_dt=now_morning)
        assert nxt is not None
        self.assertEqual(nxt.hour, 9)
        self.assertEqual(nxt.day, 26)

        cfg_done_today = dict(cfg_daily, lastScheduledSlot="2026-12-26@09:00")
        nxt_tomorrow = compute_next_run_time(cfg_done_today, now_dt=now_morning)
        assert nxt_tomorrow is not None
        self.assertEqual(nxt_tomorrow.day, 27)

        anoms = evaluate_item_anomalies(
            {"productName": "PP T30S", "targetUnit": "元/kg", "alertBelowPrice": 7.5},
            {
                "product_name": "PP T30S",
                "target_unit": "元/kg",
                "offer_count": 3,
                "min_price": 7.2,
                "mean_price": 7.4,
                "trend": {"previous_mean": 8.0, "delta_pct": -7.5},
                "offers": [{"title": "中石化 T30S", "shop_name": "宁波源头厂", "url": "https://detail.1688.com/offer/1.html"}],
            },
            cfg_daily,
        )
        anom_types = {a["type"] for a in anoms}
        self.assertIn("drop", anom_types)
        self.assertIn("target_hit", anom_types)

        # 3. End-to-end patrol + DPAPI secret storage + real local HTTP Webhook receiver
        received_webhooks: list[dict[str, Any]] = []

        class MockWebhookHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                ln = int(self.headers.get("Content-Length", "0"))
                received_webhooks.append(json.loads(self.rfile.read(ln)))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"errcode": 0, "errmsg": "ok"}')

        # Seed baseline price ¥8.00/kg for PP T30S so next patrol at ¥7.20/kg triggers a -10.0% drop alert!
        self.history_store.record_summary(
            ProductSummary(
                product_name="PP T30S",
                target_unit="元/kg",
                offer_count=3,
                min_price=7.9,
                median_price=8.0,
                mean_price=8.0,
                max_price=8.1,
            )
        )
        self.history_store.upsert_watchlist_item(
            product_name="PP T30S",
            target_unit="元/kg",
            target_spec="注塑级",
            purchase_qty=500,
            alert_below_price=7.3,
        )

        def fake_patrol_runner(*args: Any, **kwargs: Any) -> dict[str, Any]:
            # Verify scheduled patrol ALWAYS runs headless & force_refresh!
            self.assertTrue(kwargs.get("headless"))
            self.assertTrue(kwargs.get("force_refresh"))
            new_sum = ProductSummary(
                product_name="PP T30S",
                target_unit="元/kg",
                offer_count=3,
                min_price=7.1,
                median_price=7.2,
                mean_price=7.2,
                max_price=7.3,
                offers=[
                    VerifiedOffer(
                        product_name="PP T30S",
                        platform_label="1688公开行情",
                        title="中石化 PP T30S",
                        unit_price=7.1,
                        unit="元/kg",
                        shop_name="茂名石化直供",
                        url="https://detail.1688.com/offer/999.html",
                    )
                ],
            )
            self.history_store.record_summary(new_sum)
            return {"summaries": [new_sum.model_dump()]}

        with (
            HTTPServer(("127.0.0.1", 0), MockWebhookHandler) as wh_srv,
            HubServer(0, self.db_path, self.quotes_db, enable_scheduler=False) as srv,
        ):
            srv.monitor_scheduler.task_runner = fake_patrol_runner
            wh_thread = threading.Thread(target=wh_srv.serve_forever, daemon=True)
            srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
            wh_thread.start()
            srv_thread.start()
            wh_url = f"http://127.0.0.1:{wh_srv.server_port}/hook?key=secret_wh_tok_7788"
            base = f"http://127.0.0.1:{srv.server_port}"
            try:
                # Save monitor config via API
                req_cfg = Request(
                    base + "/api/monitor/config",
                    data=json.dumps(
                        {
                            "enabled": True,
                            "scheduleMode": "daily",
                            "dailyTime": "09:00",
                            "dropThresholdPct": 5.0,
                            "riseThresholdPct": 8.0,
                            "notifyMode": "anomaly_only",
                            "webhookPlatform": "wecom",
                            "webhookUrl": wh_url,
                        }
                    ).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(req_cfg, timeout=5) as rc:
                    cfg_res = json.loads(rc.read())
                self.assertTrue(cfg_res["ok"])
                self.assertTrue(cfg_res["monitor"]["webhookConfigured"])
                self.assertNotIn("secret_wh_tok_7788", cfg_res["monitor"]["webhookMasked"])

                # Verify DPAPI encryption on disk: plaintext webhook token must NOT exist in SQLite bytes!
                self.assertNotIn(b"secret_wh_tok_7788", self.db_path.read_bytes())

                # Test 1-click test-webhook endpoint
                req_test = Request(
                    base + "/api/monitor/test-webhook",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(req_test, timeout=5) as rt:
                    test_res = json.loads(rt.read())
                self.assertTrue(test_res["ok"])
                self.assertEqual(len(received_webhooks), 1)

                # Trigger synchronous patrol run -> detects -10% drop & <=7.3 target hit -> pushes WeCom markdown!
                req_run = Request(
                    base + "/api/monitor/run-now",
                    data=json.dumps({"sync": True}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(req_run, timeout=10) as rr:
                    run_res = json.loads(rr.read())
                self.assertTrue(run_res["ok"])
                self.assertEqual(run_res["run"]["checkedCount"], 1)
                self.assertEqual(run_res["run"]["anomalyCount"], 2)
                self.assertTrue(run_res["run"]["notified"])
                self.assertEqual(len(received_webhooks), 2)
                pushed_md = received_webhooks[1]["markdown"]["content"]
                self.assertIn("PP T30S", pushed_md)
                self.assertIn("-10.0%", pushed_md)
                self.assertIn("https://detail.1688.com/offer/999.html", pushed_md)
            finally:
                srv.shutdown()
                wh_srv.shutdown()
                srv_thread.join()
                wh_thread.join()

    def test_xlsx_comparison_exporter_formulas_hyperlinks_and_roundtrip_reimport(self) -> None:
        import base64
        import io
        import xml.etree.ElementTree as ET
        import zipfile
        from tools.bom_importer import parse_bom_payload
        from tools.xlsx_exporter import build_comparison_xlsx

        sample_payload = {
            "title": "Q4化工采购比价单",
            "summaries": [
                {
                    "product_name": "PP T30S",
                    "target_unit": "元/kg",
                    "purchase_qty": 1000.0,
                    "offer_count": 2,
                    "min_price": 7.6,
                    "median_price": 7.8,
                    "mean_price": 7.8,
                    "max_price": 8.0,
                    "trend": {"delta_pct": -5.0, "previous_mean": 8.21},
                    "notes": "大宗阶梯价平稳",
                    "offers": [
                        {
                            "product_name": "PP T30S",
                            "platform_label": "1688批发",
                            "shop_name": "宁波源头塑化",
                            "title": "中石化 PP T30S 拉丝注塑级 25kg/袋",
                            "spec": "T30S 注塑级 25kg",
                            "raw_price": "¥190/袋",
                            "tier_applied": "命中 ≥40袋 阶梯价",
                            "unit_price": 7.6,
                            "unit": "元/kg",
                            "moq": "2袋起批",
                            "moq_compatible": True,
                            "detail_enriched": True,
                            "reason": "190元 ÷ 25kg = 7.60元/kg",
                            "url": "https://detail.1688.com/offer/88990011.html?spm=" + ("a" * 260),
                        },
                        {
                            "product_name": "PP T30S",
                            "platform_label": "公开B2B",
                            "shop_name": "=CMD|' /C calc'!A0",
                            "title": "+恶意公式注入标题测试",
                            "spec": "国标",
                            "raw_price": "¥8000/吨",
                            "tier_applied": "",
                            "unit_price": 8.0,
                            "unit": "元/kg",
                            "moq": "5吨起批",
                            "moq_compatible": False,
                            "detail_enriched": False,
                            "reason": "8000元/吨 ÷ 1000 = 8.00元/kg",
                            "url": "https://www.100ppi.com/price/pp.html",
                        },
                    ],
                },
                {
                    "product_name": "滑石粉",
                    "target_unit": "元/kg",
                    "purchase_qty": 500.0,
                    "offer_count": 1,
                    "min_price": 1.5,
                    "median_price": 1.5,
                    "mean_price": 1.5,
                    "max_price": 1.5,
                    "notes": "工业级现货",
                    "offers": [
                        {
                            "product_name": "滑石粉",
                            "platform_label": "1688批发",
                            "shop_name": "莱州粉体厂",
                            "title": "1250目超细滑石粉",
                            "spec": "1250目 25kg/袋",
                            "raw_price": "¥37.5/袋",
                            "unit_price": 1.5,
                            "unit": "元/kg",
                            "moq": "1袋起批",
                            "moq_compatible": True,
                            "detail_enriched": True,
                            "reason": "37.5 ÷ 25 = 1.50元/kg",
                            "url": "https://detail.1688.com/offer/776655.html",
                        }
                    ],
                },
            ],
        }

        xlsx_bytes = build_comparison_xlsx(sample_payload)
        self.assertEqual(xlsx_bytes[:4], b"PK\x03\x04")

        with zipfile.ZipFile(io.BytesIO(xlsx_bytes)) as zf:
            names = set(zf.namelist())
            self.assertIn("xl/workbook.xml", names)
            self.assertIn("xl/styles.xml", names)
            self.assertIn("xl/worksheets/sheet1.xml", names)
            self.assertIn("xl/worksheets/sheet2.xml", names)
            self.assertIn("xl/worksheets/_rels/sheet1.xml.rels", names)
            self.assertIn("xl/worksheets/_rels/sheet2.xml.rels", names)
            # Parse every XML entry to guarantee strict well-formed XML
            for xml_name in names:
                if xml_name.endswith((".xml", ".rels")):
                    ET.fromstring(zf.read(xml_name))

            wb_txt = zf.read("xl/workbook.xml").decode("utf-8")
            self.assertIn('name="采购核价汇总"', wb_txt)
            self.assertIn('name="全渠道比价明细"', wb_txt)

            s1_txt = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
            self.assertIn("<f>ROUND(E2*G2,2)</f><v>7600.00</v>", s1_txt)
            self.assertIn("<f>SUM(L2:L3)</f><v>8350.00</v>", s1_txt)
            self.assertIn('state="frozen"', s1_txt)

            s2_txt = zf.read("xl/worksheets/sheet2.xml").decode("utf-8")
            # Formula injection prefixes (=, +) must be neutralized with leading quote
            self.assertIn("'=CMD|", s2_txt)
            self.assertIn("'+恶意公式注入标题测试", s2_txt)

            s2_rels = zf.read("xl/worksheets/_rels/sheet2.xml.rels").decode("utf-8")
            self.assertIn("detail.1688.com/offer/88990011.html", s2_rels)

        # Round-trip test: exported .xlsx can be directly re-imported as a BOM list (skipping '合计')!
        reimported = parse_bom_payload(
            {
                "fileName": "exported_report.xlsx",
                "fileBase64": base64.b64encode(xlsx_bytes).decode("ascii"),
            }
        )
        self.assertEqual(len(reimported), 2)
        self.assertEqual(reimported[0]["name"], "PP T30S")
        self.assertEqual(reimported[0]["quantity"], 1000.0)
        self.assertEqual(reimported[0]["unit"], "元/kg")
        self.assertEqual(reimported[1]["name"], "滑石粉")
        self.assertEqual(reimported[1]["quantity"], 500.0)

        # Also test HTTP endpoint POST /api/export/xlsx
        with HubServer(0, self.db_path, self.quotes_db, enable_scheduler=False) as srv:
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{srv.server_port}"
            try:
                req_xlsx = Request(
                    base + "/api/export/xlsx",
                    data=json.dumps(sample_payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(req_xlsx, timeout=5) as rx:
                    ct = rx.headers.get("Content-Type", "")
                    cd = rx.headers.get("Content-Disposition", "")
                    dl_bytes = rx.read()
                self.assertIn("spreadsheetml.sheet", ct)
                self.assertIn("filename*=UTF-8''", cd)
                self.assertEqual(dl_bytes[:4], b"PK\x03\x04")
            finally:
                srv.shutdown()
                t.join()

    def test_lan_shared_access_host_validation_and_token_auth(self) -> None:
        from urllib.error import HTTPError

        with HubServer(
            0,
            self.db_path,
            self.quotes_db,
            host="0.0.0.0",
            access_token="team-secret-8899",
            require_token_on_loopback=True,
            enable_scheduler=False,
        ) as srv:
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            port = srv.server_port
            base = f"http://127.0.0.1:{port}"
            lan_host = f"192.168.10.88:{port}"
            try:
                # 1. Public UI & auth status work with LAN Host header
                req_status = Request(
                    base + "/api/auth/status",
                    headers={"Host": lan_host},
                )
                with urlopen(req_status, timeout=5) as rs:
                    st = json.loads(rs.read())
                self.assertTrue(st["authRequired"])
                self.assertFalse(st["authenticated"])
                self.assertTrue(st["lan"]["lanActive"])

                # 2. Protected endpoint returns 401 without token/cookie
                req_unauth = Request(base + "/api/settings", headers={"Host": lan_host})
                with self.assertRaises(HTTPError) as ctx401:
                    urlopen(req_unauth, timeout=5)
                self.assertEqual(ctx401.exception.code, 401)
                ctx401.exception.close()

                # 3. Cross-site Origin mismatch returns 403 CSRF rejection
                req_csrf = Request(
                    base + "/api/auth/login",
                    data=json.dumps({"token": "team-secret-8899"}).encode(),
                    headers={
                        "Host": lan_host,
                        "Origin": "http://evil.attacker.example",
                        "Content-Type": "application/json",
                    },
                )
                with self.assertRaises(HTTPError) as ctx403:
                    urlopen(req_csrf, timeout=5)
                self.assertEqual(ctx403.exception.code, 403)
                ctx403.exception.close()

                # 4. Wrong token returns 401
                req_bad_login = Request(
                    base + "/api/auth/login",
                    data=json.dumps({"token": "wrong-pass"}).encode(),
                    headers={"Host": lan_host, "Content-Type": "application/json"},
                )
                with self.assertRaises(HTTPError) as ctx_bad:
                    urlopen(req_bad_login, timeout=5)
                self.assertEqual(ctx_bad.exception.code, 401)
                ctx_bad.exception.close()

                # 5. Correct token returns signed HttpOnly cookie (never exposing raw secret)
                req_ok_login = Request(
                    base + "/api/auth/login",
                    data=json.dumps({"token": "team-secret-8899"}).encode(),
                    headers={"Host": lan_host, "Content-Type": "application/json"},
                )
                with urlopen(req_ok_login, timeout=5) as rl:
                    set_cookie = rl.headers.get("Set-Cookie", "")
                    login_body = json.loads(rl.read())
                self.assertTrue(login_body["ok"])
                self.assertIn("hub_session=", set_cookie)
                self.assertIn("HttpOnly", set_cookie)
                self.assertNotIn("team-secret-8899", set_cookie)
                cookie_pair = set_cookie.split(";", 1)[0]

                # 6. Session cookie grants access to protected endpoints
                req_with_cookie = Request(
                    base + "/api/settings",
                    headers={"Host": lan_host, "Cookie": cookie_pair},
                )
                with urlopen(req_with_cookie, timeout=5) as r_ok:
                    settings_data = json.loads(r_ok.read())
                self.assertTrue(settings_data["lan"]["lanActive"])
                self.assertTrue(settings_data["lan"]["tokenConfigured"])

                # 7. REST API Bearer token header also authenticates without cookies
                req_bearer = Request(
                    base + "/api/v1/history",
                    headers={
                        "Host": lan_host,
                        "Authorization": "Bearer team-secret-8899",
                    },
                )
                with urlopen(req_bearer, timeout=5) as rb:
                    self.assertEqual(rb.status, 200)

                # 8. Saving new DPAPI LAN passcode persists encrypted (no plaintext in SQLite)
                req_save_tok = Request(
                    base + "/api/settings",
                    data=json.dumps(
                        {
                            "lan_share_enabled": True,
                            "lan_access_token": "dpapi-new-lan-pass-9922",
                        }
                    ).encode(),
                    headers={
                        "Host": lan_host,
                        "Cookie": cookie_pair,
                        "Content-Type": "application/json",
                    },
                )
                with urlopen(req_save_tok, timeout=5) as rs_tok:
                    self.assertEqual(rs_tok.status, 200)
                self.assertNotIn(b"dpapi-new-lan-pass-9922", self.db_path.read_bytes())
                # Old session cookie is automatically invalidated when passcode rotates!
                with self.assertRaises(HTTPError) as ctx_rot:
                    urlopen(req_with_cookie, timeout=5)
                self.assertEqual(ctx_rot.exception.code, 401)
                ctx_rot.exception.close()
            finally:
                srv.shutdown()
                t.join()

    def test_100ppi_spot_table_unit_prefix_normalization_and_no_unwanted_browser_gate(self) -> None:
        from agents.verifier import try_deterministic_unit_conversion
        from agents.worker_detail import select_detail_candidates
        from agents.worker_public import normalize_extracted_price_and_unit
        from tools.hybrid_extractors import (
            extract_100ppi_table_offers,
            extract_1688_search_cards,
        )

        # 1. 生意社 100ppi spot quote table extraction with grade preference (T30S over M800E)
        ppi_html = """
        <html><body><table>
            <tr><th>商品名称</th><th>规格</th><th>品牌/产地</th><th>报价</th><th>报价类型</th><th>交货地</th><th>交易商</th><th>发布时间</th></tr>
            <tr><td>PP</td><td>M800E</td><td>大正化工</td><td>13300元/吨</td><td>市场价</td><td>上海</td><td>上海某新材料有限公司 VIP</td><td>2026-12-29</td></tr>
            <tr><td>PP</td><td>牌号:T30S;用途级别:拉丝级;</td><td>宁波富德</td><td><a href="detail-24135714.html">10800元/吨</a></td><td>市场价</td><td>浙江省/宁波市</td><td>余姚中昊塑料有限公司 VIP</td><td>2026-12-29</td></tr>
        </table></body></html>
        """
        ppi_offers = extract_100ppi_table_offers(
            ppi_html,
            base_url="https://www.100ppi.com/mprice/plist-1-414-1.html",
            target_spec="T30S 注塑级",
            max_items=5,
        )
        self.assertEqual(len(ppi_offers), 1)
        self.assertEqual(ppi_offers[0]["platform_label"], "生意社现货")
        self.assertEqual(ppi_offers[0]["price_cny"], 10800.0)
        self.assertEqual(ppi_offers[0]["unit"], "吨")
        self.assertEqual(ppi_offers[0]["shop_name"], "余姚中昊塑料有限公司")
        self.assertEqual(ppi_offers[0]["url"], "https://www.100ppi.com/mprice/detail-24135714.html")

        # 2. 1688 public directory wrapped <a> card: clean shipping noise & extract enterprise name
        pub_1688_html = """
        <div><a href="https://detail.1688.com/offer/902420234528.html">
            PP中石化茂名T30S 均聚物拉丝级聚丙烯 ¥ 7 .8 1千克起订 48小时发货 退货包运费 东莞市燚鸿塑胶有限公司 诚信通2年
        </a></div>
        """
        cards = extract_1688_search_cards(pub_1688_html)
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0]["price_cny"], 7.8)
        self.assertEqual(cards[0]["shop_name"], "东莞市燚鸿塑胶有限公司")
        self.assertNotIn("退货包运费", cards[0]["title"])

        # 3. Normalize LLM long description garbage in `price_text` & `元/吨` prefix in `unit`
        p_num, p_txt, p_unit = normalize_extracted_price_and_unit(
            8100.0,
            "现货供应注塑级PP拉丝级PP-T30S聚丙烯颗粒塑胶原料抚顺石化整车批发",
            "元/吨",
        )
        self.assertEqual(p_num, 8100.0)
        self.assertEqual(p_unit, "吨")
        self.assertEqual(p_txt, "¥8100/吨")

        # 4. Verifier deterministic unit conversion handles '元/kg' and '元/吨' prefixes cleanly
        u_kg, _ = try_deterministic_unit_conversion(
            {"title": "镇海炼化 PP T30S", "effective_price_cny": 7.5, "unit": "元/kg", "price_text": "￥7.50"},
            product_name="PP T30S",
            target_unit="元/kg",
        )
        self.assertEqual(u_kg, 7.5)
        u_ton, _ = try_deterministic_unit_conversion(
            {"title": "抚顺石化 PP T30S", "effective_price_cny": 8100.0, "unit": "元/吨", "price_text": "8100"},
            product_name="PP T30S",
            target_unit="元/kg",
        )
        self.assertEqual(u_ton, 8.1)

        # 5. Detail candidate selector skips unchecked browser platforms (e.g. skips 1688 when only browser_jd is enabled)
        mixed_raw = [
            {
                "product_name": "保温杯",
                "channel": "public_b2b",
                "url": "https://detail.1688.com/offer/730591014791.html",
                "price_cny": 14.0,
            },
            {
                "product_name": "保温杯",
                "channel": "browser_jd",
                "url": "https://item.jd.com/10001234.html",
                "price_cny": 39.9,
            },
        ]
        sel = select_detail_candidates(
            mixed_raw,
            already_inspected=set(),
            enabled_channels=["search_grounding", "public_b2b", "browser_jd"],
        )
        self.assertEqual(len(sel), 1)
        self.assertIn("item.jd.com", sel[0]["url"])


if __name__ == "__main__":
    unittest.main()
