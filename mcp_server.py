"""Standard JSON-RPC 2.0 stdio MCP Server exposing Multi-Agent Scraping Hub as Agent Tools."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

HUB_DIR = Path(__file__).resolve().parent
if str(HUB_DIR) not in sys.path:
    sys.path.insert(0, str(HUB_DIR))

from graph import execute_multi_agent_task
from storage_hub import QuoteHistoryStore

SERVER_INFO = {
    "name": "multi-agent-scraping-hub",
    "version": "2.0.0",
}

MCP_TOOLS = [
    {
        "name": "multi_agent_quote",
        "description": (
            "调度多智能体集群（总指挥 + 联网检索/公开B2B/电商浏览器 + 二级详情页SKU深采 + 审核员）"
            "采集并交叉核验中国国内商品或工业原材料的批发价格、规格、阶梯价、起订量与真实来源链接。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "采购或比价任务描述（可包含采购量如 '采购500kg PP T30S聚丙烯颗粒'）",
                },
                "provider": {
                    "type": "string",
                    "enum": ["qwen", "ollama", "deepseek"],
                    "description": "驱动智能体的大模型服务（默认 qwen，支持局域网/本地 ollama）",
                },
                "channels": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": [
                            "search_grounding",
                            "public_b2b",
                            "browser_1688",
                            "browser_jd",
                            "browser_taobao",
                        ],
                    },
                    "description": "启用的采集智能体渠道列表，默认 ['search_grounding', 'public_b2b']",
                },
                "direct_urls": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "可选：指定采集的网页URL或陌生商城首页（支持自动探索站内搜索）",
                },
                "deep_detail": {
                    "type": "boolean",
                    "description": "是否点进详情页深采 SKU、净重与阶梯价（默认 true）",
                },
                "use_cache": {
                    "type": "boolean",
                    "description": "是否优先复用本地 SQLite 12小时内有效缓存（默认 true）",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "query_price_history",
        "description": "查询本地 SQLite 价格缓存快照与历史价格波动时间序列。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "product_name": {
                    "type": "string",
                    "description": "商品或原料名称关键词（留空则返回最近全部记录）",
                },
                "limit": {
                    "type": "integer",
                    "description": "返回条数上限（默认 20）",
                },
            },
        },
    },
]


def handle_rpc_request(req: dict[str, Any], store: QuoteHistoryStore) -> dict[str, Any] | None:
    method = req.get("method", "")
    req_id = req.get("id")
    params = req.get("params") or {}

    # Notifications have no id and expect no response
    if req_id is None:
        return None

    if method == "initialize":
        proto = params.get("protocolVersion") or "2024-11-05"
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

    if method == "tools/call":
        tool_name = params.get("name")
        args = params.get("arguments") or {}
        try:
            if tool_name == "multi_agent_quote":
                query = str(args.get("query") or "").strip()
                if not query:
                    raise ValueError("query 参数不能为空")
                channels = args.get("channels") or ["search_grounding", "public_b2b"]
                out = execute_multi_agent_task(
                    query,
                    provider=str(args.get("provider") or "qwen"),
                    enabled_channels=channels,
                    direct_urls=args.get("direct_urls") or [],
                    headless=True,
                    deep_detail=bool(args.get("deep_detail", True)),
                    use_cache=bool(args.get("use_cache", True)),
                    persistent_browser=False,
                    history_store=store,
                )
                payload = {
                    "markdown": out.get("final_markdown", ""),
                    "summaries": out.get("summaries", []),
                    "errors": out.get("worker_errors", []),
                }
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(payload, ensure_ascii=False, indent=2),
                            }
                        ],
                        "isError": False,
                    },
                }

            if tool_name == "query_price_history":
                pname = str(args.get("product_name") or "")
                lim = int(args.get("limit", 20))
                payload = {
                    "snapshots": store.list_recent_snapshots(limit=lim),
                    "history": store.get_product_history(pname, limit=lim),
                }
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(payload, ensure_ascii=False, indent=2),
                            }
                        ],
                        "isError": False,
                    },
                }

            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"未知工具: {tool_name}"},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"执行失败: {exc}"}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"不支持的方法: {method}"},
    }


def main() -> None:
    store = QuoteHistoryStore()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle_rpc_request(req, store)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
