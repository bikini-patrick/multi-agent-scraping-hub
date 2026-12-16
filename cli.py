"""Command-line runner for the standalone Multi-Agent Web Scraping Hub (v2)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

HUB_DIR = Path(__file__).resolve().parent
if str(HUB_DIR) not in sys.path:
    sys.path.insert(0, str(HUB_DIR))

from config import HubKeyStore
from graph import execute_multi_agent_task
from storage_hub import QuoteHistoryStore


def cli_emit(entry: dict[str, Any]) -> None:
    ts = entry.get("timestamp", "")[11:19]
    agent = entry.get("agent", "Agent")
    detail = entry.get("detail", "")
    print(f"[{ts}] [{agent}] {detail}", flush=True)


def cli_human_gate(info: dict[str, Any]) -> str:
    print("\n" + "=" * 68, flush=True)
    print(f"⚠️  [人机协同暂停] 渠道: {info.get('channel')}", flush=True)
    print(f"   原因: {info.get('reason')}", flush=True)
    print(f"   当前页面: {info.get('current_url')}", flush=True)
    print("   请在已打开的本地浏览器窗口中手动完成登录或验证（程序绝不自动绕过验证码）。", flush=True)
    try:
        ans = input("   完成后按 [Enter] 继续采集，或输入 [s] 跳过该渠道: ").strip().lower()
    except EOFError:
        return "skip"
    print("=" * 68 + "\n", flush=True)
    return "skip" if ans.startswith("s") else "continue"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="独立多智能体协同网页商品采集中枢 v2 (CLI)"
    )
    parser.add_argument(
        "query",
        nargs="?",
        default="",
        help="采集任务描述，例如：'采购 500kg PP T30S聚丙烯颗粒 的多渠道阶梯报价'",
    )
    parser.add_argument(
        "--provider",
        choices=["qwen", "ollama", "deepseek"],
        default="qwen",
        help="总指挥与解析使用的模型服务（qwen / ollama / deepseek，默认 qwen）",
    )
    parser.add_argument(
        "--channels",
        default="search_grounding,public_b2b",
        help="逗号分隔的启用渠道: search_grounding,public_b2b,browser_1688,browser_taobao,browser_jd",
    )
    parser.add_argument(
        "--url",
        action="append",
        default=[],
        help="附加指定采集的网址（支持详情页或陌生商城首页自主探索）",
    )
    parser.add_argument(
        "--no-detail",
        action="store_true",
        help="关闭二级商品详情页 SKU / 阶梯价深采",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="忽略本地 SQLite 缓存，强制重新采集",
    )
    parser.add_argument(
        "--history",
        nargs="?",
        const="*",
        default=None,
        help="查看本地 SQLite 历史比价记录（可传入商品名过滤）",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="浏览器使用无头模式（遇到需登录/验证页面将自动安全跳过）",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=2,
        help="最大协同补采轮次（默认 2）",
    )
    parser.add_argument(
        "--set-key",
        nargs=2,
        metavar=("PROVIDER", "API_KEY"),
        help="加密保存模型密钥到本独立框架，例如 --set-key qwen sk-xxx",
    )
    parser.add_argument(
        "--out",
        default="",
        help="将完整结构化结果导出为 JSON 文件路径",
    )
    args = parser.parse_args()

    store = HubKeyStore()
    hist_store = QuoteHistoryStore()

    if args.set_key:
        prov, key_val = args.set_key
        store.save({prov.lower(): key_val})
        print(f"已加密保存 {prov} API Key 至 {store.path}", flush=True)
        if not args.query and args.history is None:
            return 0

    if args.history is not None:
        kw = "" if args.history == "*" else args.history
        rows = hist_store.get_product_history(kw, limit=30)
        if not rows:
            print("暂无历史比价记录。", flush=True)
        for r in rows:
            print(
                f"[{r['recorded_at'][:19]}] {r['product_name']} ({r['purchase_scale']}) | "
                f"样本:{r['offer_count']} | 最低:¥{r['min_price']:.2f} | 均价:¥{r['mean_price']:.2f} ({r['target_unit']})",
                flush=True,
            )
        if not args.query:
            return 0

    query = args.query.strip()
    if not query:
        try:
            query = input("请输入采集任务需求: ").strip()
        except EOFError:
            query = ""
    if not query:
        print("未输入采集任务，已退出。", file=sys.stderr)
        return 1

    channels = [c.strip() for c in args.channels.split(",") if c.strip()]
    print(
        f"\n🚀 启动多智能体采集中枢 v2 | 模型: {args.provider} | 渠道: {channels} | 详情深采: {not args.no_detail}\n",
        flush=True,
    )

    result = execute_multi_agent_task(
        query,
        provider=args.provider,
        enabled_channels=channels,
        direct_urls=args.url,
        headless=args.headless,
        deep_detail=not args.no_detail,
        use_cache=not args.no_cache,
        force_refresh=args.no_cache,
        persistent_browser=False,
        max_rounds=max(1, min(args.max_rounds, 3)),
        history_store=hist_store,
        human_gate_handler=cli_human_gate,
        emit=cli_emit,
    )

    print("\n" + "=" * 72, flush=True)
    print(result.get("final_markdown", "未生成报告"), flush=True)
    print("=" * 72, flush=True)

    if args.out:
        out_path = Path(args.out)
        out_path.write_text(
            json.dumps(
                {
                    "user_request": query,
                    "summaries": result.get("summaries", []),
                    "raw_offers_count": len(result.get("raw_offers", [])),
                    "detail_offers_count": len(result.get("detail_offers", [])),
                    "worker_errors": result.get("worker_errors", []),
                    "agent_logs": result.get("agent_logs", []),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\n💾 结构化结果已保存至: {out_path.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
