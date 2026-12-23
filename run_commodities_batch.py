#!/usr/bin/env python3
"""
7 大宗商品期货全自动批量模拟盘回测与每日审计脚本
--------------------------------------------------
覆盖品种（国内期货主力连续，AKShare 新浪接口）：
  - SC0 : 原油（上海国际能源交易中心 INE）
  - AU0 : 黄金（上海期货交易所 SHFE）
  - CU0 : 铜（上海期货交易所 SHFE）
  - AL0 : 铝（上海期货交易所 SHFE）
  - V0  : PVC（大连商品交易所 DCE）
  - M0  : 豆粕（大连商品交易所 DCE）
  - P0  : 棕榈油（大连商品交易所 DCE）

注意：
  本脚本仅使用公开日线历史/收盘数据进行全自动模拟盘验证；
  单品种初始资金 100,000（7 品种合计 700,000），硬回撤熔断 20%（单品种止损线 20,000）。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, List

from ai_quant_engine import CIOAgent
from fetch_market_data import fetch_cn_futures

COMMODITIES: List[Dict[str, str]] = [
    {"symbol": "SC0", "name": "原油", "exchange": "INE"},
    {"symbol": "AU0", "name": "黄金", "exchange": "SHFE"},
    {"symbol": "CU0", "name": "铜", "exchange": "SHFE"},
    {"symbol": "AL0", "name": "铝", "exchange": "SHFE"},
    {"symbol": "V0",  "name": "PVC", "exchange": "DCE"},
    {"symbol": "M0",  "name": "豆粕", "exchange": "DCE"},
    {"symbol": "P0",  "name": "棕榈油", "exchange": "DCE"},
]


def main() -> None:
    initial_capital = 100000.0
    max_dd = 0.20
    data_dir = Path("data")
    reports_dir = Path("reports")
    history_dir = reports_dir / "history"
    data_dir.mkdir(parents=True, exist_ok=True)
    history_dir.mkdir(parents=True, exist_ok=True)

    # 使用北京时间（UTC+8）标记每日运行快照
    bj_now = datetime.now(timezone(timedelta(hours=8)))
    date_tag = bj_now.strftime("%Y-%m-%d")

    summary_rows = []
    cio = CIOAgent(initial_capital=initial_capital, max_drawdown_limit=max_dd)

    for item in COMMODITIES:
        sym = item["symbol"]
        name = item["name"]
        csv_path = data_dir / f"{sym}.csv"
        audit_path = history_dir / f"{date_tag}_{sym}_audit.json"

        row: Dict[str, object] = {
            "symbol": sym,
            "name": name,
            "exchange": item["exchange"],
            "status": "ERROR",
        }
        try:
            fetch_cn_futures(sym, str(csv_path))
            report = cio.run_pipeline(csv_path=str(csv_path), output_json=str(audit_path))
            selected = report.get("selected_strategy")
            best = None
            if selected:
                best = next((c for c in report["candidates"] if c["strategy"] == selected), None)
            elif report["candidates"]:
                # 若均未通过风控门槛，展示夏普最高者以便人工排查原因
                best = max(report["candidates"], key=lambda c: c["out_of_sample"]["sharpe"])

            if best:
                oos = best["out_of_sample"]
                row.update({
                    "status": report["overall_status"],
                    "selected_strategy": selected or "无（未过风控门槛）",
                    "oos_period": report["out_of_sample_period"],
                    "oos_return": oos["total_return"],
                    "oos_sharpe": oos["sharpe"],
                    "oos_max_dd": oos["max_drawdown"],
                    "num_trades": oos["num_trades"],
                    "final_equity": best["oos_final_equity"],
                    "killed_by_risk": oos["killed_by_risk"],
                    "bars": report["total_bars"],
                })
            else:
                row["error"] = "无候选策略结果"
        except Exception as exc:
            row["error"] = str(exc)

        summary_rows.append(row)

    summary_json = {
        "run_at_beijing": bj_now.strftime("%Y-%m-%d %H:%M:%S"),
        "initial_capital_per_commodity": initial_capital,
        "total_initial_capital": initial_capital * len(COMMODITIES),
        "max_drawdown_limit": max_dd,
        "results": summary_rows,
    }
    with open(history_dir / f"{date_tag}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, ensure_ascii=False, indent=2)

    # 生成人类可读的每日汇总 Markdown
    lines = [
        f"# 大宗商品期货 7 品种 AI 模拟盘每日报告（{date_tag}）",
        "",
        f"- **运行时间（北京时间）**：{bj_now.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **资金口径**：单品种独立模拟 {initial_capital:,.0f}（7 品种合计 {initial_capital * len(COMMODITIES):,.0f}） | 硬回撤熔断 {max_dd:.0%}（单品种止损线 {initial_capital * max_dd:,.0f}）",
        "",
        "| 品种 | 代码 | 交易所 | 状态 | 入选策略 | 样本外收益 | 夏普 | 最大回撤 | 期末净值 | 成交笔数 |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary_rows:
        if r.get("oos_return") is not None:
            status_label = "通过" if r["status"] == "PAPER_LOOP_ACTIVE" else "未过门槛"
            lines.append(
                f"| {r['name']} | `{r['symbol']}` | {r['exchange']} | {status_label} "
                f"| `{r['selected_strategy']}` | {r['oos_return']:+.2%} | {r['oos_sharpe']:+.2f} "
                f"| {r['oos_max_dd']:.2%} | {r['final_equity']:,.2f} | {r['num_trades']} |"
            )
        else:
            err = str(r.get("error", "未知错误")).replace("|", "/")
            lines.append(
                f"| {r['name']} | `{r['symbol']}` | {r['exchange']} | 拉取失败 | - | - | - | - | - | {err} |"
            )

    lines.append("")
    lines.append("> 注：本表由 GitHub Actions 自动生成，仅作模拟盘研究与风控验证，不构成实盘投资建议。")
    (reports_dir / "latest_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"已完成 7 品种批量模拟盘测试（单品种 100,000），汇总报告已写入 reports/latest_summary.md")


if __name__ == "__main__":
    main()
