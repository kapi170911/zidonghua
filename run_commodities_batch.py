#!/usr/bin/env python3
"""
7 大宗商品期货全自动批量模拟盘回测、绘图与每日审计脚本（v2）
------------------------------------------------------------
新增功能：
  1. 自动清洗历史脏 K 线（如 PVC 老数据中 high < low 的异常记录），解决拉取失败问题；
  2. 自动生成 reports/daily_chart.png（样本外收益率对比图 + 期末净值与 20% 止损线图），
     便于 GitHub Actions 直接随邮件发送。

资金口径：
  单品种独立模拟初始资金 100,000（7 品种合计 700,000），
  硬回撤熔断 20%（单品种止损线 20,000 / 净值红线 80,000）。
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List

from ai_quant_engine import CIOAgent
from fetch_market_data import fetch_cn_futures

COMMODITIES: List[Dict[str, str]] = [
    {"symbol": "SC0", "name": "原油", "en_name": "Crude Oil", "exchange": "INE"},
    {"symbol": "AU0", "name": "黄金", "en_name": "Gold", "exchange": "SHFE"},
    {"symbol": "CU0", "name": "铜", "en_name": "Copper", "exchange": "SHFE"},
    {"symbol": "AL0", "name": "铝", "en_name": "Aluminum", "exchange": "SHFE"},
    {"symbol": "V0", "name": "PVC", "en_name": "PVC", "exchange": "DCE"},
    {"symbol": "M0", "name": "豆粕", "en_name": "Soymeal", "exchange": "DCE"},
    {"symbol": "P0", "name": "棕榈油", "en_name": "Palm Oil", "exchange": "DCE"},
]


def sanitize_bars_csv(csv_path: Path) -> int:
    """清洗异常行情 K 线（如 high < low、价格 <= 0 或重复日期），返回剔除条数。"""
    valid_by_date: Dict[str, List[str]] = {}
    removed = 0

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                date_str = str(row["date"]).strip()[:10]
                o = float(row["open"])
                h = float(row["high"])
                l = float(row["low"])
                c = float(row["close"])
                v = float(row.get("volume", 0.0) or 0.0)
            except (KeyError, ValueError, TypeError):
                removed += 1
                continue

            if not date_str or o <= 0 or h <= 0 or l <= 0 or c <= 0 or h < l:
                removed += 1
                continue

            if date_str in valid_by_date:
                removed += 1
            valid_by_date[date_str] = [date_str, f"{o:.4f}", f"{h:.4f}", f"{l:.4f}", f"{c:.4f}", f"{v:.2f}"]

    sorted_rows = [valid_by_date[d] for d in sorted(valid_by_date.keys())]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "open", "high", "low", "close", "volume"])
        writer.writerows(sorted_rows)

    return removed


def generate_daily_chart(
    summary_rows: List[Dict[str, object]],
    date_tag: str,
    initial_capital: float,
    max_dd: float,
    out_path: Path,
) -> bool:
    """生成无中文乱码的英文/代码版每日 7 品种对比图（PNG）。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("未安装 matplotlib，跳过绘图。")
        return False

    plot_rows = [r for r in summary_rows if r.get("oos_return") is not None]
    if not plot_rows:
        print("无有效回测结果，跳过绘图。")
        return False

    labels = [
        f"{r['symbol']}\n{r.get('en_name', '')}"
        for r in plot_rows
    ]
    returns_pct = [float(r["oos_return"]) * 100.0 for r in plot_rows]
    equities = [float(r["final_equity"]) for r in plot_rows]
    passed = [r["status"] == "PAPER_LOOP_ACTIVE" for r in plot_rows]
    colors = ["#10B981" if ok else ("#3B82F6" if ret >= 0 else "#EF4444") for ok, ret in zip(passed, returns_pct)]
    kill_line = initial_capital * (1.0 - max_dd)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 7.6), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    # Top panel: OOS Return (%)
    bars1 = ax1.bar(labels, returns_pct, color=colors, width=0.58, edgecolor="#1F2937", linewidth=0.5)
    ax1.axhline(0, color="#6B7280", linewidth=0.9)
    ax1.set_title(f"7-Commodity AI Quant Paper Report ({date_tag}) — Out-of-Sample Return (%)", fontsize=12.5, fontweight="bold", pad=10)
    ax1.set_ylabel("OOS Return (%)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    max_abs = max([abs(x) for x in returns_pct] + [10.0])
    ax1.set_ylim(min(min(returns_pct) - max_abs * 0.22, -15), max(returns_pct) + max_abs * 0.26)
    for bar, ret, ok in zip(bars1, returns_pct, passed):
        tag = "PASS" if ok else "VETO"
        y_pos = ret + max_abs * 0.04 if ret >= 0 else ret - max_abs * 0.04
        va = "bottom" if ret >= 0 else "top"
        ax1.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{ret:+.1f}%\n[{tag}]", ha="center", va=va, fontsize=8.5, fontweight="bold", color="#111827")

    # Bottom panel: Final Equity vs Initial & Kill Switch
    bars2 = ax2.bar(labels, equities, color=colors, width=0.58, edgecolor="#1F2937", linewidth=0.5, alpha=0.92)
    ax2.axhline(initial_capital, color="#374151", linestyle="--", linewidth=1.2, label=f"Initial Capital ({initial_capital:,.0f})")
    ax2.axhline(kill_line, color="#DC2626", linestyle=":", linewidth=1.4, label=f"20% Hard Stop ({kill_line:,.0f})")
    ax2.set_title("Simulated Final Equity per Commodity (Green=PASS Risk Gate, Blue/Red=VETO)", fontsize=11.5, fontweight="bold", pad=8)
    ax2.set_ylabel("Final Equity")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5)
    eq_max = max(equities + [initial_capital])
    ax2.set_ylim(0, eq_max * 1.18)

    for bar, eq in zip(bars2, equities):
        ax2.text(bar.get_x() + bar.get_width() / 2, eq + eq_max * 0.02, f"{eq:,.0f}", ha="center", va="bottom", fontsize=8.5, color="#111827")

    plt.tight_layout(h_pad=2.4)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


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

    summary_rows: List[Dict[str, object]] = []
    cio = CIOAgent(initial_capital=initial_capital, max_drawdown_limit=max_dd)

    for item in COMMODITIES:
        sym = item["symbol"]
        name = item["name"]
        csv_path = data_dir / f"{sym}.csv"
        audit_path = history_dir / f"{date_tag}_{sym}_audit.json"

        row: Dict[str, object] = {
            "symbol": sym,
            "name": name,
            "en_name": item["en_name"],
            "exchange": item["exchange"],
            "status": "ERROR",
            "cleaned_bars": 0,
        }
        try:
            fetch_cn_futures(sym, str(csv_path))
            cleaned = sanitize_bars_csv(csv_path)
            row["cleaned_bars"] = cleaned
            if cleaned > 0:
                print(f"[{sym}] 已自动清洗 {cleaned} 条异常/重复历史 K 线。")

            report = cio.run_pipeline(csv_path=str(csv_path), output_json=str(audit_path))
            selected = report.get("selected_strategy")
            best = None
            if selected:
                best = next((c for c in report["candidates"] if c["strategy"] == selected), None)
            elif report["candidates"]:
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

    # 生成每日 PNG 对比图
    chart_path = reports_dir / "daily_chart.png"
    chart_ok = generate_daily_chart(summary_rows, date_tag, initial_capital, max_dd, chart_path)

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
            clean_note = f"（已洗{r['cleaned_bars']}条）" if r.get("cleaned_bars", 0) > 0 else ""
            lines.append(
                f"| {r['name']}{clean_note} | `{r['symbol']}` | {r['exchange']} | {status_label} "
                f"| `{r['selected_strategy']}` | {r['oos_return']:+.2%} | {r['oos_sharpe']:+.2f} "
                f"| {r['oos_max_dd']:.2%} | {r['final_equity']:,.2f} | {r['num_trades']} |"
            )
        else:
            err = str(r.get("error", "未知错误")).replace("|", "/")
            lines.append(
                f"| {r['name']} | `{r['symbol']}` | {r['exchange']} | 拉取失败 | - | - | - | - | - | {err} |"
            )

    lines.append("")
    if chart_ok:
        lines.append("![7 品种每日对比图](daily_chart.png)")
        lines.append("")
    lines.append("> 注：本表与图表由 GitHub Actions 自动生成，仅作模拟盘研究与风控验证，不构成实盘投资建议。")
    (reports_dir / "latest_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"已完成 7 品种批量模拟盘测试，报告已写入 reports/latest_summary.md（绘图成功: {chart_ok}）")


if __name__ == "__main__":
    main()
