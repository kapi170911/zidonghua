#!/usr/bin/env python3
"""
全球多资产宏观 AI 量化工作组 v6 目标波动率增强跑批脚本
------------------------------------------------
v5 升级亮点（15 全球资产 × 4 大低相关资产类别 × 5 大策略族）：
  1. 资产池扩充至 15 个全球标的：
     - 国内大宗商品期货（7）：SC0、AU0、CU0、AL0、V0、M0、P0
     - 美股与外盘期货（5）：SPY、QQQ、NVDA、GC=F、CL=F
     - 新增宏观避险与另类低相关资产（3）：TLT（20年期美债）、UUP（美元指数）、BTC-USD（比特币）
  2. 跨时区周频+日频双频相关性矩阵：精准捕获中美时差同源敞口（AU0/GC=F、SC0/CL=F）并自动降权；
  3. 真实 VRP 对冲现金垫：倒挂避险区下，美股仓位在归一化后再缩至 75%，释放资金留作真实现金/Put 缓冲；
  4. 新增第 5 策略族 TSMOM_Macro（60/120 长周期时间序列动量），全面提升跨市场组合夏普。
"""

from __future__ import annotations

import csv
import json
import math
import os
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

from ai_quant_engine import AutoDeploymentAgent, CIOAgent, PortfolioOptimizerAgent
from fetch_market_data import fetch_cn_futures, fetch_yahoo

CN_COMMODITIES: List[Dict[str, str]] = [
    {"symbol": "SC0", "name": "原油", "en_name": "Crude Oil", "exchange": "INE", "market": "CN_FUTURES"},
    {"symbol": "AU0", "name": "黄金", "en_name": "Gold", "exchange": "SHFE", "market": "CN_FUTURES"},
    {"symbol": "CU0", "name": "铜", "en_name": "Copper", "exchange": "SHFE", "market": "CN_FUTURES"},
    {"symbol": "AL0", "name": "铝", "en_name": "Aluminum", "exchange": "SHFE", "market": "CN_FUTURES"},
    {"symbol": "V0", "name": "PVC", "en_name": "PVC", "exchange": "DCE", "market": "CN_FUTURES"},
    {"symbol": "M0", "name": "豆粕", "en_name": "Soymeal", "exchange": "DCE", "market": "CN_FUTURES"},
    {"symbol": "P0", "name": "棕榈油", "en_name": "Palm Oil", "exchange": "DCE", "market": "CN_FUTURES"},
]

GLOBAL_CORE: List[Dict[str, str]] = [
    {"symbol": "SPY", "name": "标普500 ETF", "en_name": "S&P 500", "exchange": "NYSE", "market": "US_EQUITY"},
    {"symbol": "QQQ", "name": "纳指100 ETF", "en_name": "Nasdaq 100", "exchange": "NASDAQ", "market": "US_EQUITY"},
    {"symbol": "NVDA", "name": "英伟达", "en_name": "NVIDIA", "exchange": "NASDAQ", "market": "US_EQUITY"},
    {"symbol": "GC=F", "name": "COMEX黄金", "en_name": "COMEX Gold", "exchange": "COMEX", "market": "GLOBAL_FUTURES"},
    {"symbol": "CL=F", "name": "WTI原油", "en_name": "WTI Crude", "exchange": "NYMEX", "market": "GLOBAL_FUTURES"},
]

MACRO_HEDGE_ALT: List[Dict[str, str]] = [
    {"symbol": "TLT", "name": "20年期美债 ETF", "en_name": "US 20Y Bond", "exchange": "NASDAQ", "market": "MACRO_RATES"},
    {"symbol": "UUP", "name": "美元指数 ETF", "en_name": "US Dollar", "exchange": "NYSE", "market": "MACRO_FX"},
    {"symbol": "BTC-USD", "name": "比特币", "en_name": "Bitcoin", "exchange": "CRYPTO", "market": "DIGITAL_ASSET"},
]


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def black_scholes_greeks(spot: float, strike: float, t_years: float, rate: float, iv: float, option_type: str = "put") -> Dict[str, float]:
    if spot <= 0 or strike <= 0 or t_years <= 0 or iv <= 0:
        return {"price": 0.0, "delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0}
    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (rate + 0.5 * iv * iv) * t_years) / (iv * sqrt_t)
    d2 = d1 - iv * sqrt_t
    if option_type.lower() == "put":
        price = strike * math.exp(-rate * t_years) * _norm_cdf(-d2) - spot * _norm_cdf(-d1)
        delta = _norm_cdf(d1) - 1.0
        theta = (-(spot * _norm_pdf(d1) * iv) / (2.0 * sqrt_t) + rate * strike * math.exp(-rate * t_years) * _norm_cdf(-d2)) / 365.0
    else:
        price = spot * _norm_cdf(d1) - strike * math.exp(-rate * t_years) * _norm_cdf(d2)
        delta = _norm_cdf(d1)
        theta = (-(spot * _norm_pdf(d1) * iv) / (2.0 * sqrt_t) - rate * strike * math.exp(-rate * t_years) * _norm_cdf(d2)) / 365.0
    return {
        "price": round(price, 3), "delta": round(delta, 4),
        "gamma": round(_norm_pdf(d1) / (spot * iv * sqrt_t), 5),
        "vega": round((spot * _norm_pdf(d1) * sqrt_t) / 100.0, 4),
        "theta": round(theta, 4),
    }


def compute_options_vol_monitor(spy_csv: Path, data_dir: Path) -> Optional[Dict[str, object]]:
    if not spy_csv.exists():
        return None
    closes: List[float] = []
    with open(spy_csv, "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                closes.append(float(r["close"]))
            except (KeyError, ValueError):
                pass
    if len(closes) < 25:
        return None
    rets = [(closes[i] / closes[i - 1]) - 1.0 for i in range(len(closes) - 20, len(closes))]
    mean_r = sum(rets) / len(rets)
    rv20 = math.sqrt(sum((r - mean_r) ** 2 for r in rets) / max(1, len(rets) - 1)) * math.sqrt(252.0)

    vix_level = None
    vix_csv = data_dir / "VIX.csv"
    try:
        fetch_yahoo("^VIX", period="6mo", interval="1d", out_path=str(vix_csv))
        with open(vix_csv, "r", encoding="utf-8-sig") as f:
            vix_rows = list(csv.DictReader(f))
            if vix_rows:
                vix_level = float(vix_rows[-1]["close"]) / 100.0
    except Exception:
        vix_level = None

    spot = closes[-1]
    iv_ref = vix_level if vix_level else max(rv20, 0.15)
    vrp = (vix_level - rv20) if vix_level is not None else None
    if vrp is None:
        regime = "仅本地 RV20（VIX 未拉取）"
    elif vrp >= 0.03:
        regime = "高溢价区（适合期权卖方/备兑增强）"
    elif vrp <= -0.02:
        regime = "倒挂避险区（美股实打实缩至 75%，释放真实对冲现金垫）"
    else:
        regime = "中性区（按标准风险平价配仓）"

    return {
        "spy_spot": round(spot, 2), "rv20_pct": round(rv20 * 100.0, 2),
        "vix_pct": round(vix_level * 100.0, 2) if vix_level is not None else None,
        "vrp_pct": round(vrp * 100.0, 2) if vrp is not None else None,
        "regime": regime,
        "atm_30d_put_ref": black_scholes_greeks(spot, round(spot), 30 / 365.0, 0.042, iv_ref, "put"),
    }


def sanitize_bars_csv(csv_path: Path) -> int:
    valid_by_date: Dict[str, List[str]] = {}
    removed = 0
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            try:
                d = str(row["date"]).strip()[:10]
                o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
                v = float(row.get("volume", 0.0) or 0.0)
            except (KeyError, ValueError, TypeError):
                removed += 1
                continue
            if not d or o <= 0 or h <= 0 or l <= 0 or c <= 0 or h < l:
                removed += 1
                continue
            if d in valid_by_date:
                removed += 1
            valid_by_date[d] = [d, f"{o:.4f}", f"{h:.4f}", f"{l:.4f}", f"{c:.4f}", f"{v:.2f}"]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "open", "high", "low", "close", "volume"])
        w.writerows(valid_by_date[d] for d in sorted(valid_by_date.keys()))
    return removed


def generate_v6_dashboard_chart(
    summary_rows: List[Dict[str, object]],
    portfolio_res: Dict[str, object],
    date_tag: str,
    out_path: Path,
) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    plot_rows = [r for r in summary_rows if r.get("oos_return") is not None]
    if not plot_rows:
        return False

    fig_w = max(13.0, len(plot_rows) * 0.92)
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(fig_w, 11.4), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    curve = portfolio_res.get("equity_curve") or []
    vt_curve = portfolio_res.get("vol_target_curve") or []
    pm = portfolio_res.get("portfolio_metrics") or {}
    vtm = portfolio_res.get("vol_target_metrics") or {}
    vti = portfolio_res.get("vol_target_info") or {}
    if curve:
        ys = [float(v) for _, v in curve]
        xs = list(range(len(ys)))
        cap = float(portfolio_res.get("portfolio_capital", 1000000.0))
        if vt_curve and len(vt_curve) == len(curve):
            vt_ys = [float(v) for _, v in vt_curve]
            ax1.plot(xs, vt_ys, color="#4F46E5", linewidth=2.3, label=f"v6 Vol-Target {vti.get('target_vol_pct', 12.0)}% (Avg {vti.get('avg_leverage', 1.0):.1f}x, Net of 2.0% Carry)")
            ax1.fill_between(xs, cap, vt_ys, where=[y >= cap for y in vt_ys], color="#6366F1", alpha=0.13)
        ax1.plot(xs, ys, color="#0F766E", linewidth=1.6, linestyle="--", label="v6 Base 1.0x Risk-Parity")
        ax1.axhline(cap, color="#374151", linestyle="--", linewidth=0.9, label=f"Initial ({cap:,.0f})")
        ax1.axhline(cap * 0.80, color="#DC2626", linestyle=":", linewidth=1.2, label="20% Hard Stop")
        ax1.set_title(
            f"AI Quant v6 ({date_tag}) — Vol-Target 12%: {vtm.get('total_return', 0):+.1%} (Sharpe {vtm.get('sharpe', 0):.2f}, DD {vtm.get('max_drawdown', 0):.1%}) | Base 1x: {pm.get('total_return', 0):+.1%} (DD {pm.get('max_drawdown', 0):.1%})",
            fontsize=10.6, fontweight="bold", pad=8,
        )
        ax1.set_ylabel("Portfolio Equity")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ax1.legend(loc="upper left", fontsize=8.5)
        tick_idx = [0, len(xs) // 2, len(xs) - 1]
        ax1.set_xticks(tick_idx)
        ax1.set_xticklabels([curve[i][0] for i in tick_idx], fontsize=8.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    weights = portfolio_res.get("weights") or {}
    w_labels = [f"{r['symbol']}\n{r.get('en_name', '')}" for r in plot_rows]
    w_vals = [float(weights.get(str(r["symbol"]), 0.0)) * 100.0 for r in plot_rows]
    bars_w = ax2.bar(w_labels, w_vals, color="#2563EB", width=0.55, edgecolor="#1F2937", linewidth=0.5)
    ax2.set_title("Final Portfolio Weights (%) — Dual-Frequency Corr De-dup + Risk Parity + Real VRP Cash Buffer", fontsize=10.8, fontweight="bold", pad=8)
    ax2.set_ylabel("Weight (%)")
    ax2.set_ylim(0, max(w_vals + [18.0]) * 1.28)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, wv in zip(bars_w, w_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, wv + 0.4, f"{wv:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    rets_pct = [float(r["oos_return"]) * 100.0 for r in plot_rows]
    tiers = [str(r.get("tier", "TIER_C_VETO")) for r in plot_rows]
    colors = ["#10B981" if t == "TIER_A_FULL" else ("#F59E0B" if t == "TIER_B_HALF" else "#EF4444") for t in tiers]
    bars_r = ax3.bar(w_labels, rets_pct, color=colors, width=0.55, edgecolor="#1F2937", linewidth=0.5)
    ax3.axhline(0, color="#6B7280", linewidth=0.9)
    ax3.set_title("Per-Asset OOS Return (%) Across 15 Global Assets [Green=Tier A, Amber=Tier B 50%, Red=VETO]", fontsize=10.8, fontweight="bold", pad=8)
    ax3.set_ylabel("OOS Return (%)")
    max_abs = max([abs(x) for x in rets_pct] + [10.0])
    ax3.set_ylim(min(min(rets_pct) - max_abs * 0.25, -18), max(rets_pct) + max_abs * 0.28)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    for bar, ret, t in zip(bars_r, rets_pct, tiers):
        tag = "A" if t == "TIER_A_FULL" else ("B" if t == "TIER_B_HALF" else "C")
        y_pos = ret + max_abs * 0.04 if ret >= 0 else ret - max_abs * 0.04
        va = "bottom" if ret >= 0 else "top"
        ax3.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{ret:+.1f}%\n[T-{tag}]", ha="center", va=va, fontsize=7.3, fontweight="bold")

    plt.tight_layout(h_pad=2.2)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def push_wechat_brief(title: str, markdown_body: str) -> None:
    webhook = os.getenv("WECHAT_WEBHOOK_URL", "").strip()
    if webhook:
        payload = json.dumps({"msgtype": "markdown", "markdown": {"content": markdown_body[:3800]}}).encode("utf-8")
        try:
            with urllib.request.urlopen(urllib.request.Request(webhook, data=payload, headers={"Content-Type": "application/json"}), timeout=15) as resp:
                print(f"[微信推送] 企业微信状态: {resp.status}")
        except Exception as exc:
            print(f"[微信推送] 企业微信失败: {exc}")

    pp_token = os.getenv("PUSHPLUS_TOKEN", "").strip()
    if pp_token:
        payload = json.dumps({"token": pp_token, "title": title, "content": markdown_body, "template": "markdown"}).encode("utf-8")
        try:
            with urllib.request.urlopen(urllib.request.Request("https://www.pushplus.plus/send", data=payload, headers={"Content-Type": "application/json"}), timeout=15) as resp:
                print(f"[微信推送] PushPlus 状态: {resp.status}")
        except Exception as exc:
            print(f"[微信推送] PushPlus 失败: {exc}")


def run_asset_group(
    assets: List[Dict[str, str]],
    cio: CIOAgent,
    deployer: AutoDeploymentAgent,
    data_dir: Path,
    history_dir: Path,
    date_tag: str,
    offline_only: bool = False,
) -> tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    rows, active_for_portfolio = [], []
    for item in assets:
        sym = item["symbol"]
        safe_sym = sym.replace("=", "_").replace("^", "").replace("-", "_")
        csv_path = data_dir / f"{safe_sym}.csv"
        audit_path = history_dir / f"{date_tag}_{safe_sym}_audit_v6.json"

        row: Dict[str, object] = {
            "symbol": sym, "name": item["name"], "en_name": item["en_name"],
            "exchange": item["exchange"], "market": item["market"],
            "tier": "ERROR", "tier_label": "拉取失败", "cleaned_bars": 0,
        }
        try:
            if not offline_only:
                if item["market"] == "CN_FUTURES":
                    fetch_cn_futures(sym, str(csv_path))
                else:
                    fetch_yahoo(sym, period="5y", interval="1d", out_path=str(csv_path))
            elif not csv_path.exists():
                raise FileNotFoundError(f"离线模式缺少 {csv_path}")

            row["cleaned_bars"] = sanitize_bars_csv(csv_path)
            report, selected_rets = cio.run_pipeline(csv_path=str(csv_path), output_json=str(audit_path))
            deploy_event = deployer.reconcile(sym, report, date_tag)

            selected_name = report.get("selected_strategy")
            best = (
                next((c for c in report["candidates"] if c["strategy"] == selected_name), None)
                if selected_name
                else max(report["candidates"], key=lambda c: c["score"])
            )
            oos = best["out_of_sample"]
            row.update({
                "tier": report["selected_tier"],
                "tier_label": report["selected_tier_label"],
                "allocation_ratio": report["allocation_ratio"],
                "selected_strategy": selected_name or f"空仓(最优候选:{best['strategy']})",
                "oos_return": oos["total_return"],
                "oos_sharpe": oos["sharpe"],
                "oos_max_dd": oos["max_drawdown"],
                "num_trades": oos["num_trades"],
                "final_equity": best["oos_final_equity"],
                "killed_by_risk": oos["killed_by_risk"],
                "deploy_action": deploy_event["action"],
                "deploy_note": deploy_event["note"],
            })
            if float(report["allocation_ratio"]) > 0 and selected_rets:
                active_for_portfolio.append({
                    "symbol": sym, "name": item["name"], "market": item["market"],
                    "tier": report["selected_tier"], "allocation_ratio": report["allocation_ratio"],
                    "oos_sharpe": oos["sharpe"],
                    "returns_by_date": selected_rets,
                })
        except Exception as exc:
            row["error"] = str(exc)
        rows.append(row)
    return rows, active_for_portfolio


def main() -> None:
    initial_capital, max_dd = 100000.0, 0.20
    offline_only = os.getenv("OFFLINE_TEST_MODE", "0") == "1"

    data_dir, reports_dir = Path("data"), Path("reports")
    history_dir = reports_dir / "history"
    data_dir.mkdir(parents=True, exist_ok=True)
    history_dir.mkdir(parents=True, exist_ok=True)

    bj_now = datetime.now(timezone(timedelta(hours=8)))
    date_tag = bj_now.strftime("%Y-%m-%d")

    cio = CIOAgent(initial_capital=initial_capital, max_drawdown_limit=max_dd)
    deployer = AutoDeploymentAgent(roster_path=reports_dir / "active_roster.json")

    cn_rows, cn_active = run_asset_group(CN_COMMODITIES, cio, deployer, data_dir, history_dir, date_tag, offline_only=offline_only)
    global_rows, global_active = run_asset_group(GLOBAL_CORE, cio, deployer, data_dir, history_dir, date_tag, offline_only=offline_only)
    macro_rows, macro_active = run_asset_group(MACRO_HEDGE_ALT, cio, deployer, data_dir, history_dir, date_tag, offline_only=offline_only)
    deployer.save()

    all_rows = cn_rows + global_rows + macro_rows
    opt_monitor = compute_options_vol_monitor(data_dir / "SPY.csv", data_dir) if not offline_only else None
    vrp_pct = opt_monitor.get("vrp_pct") if opt_monitor else None

    optimizer = PortfolioOptimizerAgent(
        portfolio_capital=1000000.0,
        corr_threshold=0.50,
        max_single_weight=0.20,
        max_defensive_weight=0.18,
        target_portfolio_vol=0.12,
        max_portfolio_leverage=3.0,
        financing_rate_annual=0.020,
    )
    portfolio_res = optimizer.optimize_and_simulate(cn_active + global_active + macro_active, vrp_pct=vrp_pct)
    weights_map = portfolio_res.get("weights") or {}

    port_audit = {k: v for k, v in portfolio_res.items() if k not in ("equity_curve", "vol_target_curve")}
    (reports_dir / "portfolio_v6_audit.json").write_text(json.dumps(port_audit, ensure_ascii=False, indent=2), encoding="utf-8")

    tier_a_cnt = sum(1 for r in all_rows if r.get("tier") == "TIER_A_FULL")
    tier_b_cnt = sum(1 for r in all_rows if r.get("tier") == "TIER_B_HALF")
    tier_c_cnt = sum(1 for r in all_rows if r.get("tier") == "TIER_C_VETO")

    (history_dir / f"{date_tag}_summary.json").write_text(
        json.dumps({
            "engine_version": "v6.0_vol_target_alpha_portfolio",
            "run_at_beijing": bj_now.strftime("%Y-%m-%d %H:%M:%S"),
            "funnel_counts": {"tier_a": tier_a_cnt, "tier_b": tier_b_cnt, "tier_c": tier_c_cnt},
            "portfolio": port_audit,
            "options_vol_monitor": opt_monitor,
            "results": all_rows,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    chart_ok = generate_v6_dashboard_chart(all_rows, portfolio_res, date_tag, reports_dir / "daily_chart.png")

    pm = portfolio_res.get("portfolio_metrics") or {}
    vtm = portfolio_res.get("vol_target_metrics") or {}
    vti = portfolio_res.get("vol_target_info") or {}
    lines = [
        f"# 全球多资产宏观 AI 量化工作组 v6 每日战报（{date_tag}）",
        "",
        f"- **运行时间（北京时间）**：{bj_now.strftime('%Y-%m-%d %H:%M:%S')} | **引擎**：v6.0（12 候选策略 × 15 全球资产 × 夏普倾斜 × 动态目标波动率）",
        f"- **三级准入漏斗**：Tier A 满仓 **{tier_a_cnt}** | Tier B 半仓 **{tier_b_cnt}** | Tier C 淘汰 **{tier_c_cnt}**",
    ]
    if vtm:
        lines.append(
            f"- **🚀 v6 进阶组合（目标波动 {vti.get('target_vol_pct', 12.0)}% | 均杠 {vti.get('avg_leverage', 1.0):.2f}x / 现杠 {vti.get('current_leverage', 1.0):.2f}x | 已扣 {vti.get('financing_rate_pct', 2.0)}% 融资成本）**："
            f"累计收益 **{vtm['total_return']:+.2%}** | 年化 **{vtm['annualized_return']:+.2%}** "
            f"| **夏普 {vtm['sharpe']:+.2f}** | 卡玛 **{vtm['calmar']:.2f}** "
            f"| **最大回撤 {vtm['max_drawdown']:.2%}** | 期末净值 **{vtm['final_equity']:,.2f}**"
        )
    if pm:
        lines.extend([
            f"- **🛡️ 1.0x 无杠杆基准（区间 {portfolio_res.get('eval_period')}）**："
            f"累计收益 **{pm['total_return']:+.2%}** | 年化 **{pm['annualized_return']:+.2%}** "
            f"| 夏普 **{pm['sharpe']:+.2f}** | 最大回撤 **{pm['max_drawdown']:.2%}** | 期末净值 **{pm['final_equity']:,.2f}**",
            f"- **资金配置与风控护栏**：已投 **{float(portfolio_res.get('total_invested_weight', 0)):.1%}** "
            f"| **现金/对冲缓冲 {float(portfolio_res.get('cash_buffer_weight', 0)):.1%}** "
            f"| 债汇防御总权重 **{float(portfolio_res.get('defensive_bond_fx_weight', 0)):.1%}**（上限 18%） | {portfolio_res.get('vrp_note')}",
        ])

    def _append_table(title: str, rows: List[Dict[str, object]]) -> None:
        lines.extend([
            "",
            title,
            "| 品种 | 代码 | 漏斗级别 | 组合最终权重 | 在役/候选策略 | 样本外收益 | 夏普 | 最大回撤 | 托管动作 |",
            "| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | :--- |",
        ])
        for r in rows:
            sym = str(r["symbol"])
            pw = float(weights_map.get(sym, 0.0))
            if r.get("oos_return") is not None:
                lines.append(
                    f"| {r['name']} | `{sym}` | {r['tier_label']} | **{pw:.1%}** "
                    f"| `{r['selected_strategy']}` | {float(r['oos_return']):+.2%} | {float(r['oos_sharpe']):+.2f} "
                    f"| {float(r['oos_max_dd']):.2%} | {r.get('deploy_action', '-')} |"
                )
            else:
                err = str(r.get("error", "未知错误")).replace("|", "/")[:42]
                lines.append(f"| {r['name']} | `{sym}` | 拉取失败 | 0.0% | - | - | - | - | {err} |")

    _append_table("## 一、国内大宗商品期货（7 品种）", cn_rows)
    _append_table("## 二、美股与外盘核心期货（5 品种）", global_rows)
    _append_table("## 三、宏观避险与另类低相关资产（债 / 汇 / 加密 3 品种）", macro_rows)

    high_pairs = portfolio_res.get("high_corr_pairs") or []
    lines.extend(["", "## 四、跨时区双频相关性预警与自动降权（阈值 |ρ| ≥ 0.50）"])
    if high_pairs:
        for p in high_pairs:
            lines.append(
                f"- **{p['pair']}**：有效相关性 `{p['corr_effective']:+.3f}`（日频 `{p['corr_daily']:+.3f}` / 跨时区周频 `{p['corr_weekly']:+.3f}`，重叠 {p['overlap_weeks']} 周）→ 已自动降权"
            )
    else:
        lines.append("- 当前活跃资产间全部 |ρ| < 0.50，跨市场分散度极佳。")

    if opt_monitor:
        put_ref = opt_monitor["atm_30d_put_ref"]
        lines.extend([
            "",
            "## 五、美股期权与波动率溢价监控（VRP 联动风控）",
            f"- **SPY**：{opt_monitor['spy_spot']} | **RV20**：{opt_monitor['rv20_pct']}% | **VIX**：{opt_monitor['vix_pct']}% | **VRP**：{opt_monitor['vrp_pct']}%",
            f"- **联动状态**：{opt_monitor['regime']}",
            f"- **30天平值 Put Greeks**：理论价 {put_ref['price']} | Delta {put_ref['delta']} | Vega {put_ref['vega']} | Theta {put_ref['theta']}/天",
        ])

    auto_events = [r for r in all_rows if r.get("deploy_action") in ("AUTO_DEPLOYED", "AUTO_REPLACED", "TIER_ADJUSTED", "EVICTED_TO_CASH")]
    if auto_events:
        lines.extend(["", "## 六、今日模拟盘自动托管替换记录"])
        for ev in auto_events:
            lines.append(f"- **{ev['symbol']}（{ev['name']}）**：[{ev['deploy_action']}] {ev['deploy_note']}")

    if chart_ok:
        lines.extend(["", "![v6 目标波动率增强组合每日看板](daily_chart.png)"])

    lines.append("\n> 注：本战报由 AI 量化工作组 v6 自动生成，严格限定于模拟盘研究与风控演进，不构成实盘投资建议。")
    (reports_dir / "latest_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if pm:
        wechat_brief = (
            f"### AI 量化 v6 全球宏观战报（{date_tag}）\n"
            f"> **组合夏普 {pm['sharpe']:+.2f}** | **最大回撤 {pm['max_drawdown']:.2%}** | **累计收益 {pm['total_return']:+.1%}** | **现金垫 {float(portfolio_res.get('cash_buffer_weight', 0)):.1%}**\n"
            f"> Tier A: {tier_a_cnt} | Tier B: {tier_b_cnt} | Tier C: {tier_c_cnt}\n\n"
            + "\n".join(
                f"- **{r['name']}({r['symbol']})**：权重 {float(weights_map.get(str(r['symbol']), 0.0)):.1%} | 夏普 {float(r['oos_sharpe']):+.2f}"
                for r in all_rows if r.get("oos_return") is not None and float(weights_map.get(str(r["symbol"]), 0.0)) > 0
            )
        )
        push_wechat_brief(f"【AI量化v6】夏普 {pm['sharpe']:+.2f} | 回撤 {pm['max_drawdown']:.1%}", wechat_brief)

    print(f"✅ v6 目标波动率增强组合跑批完成！组合夏普={pm.get('sharpe', 0):+.2f}, 回撤={pm.get('max_drawdown', 0):.2%}, 现金缓冲={float(portfolio_res.get('cash_buffer_weight', 0)):.1%}（绘图: {chart_ok}）")


if __name__ == "__main__":
    main()
