#!/usr/bin/env python3
"""
全球多市场 AI 量化工作组全自动跑批脚本（v3）
------------------------------------------------
核心升级：
  1. 国内 7 大宗商品主力连续（AKShare）+ 美股 / 外盘大宗 / 期权波动率框架（Yahoo Finance）双市场并行；
  2. 接入 v3 三级准入漏斗（Tier A 正式满仓 / Tier B 半仓观察 / Tier C 淘汰）；
  3. 启用完全托管自动替换引擎（AutoDeploymentAgent），维护 reports/active_roster.json；
  4. 内置期权定价（Black-Scholes Greeks）与波动率风险溢价（VRP = VIX - SPY 20日已实现波动率）看板；
  5. 内置微信直推支持（环境变量配置 WECHAT_WEBHOOK_URL 或 PUSHPLUS_TOKEN 即可自动推送，未配置则安全跳过）；
  6. 完全兼容原 reports/latest_summary.md 与 reports/daily_chart.png 路径，无缝对接谷歌云盘自动同步。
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

from ai_quant_engine import AutoDeploymentAgent, CIOAgent
from fetch_market_data import fetch_cn_futures, fetch_yahoo

# 1. 国内大宗商品期货池（7 品种，人民币口径）
CN_COMMODITIES: List[Dict[str, str]] = [
    {"symbol": "SC0", "name": "原油", "en_name": "Crude Oil", "exchange": "INE", "market": "CN_FUTURES"},
    {"symbol": "AU0", "name": "黄金", "en_name": "Gold", "exchange": "SHFE", "market": "CN_FUTURES"},
    {"symbol": "CU0", "name": "铜", "en_name": "Copper", "exchange": "SHFE", "market": "CN_FUTURES"},
    {"symbol": "AL0", "name": "铝", "en_name": "Aluminum", "exchange": "SHFE", "market": "CN_FUTURES"},
    {"symbol": "V0", "name": "PVC", "en_name": "PVC", "exchange": "DCE", "market": "CN_FUTURES"},
    {"symbol": "M0", "name": "豆粕", "en_name": "Soymeal", "exchange": "DCE", "market": "CN_FUTURES"},
    {"symbol": "P0", "name": "棕榈油", "en_name": "Palm Oil", "exchange": "DCE", "market": "CN_FUTURES"},
]

# 2. 美股 / 外盘核心扩展池（Yahoo Finance，美元口径，可通过 ENABLE_GLOBAL_EXPANSION=0 关闭）
GLOBAL_ASSETS: List[Dict[str, str]] = [
    {"symbol": "SPY", "name": "标普500 ETF", "en_name": "S&P 500", "exchange": "NYSE", "market": "US_EQUITY"},
    {"symbol": "QQQ", "name": "纳指100 ETF", "en_name": "Nasdaq 100", "exchange": "NASDAQ", "market": "US_EQUITY"},
    {"symbol": "NVDA", "name": "英伟达", "en_name": "NVIDIA", "exchange": "NASDAQ", "market": "US_EQUITY"},
    {"symbol": "GC=F", "name": "COMEX黄金", "en_name": "COMEX Gold", "exchange": "COMEX", "market": "GLOBAL_FUTURES"},
    {"symbol": "CL=F", "name": "WTI原油", "en_name": "WTI Crude", "exchange": "NYMEX", "market": "GLOBAL_FUTURES"},
]


# -----------------------------
# 期权定价与波动率框架（Black-Scholes + VRP）
# -----------------------------
def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def black_scholes_greeks(
    spot: float, strike: float, t_years: float, rate: float, iv: float, option_type: str = "call"
) -> Dict[str, float]:
    """计算欧式期权理论价与核心 Greeks，为后续美股期权卖方/对冲策略提供底层接口。"""
    if spot <= 0 or strike <= 0 or t_years <= 0 or iv <= 0:
        return {"price": 0.0, "delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0}
    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (rate + 0.5 * iv * iv) * t_years) / (iv * sqrt_t)
    d2 = d1 - iv * sqrt_t

    if option_type.lower() == "put":
        price = strike * math.exp(-rate * t_years) * _norm_cdf(-d2) - spot * _norm_cdf(-d1)
        delta = _norm_cdf(d1) - 1.0
        theta = (
            -(spot * _norm_pdf(d1) * iv) / (2.0 * sqrt_t)
            + rate * strike * math.exp(-rate * t_years) * _norm_cdf(-d2)
        ) / 365.0
    else:
        price = spot * _norm_cdf(d1) - strike * math.exp(-rate * t_years) * _norm_cdf(d2)
        delta = _norm_cdf(d1)
        theta = (
            -(spot * _norm_pdf(d1) * iv) / (2.0 * sqrt_t)
            - rate * strike * math.exp(-rate * t_years) * _norm_cdf(d2)
        ) / 365.0

    gamma = _norm_pdf(d1) / (spot * iv * sqrt_t)
    vega = (spot * _norm_pdf(d1) * sqrt_t) / 100.0
    return {
        "price": round(price, 3),
        "delta": round(delta, 4),
        "gamma": round(gamma, 5),
        "vega": round(vega, 4),
        "theta": round(theta, 4),
    }


def compute_options_vol_monitor(spy_csv: Path, data_dir: Path) -> Optional[Dict[str, object]]:
    """计算 SPY 20 日已实现波动率（RV20）、VIX 隐含波动率及波动率风险溢价（VRP = VIX - RV20）。"""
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
    atm_put = black_scholes_greeks(spot=spot, strike=round(spot), t_years=30 / 365.0, rate=0.042, iv=iv_ref, option_type="put")
    vrp = (vix_level - rv20) if vix_level is not None else None

    if vrp is None:
        regime = "仅本地 RV20（VIX 未拉取）"
    elif vrp >= 0.03:
        regime = "高溢价区（适合期权卖方/备兑增强）"
    elif vrp <= -0.02:
        regime = "倒挂避险区（暂停卖方，适合买权对冲）"
    else:
        regime = "中性区（观望/按趋势仓位运行）"

    return {
        "spy_spot": round(spot, 2),
        "rv20_pct": round(rv20 * 100.0, 2),
        "vix_pct": round(vix_level * 100.0, 2) if vix_level is not None else None,
        "vrp_pct": round(vrp * 100.0, 2) if vrp is not None else None,
        "regime": regime,
        "atm_30d_put_ref": atm_put,
    }


# -----------------------------
# 数据清洗、绘图与微信推送
# -----------------------------
def sanitize_bars_csv(csv_path: Path) -> int:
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
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("未安装 matplotlib，跳过绘图。")
        return False

    plot_rows = [r for r in summary_rows if r.get("oos_return") is not None]
    if not plot_rows:
        return False

    labels = [f"{r['symbol']}\n{r.get('en_name', '')}" for r in plot_rows]
    returns_pct = [float(r["oos_return"]) * 100.0 for r in plot_rows]
    equities = [float(r["final_equity"]) for r in plot_rows]
    tiers = [str(r.get("tier", "TIER_C_VETO")) for r in plot_rows]

    def _color(t: str) -> str:
        if t == "TIER_A_FULL":
            return "#10B981"  # 绿色：正式满仓
        if t == "TIER_B_HALF":
            return "#F59E0B"  # 琥珀色：半仓观察
        return "#EF4444"      # 红色：淘汰

    colors = [_color(t) for t in tiers]
    kill_line = initial_capital * (1.0 - max_dd)

    fig_w = max(11.0, len(plot_rows) * 1.15)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(fig_w, 8.0), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    bars1 = ax1.bar(labels, returns_pct, color=colors, width=0.58, edgecolor="#1F2937", linewidth=0.5)
    ax1.axhline(0, color="#6B7280", linewidth=0.9)
    ax1.set_title(
        f"Global Multi-Market AI Quant v3 ({date_tag}) — OOS Return (%) [Green=Tier A, Amber=Tier B Half, Red=VETO]",
        fontsize=11.5, fontweight="bold", pad=10,
    )
    ax1.set_ylabel("OOS Return (%)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    max_abs = max([abs(x) for x in returns_pct] + [10.0])
    ax1.set_ylim(min(min(returns_pct) - max_abs * 0.25, -18), max(returns_pct) + max_abs * 0.28)
    for bar, ret, t in zip(bars1, returns_pct, tiers):
        tag = "TIER A" if t == "TIER_A_FULL" else ("TIER B 50%" if t == "TIER_B_HALF" else "VETO")
        y_pos = ret + max_abs * 0.04 if ret >= 0 else ret - max_abs * 0.04
        va = "bottom" if ret >= 0 else "top"
        ax1.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{ret:+.1f}%\n[{tag}]", ha="center", va=va, fontsize=8.0, fontweight="bold", color="#111827")

    bars2 = ax2.bar(labels, equities, color=colors, width=0.58, edgecolor="#1F2937", linewidth=0.5, alpha=0.92)
    ax2.axhline(initial_capital, color="#374151", linestyle="--", linewidth=1.2, label=f"Initial ({initial_capital:,.0f})")
    ax2.axhline(kill_line, color="#DC2626", linestyle=":", linewidth=1.4, label=f"20% Hard Stop ({kill_line:,.0f})")
    ax2.set_title("Simulated Final Equity per Asset (Independent 100k Baseline)", fontsize=11.0, fontweight="bold", pad=8)
    ax2.set_ylabel("Final Equity")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5)
    eq_max = max(equities + [initial_capital])
    ax2.set_ylim(0, eq_max * 1.18)

    for bar, eq in zip(bars2, equities):
        ax2.text(bar.get_x() + bar.get_width() / 2, eq + eq_max * 0.02, f"{eq:,.0f}", ha="center", va="bottom", fontsize=8.0, color="#111827")

    plt.tight_layout(h_pad=2.4)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def push_wechat_brief(title: str, markdown_body: str) -> None:
    """支持企业微信群机器人（WECHAT_WEBHOOK_URL）或 PushPlus（PUSHPLUS_TOKEN）直推微信。"""
    webhook = os.getenv("WECHAT_WEBHOOK_URL", "").strip()
    if webhook:
        payload = json.dumps({"msgtype": "markdown", "markdown": {"content": markdown_body[:3800]}}).encode("utf-8")
        req = urllib.request.Request(webhook, data=payload, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                print(f"[微信推送] 企业微信 Webhook 返回状态: {resp.status}")
        except Exception as exc:
            print(f"[微信推送] 企业微信发送失败: {exc}")

    pp_token = os.getenv("PUSHPLUS_TOKEN", "").strip()
    if pp_token:
        payload = json.dumps({
            "token": pp_token,
            "title": title,
            "content": markdown_body,
            "template": "markdown",
        }).encode("utf-8")
        req = urllib.request.Request("https://www.pushplus.plus/send", data=payload, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                print(f"[微信推送] PushPlus 返回状态: {resp.status}")
        except Exception as exc:
            print(f"[微信推送] PushPlus 发送失败: {exc}")


def run_asset_group(
    assets: List[Dict[str, str]],
    cio: CIOAgent,
    deployer: AutoDeploymentAgent,
    data_dir: Path,
    history_dir: Path,
    date_tag: str,
    offline_only: bool = False,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for item in assets:
        sym = item["symbol"]
        safe_sym = sym.replace("=", "_").replace("^", "")
        csv_path = data_dir / f"{safe_sym}.csv"
        audit_path = history_dir / f"{date_tag}_{safe_sym}_audit_v3.json"

        row: Dict[str, object] = {
            "symbol": sym,
            "name": item["name"],
            "en_name": item["en_name"],
            "exchange": item["exchange"],
            "market": item["market"],
            "tier": "ERROR",
            "tier_label": "拉取失败",
            "cleaned_bars": 0,
        }
        try:
            if not offline_only:
                if item["market"] == "CN_FUTURES":
                    fetch_cn_futures(sym, str(csv_path))
                else:
                    fetch_yahoo(sym, period="5y", interval="1d", out_path=str(csv_path))
            elif not csv_path.exists():
                raise FileNotFoundError(f"离线模式下未找到 {csv_path}")

            cleaned = sanitize_bars_csv(csv_path)
            row["cleaned_bars"] = cleaned

            report = cio.run_pipeline(csv_path=str(csv_path), output_json=str(audit_path))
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
        except Exception as exc:
            row["error"] = str(exc)

        rows.append(row)
    return rows


def main() -> None:
    initial_capital = 100000.0
    max_dd = 0.20
    enable_global = os.getenv("ENABLE_GLOBAL_EXPANSION", "1") != "0"
    offline_only = os.getenv("OFFLINE_TEST_MODE", "0") == "1"

    data_dir = Path("data")
    reports_dir = Path("reports")
    history_dir = reports_dir / "history"
    data_dir.mkdir(parents=True, exist_ok=True)
    history_dir.mkdir(parents=True, exist_ok=True)

    bj_now = datetime.now(timezone(timedelta(hours=8)))
    date_tag = bj_now.strftime("%Y-%m-%d")

    cio = CIOAgent(initial_capital=initial_capital, max_drawdown_limit=max_dd)
    deployer = AutoDeploymentAgent(roster_path=reports_dir / "active_roster.json")

    cn_rows = run_asset_group(CN_COMMODITIES, cio, deployer, data_dir, history_dir, date_tag, offline_only=offline_only)
    global_rows = (
        run_asset_group(GLOBAL_ASSETS, cio, deployer, data_dir, history_dir, date_tag, offline_only=offline_only)
        if enable_global
        else []
    )
    deployer.save()

    all_rows = cn_rows + global_rows
    opt_monitor = compute_options_vol_monitor(data_dir / "SPY.csv", data_dir) if (enable_global and not offline_only) else None

    tier_a_cnt = sum(1 for r in all_rows if r.get("tier") == "TIER_A_FULL")
    tier_b_cnt = sum(1 for r in all_rows if r.get("tier") == "TIER_B_HALF")
    tier_c_cnt = sum(1 for r in all_rows if r.get("tier") == "TIER_C_VETO")
    auto_events = [r for r in all_rows if r.get("deploy_action") in ("AUTO_DEPLOYED", "AUTO_REPLACED", "TIER_ADJUSTED", "EVICTED_TO_CASH")]

    summary_json = {
        "engine_version": "v3.0",
        "run_at_beijing": bj_now.strftime("%Y-%m-%d %H:%M:%S"),
        "funnel_counts": {"tier_a": tier_a_cnt, "tier_b": tier_b_cnt, "tier_c": tier_c_cnt},
        "options_vol_monitor": opt_monitor,
        "results": all_rows,
    }
    (history_dir / f"{date_tag}_summary.json").write_text(
        json.dumps(summary_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    chart_ok = generate_daily_chart(all_rows, date_tag, initial_capital, max_dd, reports_dir / "daily_chart.png")

    # 生成人类可读的每日战报 Markdown
    lines = [
        f"# 全球多市场 AI 量化工作组 v3 每日战报（{date_tag}）",
        "",
        f"- **运行时间（北京时间）**：{bj_now.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **三级准入漏斗**：Tier A 正式满仓 **{tier_a_cnt}** | Tier B 半仓观察 **{tier_b_cnt}** | Tier C 淘汰 **{tier_c_cnt}**",
        f"- **风控红线**：单品种独立模拟 {initial_capital:,.0f}，硬回撤熔断锁定 **{max_dd:.0%}**（自动托管替换已开启）",
        "",
        "## 一、国内大宗商品期货（7 品种）",
        "| 品种 | 代码 | 漏斗级别 | 仓位 | 在役/候选策略 | 样本外收益 | 夏普 | 最大回撤 | 期末净值 | 托管动作 |",
        "| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- |",
    ]

    def _append_table(rows: List[Dict[str, object]]) -> None:
        for r in rows:
            if r.get("oos_return") is not None:
                lines.append(
                    f"| {r['name']} | `{r['symbol']}` | {r['tier_label']} | {float(r['allocation_ratio']):.0%} "
                    f"| `{r['selected_strategy']}` | {float(r['oos_return']):+.2%} | {float(r['oos_sharpe']):+.2f} "
                    f"| {float(r['oos_max_dd']):.2%} | {float(r['final_equity']):,.2f} | {r.get('deploy_action', '-')} |"
                )
            else:
                err = str(r.get("error", "未知错误")).replace("|", "/")[:48]
                lines.append(f"| {r['name']} | `{r['symbol']}` | 拉取失败 | 0% | - | - | - | - | - | {err} |")

    _append_table(cn_rows)

    if global_rows:
        lines.extend([
            "",
            "## 二、美股与外盘期货扩展池",
            "| 品种 | 代码 | 漏斗级别 | 仓位 | 在役/候选策略 | 样本外收益 | 夏普 | 最大回撤 | 期末净值 | 托管动作 |",
            "| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- |",
        ])
        _append_table(global_rows)

    if opt_monitor:
        put_ref = opt_monitor["atm_30d_put_ref"]
        lines.extend([
            "",
            "## 三、美股期权与波动率溢价监控（VRP 框架）",
            f"- **SPY 现价**：{opt_monitor['spy_spot']} | **20日已实现波动率 (RV20)**：{opt_monitor['rv20_pct']}% | **VIX**：{opt_monitor['vix_pct']}% | **VRP (VIX-RV20)**：{opt_monitor['vrp_pct']}%",
            f"- **波动率状态判定**：{opt_monitor['regime']}",
            f"- **30天平值 Put 参考 Greeks**：理论价 {put_ref['price']} | Delta {put_ref['delta']} | Vega {put_ref['vega']} | Theta {put_ref['theta']}/天",
        ])

    if auto_events:
        lines.extend(["", "## 四、今日模拟盘自动托管替换记录"])
        for ev in auto_events:
            lines.append(f"- **{ev['symbol']}（{ev['name']}）**：[{ev['deploy_action']}] {ev['deploy_note']}")

    if chart_ok:
        lines.extend(["", "![全球多市场 v3 每日对比图](daily_chart.png)"])

    lines.append("\n> 注：本战报由 AI 量化工作组 v3 自动生成，严格限定于模拟盘研究与风控演进，不构成实盘投资建议。")
    md_text = "\n".join(lines) + "\n"
    (reports_dir / "latest_summary.md").write_text(md_text, encoding="utf-8")

    # 若配置了微信密钥则直推简短战报
    wechat_brief = (
        f"### AI 量化工作组 v3 战报（{date_tag}）\n"
        f"> Tier A 满仓: **{tier_a_cnt}** | Tier B 半仓: **{tier_b_cnt}** | Tier C 淘汰: **{tier_c_cnt}**\n\n"
        + "\n".join(
            f"- **{r['name']}({r['symbol']})**：{r['tier_label']} | 收益 {float(r['oos_return']):+.1%} | 夏普 {float(r['oos_sharpe']):+.2f} | 回撤 {float(r['oos_max_dd']):.1%}"
            for r in all_rows
            if r.get("oos_return") is not None
        )
    )
    push_wechat_brief(f"【AI量化战报】{date_tag} | A:{tier_a_cnt} B:{tier_b_cnt} C:{tier_c_cnt}", wechat_brief)
    print(f"✅ v3 批量跑批完成！Tier A={tier_a_cnt}, Tier B={tier_b_cnt}, Tier C={tier_c_cnt}（绘图: {chart_ok}）")


if __name__ == "__main__":
    main()
