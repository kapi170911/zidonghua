#!/usr/bin/env python3
"""
全自动 AI 量化交易工作组（零依赖模拟盘闭环引擎）
-------------------------------------------------
包含 6 个独立职责的 Agent：
  1. DataAgent       - 行情加载、清洗与防未来函数校验
  2. ResearchAgent   - 低自由度候选策略生成（波动率调整双均线趋势过滤）
  3. ValidationAgent - 样本内/样本外切分回测 + 真实手续费与滑点建模
  4. RiskAgent       - 独立风控官：波动率目标仓位 + 20% 硬回撤熔断（Kill Switch）
  5. ExecutionAgent  - 模拟盘自动执行与逐笔审计账本
  6. CIOAgent        - 汇总裁决与报告导出（paper_trading_audit.json）

仅依赖 Python 标准库，可直接在任意环境运行：
  python3 ai_quant_engine.py
  python3 ai_quant_engine.py --csv your_data.csv --capital 5000 --max-dd 0.20
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Optional, Tuple


@dataclass
class Bar:
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class StrategyConfig:
    name: str
    fast_window: int
    slow_window: int
    vol_window: int
    target_vol_annual: float = 0.22
    commission_rate: float = 0.0004   # 单边 0.04%
    slippage_rate: float = 0.0005     # 单边 0.05%


@dataclass
class Metrics:
    total_return: float
    annualized_return: float
    sharpe: float
    sortino: float
    max_drawdown: float
    num_trades: int
    win_rate: float
    profit_factor: float
    killed_by_risk: bool


# -----------------------------
# 1. DataAgent（数据工程师）
# -----------------------------
class DataAgent:
    def load(self, csv_path: Optional[str], n_bars: int = 500, seed: int = 42) -> List[Bar]:
        if csv_path:
            bars = self._load_csv(csv_path)
            if len(bars) < 120:
                raise ValueError(f"数据量不足（{len(bars)} 根），至少需要 120 根 K 线以支持样本外验证。")
        else:
            bars = self._generate_regime_bars(n_bars=n_bars, seed=seed)
        self._validate(bars)
        return bars

    def _load_csv(self, csv_path: str) -> List[Bar]:
        bars: List[Bar] = []
        with open(csv_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                bars.append(
                    Bar(
                        date=str(row["date"]).strip(),
                        open=float(row["open"]),
                        high=float(row["high"]),
                        low=float(row["low"]),
                        close=float(row["close"]),
                        volume=float(row.get("volume", 1.0)),
                    )
                )
        return bars

    def _generate_regime_bars(self, n_bars: int, seed: int) -> List[Bar]:
        rng = random.Random(seed)
        price = 100.0
        dt = datetime(2025, 1, 1)
        bars: List[Bar] = []
        # 在趋势上涨、震荡、趋势下跌三种市场状态间切换，模拟真实多周期环境
        regimes = [
            (0.0018, 0.012),
            (0.0001, 0.015),
            (-0.0014, 0.017),
            (0.0020, 0.013),
            (-0.0003, 0.014),
        ]
        for i in range(n_bars):
            mu, sigma = regimes[(i // 100) % len(regimes)]
            ret = rng.gauss(mu, sigma)
            open_p = price
            close_p = max(10.0, open_p * math.exp(ret))
            spread = abs(close_p - open_p) * rng.uniform(0.2, 0.8) + open_p * rng.uniform(0.002, 0.006)
            high_p = max(open_p, close_p) + spread * rng.uniform(0.3, 0.9)
            low_p = max(1.0, min(open_p, close_p) - spread * rng.uniform(0.3, 0.9))
            vol = round(rng.uniform(5000, 25000), 2)
            bars.append(
                Bar(
                    date=dt.strftime("%Y-%m-%d"),
                    open=round(open_p, 4),
                    high=round(high_p, 4),
                    low=round(low_p, 4),
                    close=round(close_p, 4),
                    volume=vol,
                )
            )
            price = close_p
            dt += timedelta(days=1)
        return bars

    def _validate(self, bars: List[Bar]) -> None:
        dates = [b.date for b in bars]
        if dates != sorted(dates):
            raise ValueError("时间戳未严格递增，存在数据错序或未来函数风险。")
        for b in bars:
            if b.close <= 0 or b.open <= 0 or b.high < b.low:
                raise ValueError(f"检测到异常行情 K 线：{b}")


# -----------------------------
# 2. ResearchAgent（策略研究员）
# -----------------------------
class ResearchAgent:
    def propose_candidates(self) -> List[StrategyConfig]:
        # 故意控制低参数自由度，避免过度拟合
        return [
            StrategyConfig(name="VolTarget_Trend_10_30", fast_window=10, slow_window=30, vol_window=20),
            StrategyConfig(name="VolTarget_Trend_15_45", fast_window=15, slow_window=45, vol_window=20),
            StrategyConfig(name="VolTarget_Trend_20_60", fast_window=20, slow_window=60, vol_window=20),
        ]

    @staticmethod
    def compute_target_weight(closes: List[float], cfg: StrategyConfig) -> float:
        """严格仅使用当前及历史收盘价 closes[:t+1]，杜绝未来函数。"""
        if len(closes) < max(cfg.slow_window, cfg.vol_window + 1):
            return 0.0
        fast_ma = sum(closes[-cfg.fast_window:]) / cfg.fast_window
        slow_ma = sum(closes[-cfg.slow_window:]) / cfg.slow_window

        # 计算近期日收益波动率并年化
        rets = [
            (closes[i] / closes[i - 1]) - 1.0
            for i in range(len(closes) - cfg.vol_window, len(closes))
        ]
        mean_r = sum(rets) / len(rets)
        var = sum((r - mean_r) ** 2 for r in rets) / max(1, len(rets) - 1)
        vol_annual = math.sqrt(var) * math.sqrt(252)
        if vol_annual <= 1e-8:
            return 0.0

        raw_direction = 1.0 if fast_ma > slow_ma else -1.0
        # 波动率目标仓位缩放，单边最大名义杠杆限制在 1.0（零杠杆保守起步）
        weight = min(1.0, cfg.target_vol_annual / vol_annual)
        return raw_direction * weight


# -----------------------------
# 3. RiskAgent（独立风控官）
# -----------------------------
class RiskAgent:
    def __init__(self, initial_capital: float, max_drawdown_limit: float = 0.20, max_leverage: float = 1.0):
        self.initial_capital = initial_capital
        self.max_drawdown_limit = max_drawdown_limit
        self.max_leverage = max_leverage
        self.peak_equity = initial_capital
        self.kill_switch = False

    def reset(self) -> None:
        self.peak_equity = self.initial_capital
        self.kill_switch = False

    def approve_weight(self, equity: float, proposed_weight: float) -> Tuple[float, str]:
        if equity > self.peak_equity:
            self.peak_equity = equity
        dd = (self.peak_equity - equity) / self.peak_equity if self.peak_equity > 0 else 1.0

        if self.kill_switch or dd >= self.max_drawdown_limit:
            self.kill_switch = True
            return 0.0, f"KILL_SWITCH_TRIGGERED (dd={dd:.2%} >= {self.max_drawdown_limit:.2%})"

        # 当回撤超过上限一半时，自动减半仓位降风险（阶梯式风控）
        scale = 0.5 if dd >= self.max_drawdown_limit * 0.5 else 1.0
        clamped = max(-self.max_leverage, min(self.max_leverage, proposed_weight * scale))
        status = "RISK_REDUCED_50PCT" if scale < 1.0 else "APPROVED"
        return clamped, status


# -----------------------------
# 4. ExecutionAgent（模拟执行官）
# -----------------------------
class ExecutionAgent:
    def __init__(self, initial_capital: float, commission_rate: float, slippage_rate: float):
        self.cash = initial_capital
        self.units = 0.0
        self.commission_rate = commission_rate
        self.slippage_rate = slippage_rate
        self.entry_equity = initial_capital
        self.orders: List[Dict] = []

    def mark_to_market(self, price: float) -> float:
        return self.cash + self.units * price

    def rebalance_to_weight(self, date: str, price: float, target_weight: float, risk_note: str) -> Optional[Dict]:
        equity = self.mark_to_market(price)
        target_notional = equity * target_weight
        current_notional = self.units * price
        delta_notional = target_notional - current_notional

        # 过滤极小调仓，减少无意义换手损耗
        if abs(delta_notional) < equity * 0.05 and target_weight != 0.0:
            return None
        if abs(delta_notional) < 1e-6:
            return None

        delta_units = delta_notional / price
        side = "BUY" if delta_units > 0 else "SELL"
        exec_price = price * (1.0 + self.slippage_rate) if side == "BUY" else price * (1.0 - self.slippage_rate)
        trade_value = abs(delta_units) * exec_price
        fee = trade_value * self.commission_rate

        self.cash -= delta_units * exec_price + fee
        self.units += delta_units

        order = {
            "date": date,
            "side": side,
            "units": round(delta_units, 4),
            "exec_price": round(exec_price, 4),
            "fee": round(fee, 4),
            "target_weight": round(target_weight, 4),
            "equity_after": round(self.mark_to_market(price), 2),
            "risk_note": risk_note,
        }
        self.orders.append(order)
        return order


# -----------------------------
# 5. ValidationAgent（回测验证官）
# -----------------------------
class ValidationAgent:
    def __init__(self, initial_capital: float, max_drawdown_limit: float):
        self.initial_capital = initial_capital
        self.max_drawdown_limit = max_drawdown_limit

    def run_backtest(
        self, bars: List[Bar], cfg: StrategyConfig, start_idx: int, end_idx: int
    ) -> Tuple[Metrics, List[Dict], List[float]]:
        risk = RiskAgent(self.initial_capital, self.max_drawdown_limit)
        exec_agent = ExecutionAgent(self.initial_capital, cfg.commission_rate, cfg.slippage_rate)

        equity_curve: List[float] = []
        daily_returns: List[float] = []
        prev_eq = self.initial_capital

        # 仅在收盘产生信号，下一根 K 线开盘价执行，严格避免同根偷价
        for t in range(start_idx, end_idx):
            closes_so_far = [b.close for b in bars[:t]]
            proposed_w = ResearchAgent.compute_target_weight(closes_so_far, cfg) if len(closes_so_far) > 0 else 0.0
            cur_open = bars[t].open
            cur_eq = exec_agent.mark_to_market(cur_open)
            approved_w, note = risk.approve_weight(cur_eq, proposed_w)
            exec_agent.rebalance_to_weight(bars[t].date, cur_open, approved_w, note)

            end_eq = exec_agent.mark_to_market(bars[t].close)
            equity_curve.append(end_eq)
            daily_returns.append((end_eq / prev_eq) - 1.0 if prev_eq > 0 else 0.0)
            prev_eq = end_eq

        metrics = self._compute_metrics(equity_curve, daily_returns, exec_agent.orders, risk.kill_switch)
        return metrics, exec_agent.orders, equity_curve

    def _compute_metrics(
        self, equity_curve: List[float], rets: List[float], orders: List[Dict], killed: bool
    ) -> Metrics:
        if not equity_curve:
            return Metrics(0, 0, 0, 0, 0, 0, 0, 0, killed)

        total_ret = equity_curve[-1] / self.initial_capital - 1.0
        n_days = max(1, len(equity_curve))
        ann_ret = (1.0 + total_ret) ** (252.0 / n_days) - 1.0 if total_ret > -0.99 else -1.0

        mean_r = sum(rets) / len(rets)
        std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rets) / max(1, len(rets) - 1))
        sharpe = (mean_r / std_r) * math.sqrt(252.0) if std_r > 1e-10 else 0.0

        downside = [r for r in rets if r < 0]
        down_std = math.sqrt(sum(r ** 2 for r in downside) / max(1, len(downside))) if downside else 0.0
        sortino = (mean_r / down_std) * math.sqrt(252.0) if down_std > 1e-10 else 0.0

        peak = self.initial_capital
        max_dd = 0.0
        for eq in equity_curve:
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak if peak > 0 else 0.0
            if dd > max_dd:
                max_dd = dd

        # 统计日收益维度近似胜率与盈亏比（仅计有波动日）
        active = [r for r in rets if abs(r) > 1e-9]
        wins = [r for r in active if r > 0]
        losses = [r for r in active if r < 0]
        win_rate = len(wins) / len(active) if active else 0.0
        pf = sum(wins) / abs(sum(losses)) if losses and abs(sum(losses)) > 1e-12 else 0.0

        return Metrics(
            total_return=round(total_ret, 4),
            annualized_return=round(ann_ret, 4),
            sharpe=round(sharpe, 3),
            sortino=round(sortino, 3),
            max_drawdown=round(max_dd, 4),
            num_trades=len(orders),
            win_rate=round(win_rate, 4),
            profit_factor=round(pf, 3),
            killed_by_risk=killed,
        )


# -----------------------------
# 6. CIOAgent（首席投资官）
# -----------------------------
class CIOAgent:
    def __init__(self, initial_capital: float = 5000.0, max_drawdown_limit: float = 0.20):
        self.initial_capital = initial_capital
        self.max_drawdown_limit = max_drawdown_limit
        self.data_agent = DataAgent()
        self.research_agent = ResearchAgent()
        self.validation_agent = ValidationAgent(initial_capital, max_drawdown_limit)

    def run_pipeline(self, csv_path: Optional[str], output_json: str) -> Dict:
        bars = self.data_agent.load(csv_path)
        split_idx = int(len(bars) * 0.6)
        candidates = self.research_agent.propose_candidates()

        results = []
        best_candidate = None
        best_score = -1e9

        for cfg in candidates:
            is_metrics, _, _ = self.validation_agent.run_backtest(bars, cfg, cfg.slow_window, split_idx)
            oos_metrics, oos_orders, oos_curve = self.validation_agent.run_backtest(bars, cfg, split_idx, len(bars))

            passed_gate = (
                (not oos_metrics.killed_by_risk)
                and oos_metrics.max_drawdown <= self.max_drawdown_limit * 0.9
                and oos_metrics.total_return > 0
                and oos_metrics.sharpe >= 0.5
            )
            verdict = "APPROVED_FOR_PAPER" if passed_gate else "REJECTED"

            record = {
                "strategy": cfg.name,
                "params": asdict(cfg),
                "in_sample": asdict(is_metrics),
                "out_of_sample": asdict(oos_metrics),
                "verdict": verdict,
                "oos_final_equity": round(oos_curve[-1], 2) if oos_curve else self.initial_capital,
                "recent_orders": oos_orders[-5:],
            }
            results.append(record)

            # 按样本外风险调整得分排序（优先夏普并惩罚回撤）
            score = oos_metrics.sharpe - (2.0 * oos_metrics.max_drawdown)
            if passed_gate and score > best_score:
                best_score = score
                best_candidate = record

        report = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "data_source": csv_path if csv_path else "builtin_regime_simulation",
            "total_bars": len(bars),
            "in_sample_period": f"{bars[0].date} -> {bars[split_idx - 1].date}",
            "out_of_sample_period": f"{bars[split_idx].date} -> {bars[-1].date}",
            "initial_capital": self.initial_capital,
            "max_drawdown_limit": self.max_drawdown_limit,
            "kill_switch_loss_amount": round(self.initial_capital * self.max_drawdown_limit, 2),
            "selected_strategy": best_candidate["strategy"] if best_candidate else None,
            "overall_status": "PAPER_LOOP_ACTIVE" if best_candidate else "NO_STRATEGY_PASSED_GATE",
            "candidates": results,
        }

        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        return report


def main() -> None:
    parser = argparse.ArgumentParser(description="全自动 AI 量化交易工作组（零依赖模拟盘引擎）")
    parser.add_argument("--csv", type=str, default=None, help="可选：真实历史行情 CSV 路径（需含 date,open,high,low,close,volume）")
    parser.add_argument("--capital", type=float, default=5000.0, help="初始模拟资金（默认 5000）")
    parser.add_argument("--max-dd", type=float, default=0.20, help="硬性最大回撤熔断比例（默认 0.20）")
    parser.add_argument("--out", type=str, default="paper_trading_audit.json", help="审计报告输出路径")
    args = parser.parse_args()

    cio = CIOAgent(initial_capital=args.capital, max_drawdown_limit=args.max_dd)
    report = cio.run_pipeline(csv_path=args.csv, output_json=args.out)

    print("=== 全自动 AI 量化工作组 · 模拟盘闭环运行报告 ===")
    print(f"数据源      : {report['data_source']} ({report['total_bars']} bars)")
    print(f"样本内区间  : {report['in_sample_period']}")
    print(f"样本外区间  : {report['out_of_sample_period']}")
    print(f"资金 / 熔断 : {report['initial_capital']} / 最大回撤 {report['max_drawdown_limit']:.0%}（止损线 {report['kill_switch_loss_amount']}）")
    print(f"总体状态    : {report['overall_status']} | 入选策略: {report['selected_strategy']}\n")
    for c in report["candidates"]:
        oos = c["out_of_sample"]
        print(
            f"- {c['strategy']:<24} | 裁决: {c['verdict']:<18} "
            f"| 样本外收益: {oos['total_return']:+.2%} "
            f"| 夏普: {oos['sharpe']:+.2f} "
            f"| 最大回撤: {oos['max_drawdown']:.2%} "
            f"| 成交笔数: {oos['num_trades']} "
            f"| 期末净值: {c['oos_final_equity']:.2f}"
        )
    print(f"\n完整审计报告已写入: {args.out}")


if __name__ == "__main__":
    main()
