#!/usr/bin/env python3
"""
全自动 AI 量化交易工作组（v3 零依赖模拟盘闭环引擎）
---------------------------------------------------
v3 核心升级（冲刺全球前列第一阶段）：
  1. 多策略因子库（ResearchAgent v3）：
     - 波动率目标双均线趋势（VolTarget_Trend 10/30, 15/45, 20/60）
     - 经典海龟唐奇安通道突破（Donchian_Breakout 20/10, 40/20）
     - 趋势效率过滤双动量（Efficiency_DualMom 20/60，过滤震荡市假突破）
     严格仅使用 t-1 及以前数据生成信号、t 日开盘执行，杜绝未来函数。
  2. 三级准入漏斗（Tiered Admission Funnel）：
     - TIER_A_FULL（正式满仓，100% 仓位预算）：未熔断、收益 > 0、夏普 >= 0.60、最大回撤 <= 18.0%
     - TIER_B_HALF（半仓观察，50% 仓位预算）：未熔断、收益 > 0、夏普 >= 0.30、最大回撤 <= 19.5%
     - TIER_C_VETO（淘汰空仓，0% 仓位预算）：其余所有情况
     * 账户硬回撤熔断红线（20%）永久锁定，严禁放宽。
  3. 模拟盘完全托管与自动替换（AutoDeploymentAgent）：
     - 维护 `reports/active_roster.json` 在役策略名册；
     - 新策略风险调整得分领先在役策略 >= 0.15（防频繁抖动）或原策略跌入 Tier C 时，
       自动在模拟盘完成上线替换/降级，并记录完整审计日志。

仅依赖 Python 标准库，可直接在任意环境运行：
  python3 ai_quant_engine.py --csv data/AU0.csv --capital 100000 --max-dd 0.20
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


# -----------------------------
# 数据与配置结构
# -----------------------------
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
    family: str                       # "vol_trend" | "donchian" | "efficiency_mom"
    fast_window: int
    slow_window: int
    vol_window: int = 20
    target_vol_annual: float = 0.20
    er_threshold: float = 0.25        # 仅 efficiency_mom 使用：考夫曼效率系数门槛
    commission_rate: float = 0.0004   # 单边 0.04%
    slippage_rate: float = 0.0005     # 单边 0.05%


@dataclass
class Metrics:
    total_return: float
    annualized_return: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown: float
    num_trades: int
    win_rate: float
    profit_factor: float
    killed_by_risk: bool


@dataclass
class TierVerdict:
    tier: str                 # "TIER_A_FULL" | "TIER_B_HALF" | "TIER_C_VETO"
    allocation_ratio: float   # 1.0 | 0.5 | 0.0
    label_cn: str
    reason: str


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
                        volume=float(row.get("volume", 1.0) or 1.0),
                    )
                )
        return bars

    def _generate_regime_bars(self, n_bars: int, seed: int) -> List[Bar]:
        rng = random.Random(seed)
        price = 100.0
        dt = datetime(2025, 1, 1)
        bars: List[Bar] = []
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
# 2. ResearchAgent（v3 多策略研究员）
# -----------------------------
class ResearchAgent:
    def propose_candidates(self) -> List[StrategyConfig]:
        """三大低自由度策略族，避免参数过拟合，兼顾趋势、突破与震荡过滤。"""
        return [
            # 族 1：波动率目标双均线趋势
            StrategyConfig(name="VolTarget_Trend_10_30", family="vol_trend", fast_window=10, slow_window=30, vol_window=20, target_vol_annual=0.20),
            StrategyConfig(name="VolTarget_Trend_15_45", family="vol_trend", fast_window=15, slow_window=45, vol_window=20, target_vol_annual=0.20),
            StrategyConfig(name="VolTarget_Trend_20_60", family="vol_trend", fast_window=20, slow_window=60, vol_window=20, target_vol_annual=0.20),
            # 族 2：海龟唐奇安通道突破（擅长抓住商品与美股主升/主跌波段）
            StrategyConfig(name="Donchian_Breakout_20_10", family="donchian", fast_window=10, slow_window=20, vol_window=20, target_vol_annual=0.18),
            StrategyConfig(name="Donchian_Breakout_40_20", family="donchian", fast_window=20, slow_window=40, vol_window=20, target_vol_annual=0.18),
            # 族 3：考夫曼效率系数过滤双动量（震荡市自动空仓降磨损）
            StrategyConfig(name="Efficiency_DualMom_20_60", family="efficiency_mom", fast_window=20, slow_window=60, vol_window=20, target_vol_annual=0.18, er_threshold=0.25),
        ]

    @staticmethod
    def _calc_annual_vol(closes: List[float], vol_window: int) -> float:
        if len(closes) < vol_window + 1:
            return 0.0
        rets = [
            (closes[i] / closes[i - 1]) - 1.0
            for i in range(len(closes) - vol_window, len(closes))
            if closes[i - 1] > 0
        ]
        if len(rets) < 2:
            return 0.0
        mean_r = sum(rets) / len(rets)
        var = sum((r - mean_r) ** 2 for r in rets) / max(1, len(rets) - 1)
        return math.sqrt(var) * math.sqrt(252.0)

    @staticmethod
    def compute_target_weight(bars_so_far: List[Bar], cfg: StrategyConfig, prev_direction: float = 0.0) -> Tuple[float, float]:
        """严格仅使用历史 K 线 bars_so_far（截至 t-1），返回 (target_weight, new_direction)。"""
        min_len = max(cfg.slow_window, cfg.vol_window) + 2
        if len(bars_so_far) < min_len:
            return 0.0, 0.0

        closes = [b.close for b in bars_so_far]
        vol_annual = ResearchAgent._calc_annual_vol(closes, cfg.vol_window)
        if vol_annual <= 1e-8:
            return 0.0, 0.0

        vol_scale = min(1.0, cfg.target_vol_annual / vol_annual)

        if cfg.family == "vol_trend":
            fast_ma = sum(closes[-cfg.fast_window:]) / cfg.fast_window
            slow_ma = sum(closes[-cfg.slow_window:]) / cfg.slow_window
            direction = 1.0 if fast_ma > slow_ma else -1.0
            return direction * vol_scale, direction

        if cfg.family == "donchian":
            # 使用前 slow_window 根（不含最后一根）的高低点作为突破通道，最后一根收盘突破触发
            entry_bars = bars_so_far[-(cfg.slow_window + 1):-1]
            exit_bars = bars_so_far[-(cfg.fast_window + 1):-1]
            last_close = bars_so_far[-1].close
            upper_entry = max(b.high for b in entry_bars)
            lower_entry = min(b.low for b in entry_bars)
            upper_exit = max(b.high for b in exit_bars)
            lower_exit = min(b.low for b in exit_bars)

            direction = prev_direction
            if last_close > upper_entry:
                direction = 1.0
            elif last_close < lower_entry:
                direction = -1.0
            elif prev_direction > 0 and last_close < lower_exit:
                direction = 0.0
            elif prev_direction < 0 and last_close > upper_exit:
                direction = 0.0
            return direction * vol_scale, direction

        if cfg.family == "efficiency_mom":
            # Kaufman Efficiency Ratio (ER) = |net_change| / sum(|daily_changes|)
            window_closes = closes[-(cfg.fast_window + 1):]
            net_change = abs(window_closes[-1] - window_closes[0])
            path_len = sum(abs(window_closes[i] - window_closes[i - 1]) for i in range(1, len(window_closes)))
            er = (net_change / path_len) if path_len > 1e-8 else 0.0

            if er < cfg.er_threshold:
                return 0.0, 0.0

            fast_ma = sum(closes[-cfg.fast_window:]) / cfg.fast_window
            slow_ma = sum(closes[-cfg.slow_window:]) / cfg.slow_window
            mom_ret = (closes[-1] / closes[-cfg.slow_window]) - 1.0
            if fast_ma > slow_ma and mom_ret > 0:
                direction = 1.0
            elif fast_ma < slow_ma and mom_ret < 0:
                direction = -1.0
            else:
                direction = 0.0
            return direction * vol_scale, direction

        return 0.0, 0.0


# -----------------------------
# 3. RiskAgent（独立风控官 + 三级准入漏斗）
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

        # 三段式渐进减仓防触碰 20% 硬熔断线
        if dd >= self.max_drawdown_limit * 0.70:     # 回撤 >= 14%：仓位降至 25%
            scale = 0.25
            status = "RISK_REDUCED_75PCT"
        elif dd >= self.max_drawdown_limit * 0.50:   # 回撤 >= 10%：仓位降至 50%
            scale = 0.50
            status = "RISK_REDUCED_50PCT"
        else:
            scale = 1.0
            status = "APPROVED"

        clamped = max(-self.max_leverage, min(self.max_leverage, proposed_weight * scale))
        return clamped, status

    @staticmethod
    def evaluate_tier(oos: Metrics, max_dd_limit: float = 0.20) -> TierVerdict:
        """三级准入漏斗：正式满仓（Tier A）/ 半仓观察（Tier B）/ 淘汰（Tier C）。"""
        if oos.killed_by_risk:
            return TierVerdict("TIER_C_VETO", 0.0, "淘汰(熔断)", "触发 20% 硬回撤熔断")

        if oos.total_return <= 0:
            return TierVerdict("TIER_C_VETO", 0.0, "淘汰(负收益)", f"样本外收益 {oos.total_return:+.2%} <= 0")

        # Tier A：正式满仓
        if oos.sharpe >= 0.60 and oos.max_drawdown <= max_dd_limit * 0.90:
            return TierVerdict(
                "TIER_A_FULL",
                1.0,
                "Tier A 正式满仓",
                f"夏普 {oos.sharpe:.2f}>=0.60 且回撤 {oos.max_drawdown:.2%}<=18%",
            )

        # Tier B：半仓观察（解救高收益/正夏普但回撤略超 18% 或夏普在 0.30~0.60 的策略）
        if oos.sharpe >= 0.30 and oos.max_drawdown <= max_dd_limit * 0.975:
            return TierVerdict(
                "TIER_B_HALF",
                0.5,
                "Tier B 半仓观察",
                f"夏普 {oos.sharpe:.2f}>=0.30 且回撤 {oos.max_drawdown:.2%}<=19.5%，半仓运行观察",
            )

        return TierVerdict(
            "TIER_C_VETO",
            0.0,
            "Tier C 淘汰",
            f"未达观察门槛(夏普 {oos.sharpe:.2f}, 回撤 {oos.max_drawdown:.2%})",
        )


# -----------------------------
# 4. ExecutionAgent（模拟执行官）
# -----------------------------
class ExecutionAgent:
    def __init__(self, initial_capital: float, commission_rate: float, slippage_rate: float):
        self.cash = initial_capital
        self.units = 0.0
        self.commission_rate = commission_rate
        self.slippage_rate = slippage_rate
        self.orders: List[Dict] = []

    def mark_to_market(self, price: float) -> float:
        return self.cash + self.units * price

    def rebalance_to_weight(self, date: str, price: float, target_weight: float, risk_note: str) -> Optional[Dict]:
        equity = self.mark_to_market(price)
        target_notional = equity * target_weight
        current_notional = self.units * price
        delta_notional = target_notional - current_notional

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
        prev_dir = 0.0

        for t in range(start_idx, end_idx):
            bars_so_far = bars[:t]
            if bars_so_far:
                proposed_w, prev_dir = ResearchAgent.compute_target_weight(bars_so_far, cfg, prev_direction=prev_dir)
            else:
                proposed_w = 0.0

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
            return Metrics(0, 0, 0, 0, 0, 0, 0, 0, 0, killed)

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

        calmar = (ann_ret / max_dd) if max_dd > 1e-6 else 0.0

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
            calmar=round(calmar, 3),
            max_drawdown=round(max_dd, 4),
            num_trades=len(orders),
            win_rate=round(win_rate, 4),
            profit_factor=round(pf, 3),
            killed_by_risk=killed,
        )


# -----------------------------
# 6. AutoDeploymentAgent（完全托管自动替换引擎）
# -----------------------------
class AutoDeploymentAgent:
    """管理模拟盘在役策略名册，按规则自动上线/升级/替换/下线策略。"""

    TIER_RANK = {"TIER_C_VETO": 0, "TIER_B_HALF": 1, "TIER_A_FULL": 2}

    def __init__(self, roster_path: Path, switch_score_buffer: float = 0.15):
        self.roster_path = roster_path
        self.switch_score_buffer = switch_score_buffer
        self.roster = self._load_roster()

    def _load_roster(self) -> Dict:
        if self.roster_path.exists():
            try:
                return json.loads(self.roster_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"updated_at": "", "active": {}, "changelog": []}

    def reconcile(self, symbol: str, report: Dict, run_date: str) -> Dict:
        """对比当前在役策略与本轮最优候选，决定保持/上线/替换/降级/清退。"""
        active_map = self.roster.setdefault("active", {})
        changelog = self.roster.setdefault("changelog", [])

        prev = active_map.get(symbol)
        best_strat = report.get("selected_strategy")
        best_tier = report.get("selected_tier", "TIER_C_VETO")
        best_score = float(report.get("selected_score", -999.0))
        alloc = float(report.get("allocation_ratio", 0.0))

        action = "HOLD"
        note = "维持现状"

        if not best_strat or best_tier == "TIER_C_VETO":
            if prev:
                action = "EVICTED_TO_CASH"
                note = f"原在役策略 {prev['strategy']} 跌破门槛，已自动清仓下线"
                active_map.pop(symbol, None)
            else:
                action = "STAY_CASH"
                note = "暂无达标策略，保持空仓"
        else:
            if not prev:
                action = "AUTO_DEPLOYED"
                note = f"首次达标，自动上线 {best_strat}（{best_tier}，仓位系数 {alloc:.0%}）"
                active_map[symbol] = {
                    "strategy": best_strat,
                    "tier": best_tier,
                    "allocation_ratio": alloc,
                    "score": round(best_score, 4),
                    "deployed_at": run_date,
                }
            else:
                prev_strat = prev["strategy"]
                prev_tier = prev.get("tier", "TIER_C_VETO")
                prev_cand = next((c for c in report.get("candidates", []) if c["strategy"] == prev_strat), None)
                prev_live_tier = prev_cand["tier"] if prev_cand else "TIER_C_VETO"
                prev_live_score = float(prev_cand["score"]) if prev_cand else -999.0

                tier_upgraded = self.TIER_RANK[best_tier] > self.TIER_RANK[prev_live_tier]
                score_beats = (best_score - prev_live_score) >= self.switch_score_buffer

                if prev_strat == best_strat:
                    if prev_tier != best_tier:
                        action = "TIER_ADJUSTED"
                        note = f"在役策略 {best_strat} 级别调整：{prev_tier} -> {best_tier}（仓位 {alloc:.0%}）"
                    else:
                        action = "HOLD"
                        note = f"继续持有在役策略 {best_strat}（{best_tier}）"
                    active_map[symbol].update({
                        "tier": best_tier,
                        "allocation_ratio": alloc,
                        "score": round(best_score, 4),
                        "last_checked": run_date,
                    })
                elif prev_live_tier == "TIER_C_VETO" or tier_upgraded or score_beats:
                    action = "AUTO_REPLACED"
                    note = (
                        f"自动替换：{prev_strat}({prev_live_tier}, score={prev_live_score:.2f}) -> "
                        f"{best_strat}({best_tier}, score={best_score:.2f})"
                    )
                    active_map[symbol] = {
                        "strategy": best_strat,
                        "tier": best_tier,
                        "allocation_ratio": alloc,
                        "score": round(best_score, 4),
                        "deployed_at": run_date,
                    }
                else:
                    action = "HOLD_INCUMBENT"
                    note = (
                        f"保留在役 {prev_strat}({prev_live_tier})，候选 {best_strat} 优势未超缓冲阈值({self.switch_score_buffer})"
                    )
                    active_map[symbol].update({
                        "tier": prev_live_tier,
                        "allocation_ratio": float(prev_cand["allocation_ratio"]),
                        "score": round(prev_live_score, 4),
                        "last_checked": run_date,
                    })

        event = {"date": run_date, "symbol": symbol, "action": action, "note": note}
        if action not in ("HOLD", "STAY_CASH", "HOLD_INCUMBENT"):
            changelog.append(event)
            self.roster["changelog"] = changelog[-100:]  # 保留最近 100 条变动记录

        self.roster["updated_at"] = run_date
        return event

    def save(self) -> None:
        self.roster_path.parent.mkdir(parents=True, exist_ok=True)
        self.roster_path.write_text(json.dumps(self.roster, ensure_ascii=False, indent=2), encoding="utf-8")


# -----------------------------
# 7. CIOAgent（v3 首席投资官）
# -----------------------------
class CIOAgent:
    def __init__(self, initial_capital: float = 100000.0, max_drawdown_limit: float = 0.20):
        self.initial_capital = initial_capital
        self.max_drawdown_limit = max_drawdown_limit
        self.data_agent = DataAgent()
        self.research_agent = ResearchAgent()
        self.validation_agent = ValidationAgent(initial_capital, max_drawdown_limit)

    @staticmethod
    def _score_candidate(oos: Metrics) -> float:
        # 综合夏普、卡玛比率并惩罚最大回撤
        return round(oos.sharpe + 0.25 * min(oos.calmar, 5.0) - 2.0 * oos.max_drawdown, 4)

    def run_pipeline(self, csv_path: Optional[str], output_json: str) -> Dict:
        bars = self.data_agent.load(csv_path)
        split_idx = int(len(bars) * 0.6)
        candidates = self.research_agent.propose_candidates()

        results = []
        best_tier_a = None
        best_tier_b = None

        for cfg in candidates:
            is_metrics, _, _ = self.validation_agent.run_backtest(bars, cfg, cfg.slow_window + 2, split_idx)
            oos_metrics, oos_orders, oos_curve = self.validation_agent.run_backtest(bars, cfg, split_idx, len(bars))
            verdict = RiskAgent.evaluate_tier(oos_metrics, self.max_drawdown_limit)
            score = self._score_candidate(oos_metrics)

            record = {
                "strategy": cfg.name,
                "family": cfg.family,
                "params": asdict(cfg),
                "in_sample": asdict(is_metrics),
                "out_of_sample": asdict(oos_metrics),
                "tier": verdict.tier,
                "tier_label": verdict.label_cn,
                "allocation_ratio": verdict.allocation_ratio,
                "tier_reason": verdict.reason,
                "score": score,
                "oos_final_equity": round(oos_curve[-1], 2) if oos_curve else self.initial_capital,
                "recent_orders": oos_orders[-5:],
            }
            results.append(record)

            if verdict.tier == "TIER_A_FULL":
                if best_tier_a is None or score > best_tier_a["score"]:
                    best_tier_a = record
            elif verdict.tier == "TIER_B_HALF":
                if best_tier_b is None or score > best_tier_b["score"]:
                    best_tier_b = record

        selected = best_tier_a if best_tier_a is not None else best_tier_b

        report = {
            "engine_version": "v3.0_tiered_funnel",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "data_source": csv_path if csv_path else "builtin_regime_simulation",
            "total_bars": len(bars),
            "in_sample_period": f"{bars[0].date} -> {bars[split_idx - 1].date}",
            "out_of_sample_period": f"{bars[split_idx].date} -> {bars[-1].date}",
            "initial_capital": self.initial_capital,
            "max_drawdown_limit": self.max_drawdown_limit,
            "kill_switch_loss_amount": round(self.initial_capital * self.max_drawdown_limit, 2),
            "selected_strategy": selected["strategy"] if selected else None,
            "selected_tier": selected["tier"] if selected else "TIER_C_VETO",
            "selected_tier_label": selected["tier_label"] if selected else "Tier C 淘汰",
            "allocation_ratio": selected["allocation_ratio"] if selected else 0.0,
            "selected_score": selected["score"] if selected else -999.0,
            "overall_status": selected["tier"] if selected else "TIER_C_VETO",
            "candidates": results,
        }

        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        return report


def main() -> None:
    parser = argparse.ArgumentParser(description="全自动 AI 量化交易工作组 v3（多策略 + 三级准入漏斗）")
    parser.add_argument("--csv", type=str, default=None, help="真实历史行情 CSV 路径（需含 date,open,high,low,close,volume）")
    parser.add_argument("--capital", type=float, default=100000.0, help="初始模拟资金（默认 100000）")
    parser.add_argument("--max-dd", type=float, default=0.20, help="硬性最大回撤熔断比例（默认 0.20）")
    parser.add_argument("--out", type=str, default="paper_trading_audit_v3.json", help="审计报告输出路径")
    args = parser.parse_args()

    cio = CIOAgent(initial_capital=args.capital, max_drawdown_limit=args.max_dd)
    report = cio.run_pipeline(csv_path=args.csv, output_json=args.out)

    print("=== 全自动 AI 量化工作组 v3 · 三级准入漏斗运行报告 ===")
    print(f"数据源      : {report['data_source']} ({report['total_bars']} bars)")
    print(f"样本外区间  : {report['out_of_sample_period']}")
    print(f"最终裁决    : {report['selected_tier_label']} | 入选策略: {report['selected_strategy']} | 仓位系数: {report['allocation_ratio']:.0%}\n")
    for c in report["candidates"]:
        oos = c["out_of_sample"]
        print(
            f"- {c['strategy']:<26} | {c['tier']:<11} | 得分: {c['score']:+.2f} "
            f"| 样本外收益: {oos['total_return']:+.2%} | 夏普: {oos['sharpe']:+.2f} "
            f"| 最大回撤: {oos['max_drawdown']:.2%} | 期末净值: {c['oos_final_equity']:,.2f}"
        )


if __name__ == "__main__":
    main()

