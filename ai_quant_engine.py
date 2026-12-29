#!/usr/bin/env python3
"""
全自动 AI 量化交易工作组（v4 零依赖组合级模拟盘引擎）
---------------------------------------------------
v4 核心升级（冲刺全球前列第二阶段 — 组合夏普跃升）：
  1. 4 大低自由度策略族（8 个候选策略，趋势 + 突破 + 震荡过滤 + 均值回归）：
     - VolTarget_Trend (10/30, 15/45, 20/60)
     - Donchian_Breakout (20/10, 40/20)
     - Efficiency_DualMom (20/60)
     - MeanRev_ZScore (15, 20)：布林带/Z-Score 低频均值回归（带极端行情止损护栏），
       专攻豆粕等震荡品种，与趋势策略形成天然负相关对冲。
  2. 三级准入漏斗（Tier A 正式满仓 / Tier B 半仓观察 / Tier C 淘汰）+ 20% 硬回撤熔断永久锁定。
  3. 完全托管自动替换引擎（AutoDeploymentAgent）。
  4. 新增组合级风控与配仓官（PortfolioOptimizerAgent）：
     - 按真实日期对齐全部达标资产的样本外日收益序列；
     - 自动计算资产间皮尔逊相关性矩阵，对相关性 > 0.55 的同源资产（如沪金 vs COMEX 黄金、
       沪油 vs WTI 原油、SPY vs QQQ）实施聚类降权，消除双倍敞口风险；
     - 采用波动率倒数风险平价（Inverse-Volatility Risk Parity）+ 单品种 20% 上限配仓；
     - 支持期权 VRP（VIX - RV20）信号自动联动美股仓位保护（倒挂避险区自动降权至 75%）；
     - 输出统一组合净值曲线与组合级夏普/索提诺/卡玛/最大回撤指标。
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
    family: str                       # "vol_trend" | "donchian" | "efficiency_mom" | "mean_reversion"
    fast_window: int
    slow_window: int
    vol_window: int = 20
    target_vol_annual: float = 0.20
    er_threshold: float = 0.25
    z_entry: float = 1.6              # 均值回归开仓 Z-Score 门槛
    z_exit: float = 0.25              # 均值回归平仓 Z-Score 门槛
    z_stop: float = 3.2               # 极端单边防接飞刀止损线
    commission_rate: float = 0.0004
    slippage_rate: float = 0.0005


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
        regimes = [(0.0018, 0.012), (0.0001, 0.015), (-0.0014, 0.017), (0.0020, 0.013), (-0.0003, 0.014)]
        for i in range(n_bars):
            mu, sigma = regimes[(i // 100) % len(regimes)]
            ret = rng.gauss(mu, sigma)
            open_p = price
            close_p = max(10.0, open_p * math.exp(ret))
            spread = abs(close_p - open_p) * rng.uniform(0.2, 0.8) + open_p * rng.uniform(0.002, 0.006)
            high_p = max(open_p, close_p) + spread * rng.uniform(0.3, 0.9)
            low_p = max(1.0, min(open_p, close_p) - spread * rng.uniform(0.3, 0.9))
            bars.append(Bar(dt.strftime("%Y-%m-%d"), round(open_p, 4), round(high_p, 4), round(low_p, 4), round(close_p, 4), round(rng.uniform(5000, 25000), 2)))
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
# 2. ResearchAgent（v4 四大策略族研究员）
# -----------------------------
class ResearchAgent:
    def propose_candidates(self) -> List[StrategyConfig]:
        return [
            # 族 1：波动率目标双均线趋势
            StrategyConfig(name="VolTarget_Trend_10_30", family="vol_trend", fast_window=10, slow_window=30, vol_window=20, target_vol_annual=0.20),
            StrategyConfig(name="VolTarget_Trend_15_45", family="vol_trend", fast_window=15, slow_window=45, vol_window=20, target_vol_annual=0.20),
            StrategyConfig(name="VolTarget_Trend_20_60", family="vol_trend", fast_window=20, slow_window=60, vol_window=20, target_vol_annual=0.20),
            # 族 2：海龟唐奇安通道突破
            StrategyConfig(name="Donchian_Breakout_20_10", family="donchian", fast_window=10, slow_window=20, vol_window=20, target_vol_annual=0.18),
            StrategyConfig(name="Donchian_Breakout_40_20", family="donchian", fast_window=20, slow_window=40, vol_window=20, target_vol_annual=0.18),
            # 族 3：考夫曼效率系数过滤双动量
            StrategyConfig(name="Efficiency_DualMom_20_60", family="efficiency_mom", fast_window=20, slow_window=60, vol_window=20, target_vol_annual=0.18, er_threshold=0.25),
            # 族 4（v4 新增）：布林带 Z-Score 均值回归（带极端行情止损护栏，专攻震荡品种并与趋势策略负相关对冲）
            StrategyConfig(name="MeanRev_ZScore_15", family="mean_reversion", fast_window=15, slow_window=40, vol_window=20, target_vol_annual=0.16, z_entry=1.6, z_exit=0.25, z_stop=3.2),
            StrategyConfig(name="MeanRev_ZScore_20", family="mean_reversion", fast_window=20, slow_window=60, vol_window=20, target_vol_annual=0.16, z_entry=1.5, z_exit=0.25, z_stop=3.2),
        ]

    @staticmethod
    def _calc_annual_vol(closes: List[float], vol_window: int) -> float:
        if len(closes) < vol_window + 1:
            return 0.0
        rets = [(closes[i] / closes[i - 1]) - 1.0 for i in range(len(closes) - vol_window, len(closes)) if closes[i - 1] > 0]
        if len(rets) < 2:
            return 0.0
        mean_r = sum(rets) / len(rets)
        var = sum((r - mean_r) ** 2 for r in rets) / max(1, len(rets) - 1)
        return math.sqrt(var) * math.sqrt(252.0)

    @staticmethod
    def compute_target_weight(bars_so_far: List[Bar], cfg: StrategyConfig, prev_direction: float = 0.0) -> Tuple[float, float]:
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
            entry_bars = bars_so_far[-(cfg.slow_window + 1):-1]
            exit_bars = bars_so_far[-(cfg.fast_window + 1):-1]
            last_close = bars_so_far[-1].close
            direction = prev_direction
            if last_close > max(b.high for b in entry_bars):
                direction = 1.0
            elif last_close < min(b.low for b in entry_bars):
                direction = -1.0
            elif prev_direction > 0 and last_close < min(b.low for b in exit_bars):
                direction = 0.0
            elif prev_direction < 0 and last_close > max(b.high for b in exit_bars):
                direction = 0.0
            return direction * vol_scale, direction

        if cfg.family == "efficiency_mom":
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

        if cfg.family == "mean_reversion":
            # 仅在非强单边趋势（效率系数 ER < 0.45）时启用均值回归，防止强趋势接飞刀
            er_win = closes[-(cfg.fast_window + 1):]
            net_c = abs(er_win[-1] - er_win[0])
            path_l = sum(abs(er_win[i] - er_win[i - 1]) for i in range(1, len(er_win)))
            er = (net_c / path_l) if path_l > 1e-8 else 0.0

            win = closes[-cfg.fast_window:]
            mean_p = sum(win) / len(win)
            std_p = math.sqrt(sum((x - mean_p) ** 2 for x in win) / max(1, len(win) - 1))
            if std_p <= 1e-8:
                return 0.0, 0.0
            z = (closes[-1] - mean_p) / std_p

            direction = prev_direction
            # 极端偏离止损或强趋势离场
            if abs(z) >= cfg.z_stop or er >= 0.48:
                direction = 0.0
            elif prev_direction == 0.0:
                if z <= -cfg.z_entry:
                    direction = 1.0
                elif z >= cfg.z_entry:
                    direction = -1.0
            elif prev_direction > 0 and z >= -cfg.z_exit:
                direction = 0.0
            elif prev_direction < 0 and z <= cfg.z_exit:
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

    def approve_weight(self, equity: float, proposed_weight: float) -> Tuple[float, str]:
        if equity > self.peak_equity:
            self.peak_equity = equity
        dd = (self.peak_equity - equity) / self.peak_equity if self.peak_equity > 0 else 1.0

        if self.kill_switch or dd >= self.max_drawdown_limit:
            self.kill_switch = True
            return 0.0, f"KILL_SWITCH_TRIGGERED (dd={dd:.2%} >= {self.max_drawdown_limit:.2%})"

        if dd >= self.max_drawdown_limit * 0.70:
            scale, status = 0.25, "RISK_REDUCED_75PCT"
        elif dd >= self.max_drawdown_limit * 0.50:
            scale, status = 0.50, "RISK_REDUCED_50PCT"
        else:
            scale, status = 1.0, "APPROVED"

        return max(-self.max_leverage, min(self.max_leverage, proposed_weight * scale)), status

    @staticmethod
    def evaluate_tier(oos: Metrics, max_dd_limit: float = 0.20) -> TierVerdict:
        if oos.killed_by_risk:
            return TierVerdict("TIER_C_VETO", 0.0, "淘汰(熔断)", "触发 20% 硬回撤熔断")
        if oos.total_return <= 0:
            return TierVerdict("TIER_C_VETO", 0.0, "淘汰(负收益)", f"样本外收益 {oos.total_return:+.2%} <= 0")
        if oos.sharpe >= 0.60 and oos.max_drawdown <= max_dd_limit * 0.90:
            return TierVerdict("TIER_A_FULL", 1.0, "Tier A 正式满仓", f"夏普 {oos.sharpe:.2f}>=0.60 且回撤 {oos.max_drawdown:.2%}<=18%")
        if oos.sharpe >= 0.30 and oos.max_drawdown <= max_dd_limit * 0.975:
            return TierVerdict("TIER_B_HALF", 0.5, "Tier B 半仓观察", f"夏普 {oos.sharpe:.2f}>=0.30 且回撤 {oos.max_drawdown:.2%}<=19.5%")
        return TierVerdict("TIER_C_VETO", 0.0, "Tier C 淘汰", f"未达观察门槛(夏普 {oos.sharpe:.2f}, 回撤 {oos.max_drawdown:.2%})")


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
        delta_notional = equity * target_weight - self.units * price
        if abs(delta_notional) < equity * 0.05 and target_weight != 0.0:
            return None
        if abs(delta_notional) < 1e-6:
            return None

        delta_units = delta_notional / price
        side = "BUY" if delta_units > 0 else "SELL"
        exec_price = price * (1.0 + self.slippage_rate) if side == "BUY" else price * (1.0 - self.slippage_rate)
        fee = abs(delta_units) * exec_price * self.commission_rate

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
    ) -> Tuple[Metrics, List[Dict], List[float], Dict[str, float]]:
        risk = RiskAgent(self.initial_capital, self.max_drawdown_limit)
        exec_agent = ExecutionAgent(self.initial_capital, cfg.commission_rate, cfg.slippage_rate)

        equity_curve: List[float] = []
        daily_returns: List[float] = []
        returns_by_date: Dict[str, float] = {}
        prev_eq = self.initial_capital
        prev_dir = 0.0

        for t in range(start_idx, end_idx):
            bars_so_far = bars[:t]
            proposed_w, prev_dir = ResearchAgent.compute_target_weight(bars_so_far, cfg, prev_direction=prev_dir) if bars_so_far else (0.0, 0.0)
            cur_open = bars[t].open
            cur_eq = exec_agent.mark_to_market(cur_open)
            approved_w, note = risk.approve_weight(cur_eq, proposed_w)
            exec_agent.rebalance_to_weight(bars[t].date, cur_open, approved_w, note)

            end_eq = exec_agent.mark_to_market(bars[t].close)
            day_ret = (end_eq / prev_eq) - 1.0 if prev_eq > 0 else 0.0
            equity_curve.append(end_eq)
            daily_returns.append(day_ret)
            returns_by_date[bars[t].date] = day_ret
            prev_eq = end_eq

        metrics = self._compute_metrics(equity_curve, daily_returns, exec_agent.orders, risk.kill_switch)
        return metrics, exec_agent.orders, equity_curve, returns_by_date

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

        peak, max_dd = self.initial_capital, 0.0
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
            round(total_ret, 4), round(ann_ret, 4), round(sharpe, 3), round(sortino, 3),
            round(calmar, 3), round(max_dd, 4), len(orders), round(win_rate, 4), round(pf, 3), killed,
        )


# -----------------------------
# 6. AutoDeploymentAgent（完全托管自动替换引擎）
# -----------------------------
class AutoDeploymentAgent:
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
        active_map = self.roster.setdefault("active", {})
        changelog = self.roster.setdefault("changelog", [])
        prev = active_map.get(symbol)
        best_strat = report.get("selected_strategy")
        best_tier = report.get("selected_tier", "TIER_C_VETO")
        best_score = float(report.get("selected_score", -999.0))
        alloc = float(report.get("allocation_ratio", 0.0))

        action, note = "HOLD", "维持现状"
        if not best_strat or best_tier == "TIER_C_VETO":
            if prev:
                action, note = "EVICTED_TO_CASH", f"原在役策略 {prev['strategy']} 跌破门槛，已自动清仓下线"
                active_map.pop(symbol, None)
            else:
                action, note = "STAY_CASH", "暂无达标策略，保持空仓"
        elif not prev:
            action, note = "AUTO_DEPLOYED", f"首次达标，自动上线 {best_strat}（{best_tier}，仓位系数 {alloc:.0%}）"
            active_map[symbol] = {"strategy": best_strat, "tier": best_tier, "allocation_ratio": alloc, "score": round(best_score, 4), "deployed_at": run_date}
        else:
            prev_strat = prev["strategy"]
            prev_tier = prev.get("tier", "TIER_C_VETO")
            prev_cand = next((c for c in report.get("candidates", []) if c["strategy"] == prev_strat), None)
            prev_live_tier = prev_cand["tier"] if prev_cand else "TIER_C_VETO"
            prev_live_score = float(prev_cand["score"]) if prev_cand else -999.0

            if prev_strat == best_strat:
                action = "TIER_ADJUSTED" if prev_tier != best_tier else "HOLD"
                note = f"级别调整 {prev_tier}->{best_tier}" if prev_tier != best_tier else f"继续持有 {best_strat}({best_tier})"
                active_map[symbol].update({"tier": best_tier, "allocation_ratio": alloc, "score": round(best_score, 4), "last_checked": run_date})
            elif prev_live_tier == "TIER_C_VETO" or self.TIER_RANK[best_tier] > self.TIER_RANK[prev_live_tier] or (best_score - prev_live_score) >= self.switch_score_buffer:
                action = "AUTO_REPLACED"
                note = f"自动替换：{prev_strat}({prev_live_tier}, {prev_live_score:.2f}) -> {best_strat}({best_tier}, {best_score:.2f})"
                active_map[symbol] = {"strategy": best_strat, "tier": best_tier, "allocation_ratio": alloc, "score": round(best_score, 4), "deployed_at": run_date}
            else:
                action = "HOLD_INCUMBENT"
                note = f"保留在役 {prev_strat}({prev_live_tier})，候选 {best_strat} 优势未超缓冲阈值"
                active_map[symbol].update({"tier": prev_live_tier, "allocation_ratio": float(prev_cand["allocation_ratio"]), "score": round(prev_live_score, 4), "last_checked": run_date})

        event = {"date": run_date, "symbol": symbol, "action": action, "note": note}
        if action not in ("HOLD", "STAY_CASH", "HOLD_INCUMBENT"):
            changelog.append(event)
            self.roster["changelog"] = changelog[-100:]
        self.roster["updated_at"] = run_date
        return event

    def save(self) -> None:
        self.roster_path.parent.mkdir(parents=True, exist_ok=True)
        self.roster_path.write_text(json.dumps(self.roster, ensure_ascii=False, indent=2), encoding="utf-8")


# -----------------------------
# 7. PortfolioOptimizerAgent（v4 组合级相关性降权 + 风险平价 + VRP 联动）
# -----------------------------
class PortfolioOptimizerAgent:
    """将单品种独立策略升级为机构级低相关性风险平价组合，核算组合统一净值与夏普。"""

    def __init__(
        self,
        portfolio_capital: float = 1000000.0,
        corr_threshold: float = 0.55,
        max_single_weight: float = 0.20,
        vrp_equity_scale_inverted: float = 0.75,
    ):
        self.portfolio_capital = portfolio_capital
        self.corr_threshold = corr_threshold
        self.max_single_weight = max_single_weight
        self.vrp_equity_scale_inverted = vrp_equity_scale_inverted

    @staticmethod
    def _pearson(xs: List[float], ys: List[float]) -> float:
        n = len(xs)
        if n < 20:
            return 0.0
        mx = sum(xs) / n
        my = sum(ys) / n
        cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        vx = sum((x - mx) ** 2 for x in xs)
        vy = sum((y - my) ** 2 for y in ys)
        denom = math.sqrt(vx * vy)
        return (cov / denom) if denom > 1e-12 else 0.0

    def optimize_and_simulate(
        self,
        active_assets: List[Dict[str, object]],
        vrp_pct: Optional[float] = None,
    ) -> Dict[str, object]:
        """
        active_assets 每项需包含：
          symbol, name, market, tier, allocation_ratio, returns_by_date (Dict[str, float])
        """
        valid = [a for a in active_assets if float(a.get("allocation_ratio", 0.0)) > 0 and a.get("returns_by_date")]
        if not valid:
            return {"status": "NO_ACTIVE_ASSETS", "weights": {}, "high_corr_pairs": [], "portfolio_metrics": None}

        # 1. 计算两两皮尔逊相关性（在重叠交易日上计算）
        syms = [str(a["symbol"]) for a in valid]
        ret_maps = {str(a["symbol"]): a["returns_by_date"] for a in valid}
        corr_matrix: Dict[str, Dict[str, float]] = {s: {} for s in syms}
        high_corr_pairs: List[Dict[str, object]] = []

        for i, s1 in enumerate(syms):
            corr_matrix[s1][s1] = 1.0
            for j in range(i + 1, len(syms)):
                s2 = syms[j]
                common_dates = sorted(set(ret_maps[s1].keys()) & set(ret_maps[s2].keys()))
                xs = [ret_maps[s1][d] for d in common_dates]
                ys = [ret_maps[s2][d] for d in common_dates]
                rho = round(self._pearson(xs, ys), 3)
                corr_matrix[s1][s2] = rho
                corr_matrix[s2][s1] = rho
                if abs(rho) >= self.corr_threshold:
                    high_corr_pairs.append({"pair": f"{s1} <-> {s2}", "corr": rho, "overlap_days": len(common_dates)})

        # 2. 风险平价（波动率倒数）+ 相关性聚类降权 + VRP 避险联动
        vrp_inverted = (vrp_pct is not None) and (vrp_pct <= -2.0)
        raw_weights: Dict[str, float] = {}
        vol_map: Dict[str, float] = {}
        corr_penalty_map: Dict[str, float] = {}

        for a in valid:
            s = str(a["symbol"])
            rets = list(ret_maps[s].values())
            mean_r = sum(rets) / len(rets)
            ann_vol = math.sqrt(sum((r - mean_r) ** 2 for r in rets) / max(1, len(rets) - 1)) * math.sqrt(252.0)
            ann_vol = max(ann_vol, 0.05)  # 防止极低波动导致权重爆炸
            vol_map[s] = round(ann_vol, 4)

            # 相关性拥挤度惩罚：对每一个超出阈值的正相关同源资产施加稀释
            excess_corr = sum(max(0.0, corr_matrix[s][other] - self.corr_threshold) for other in syms if other != s)
            corr_penalty = 1.0 / (1.0 + 1.5 * excess_corr)
            corr_penalty_map[s] = round(corr_penalty, 3)

            tier_alloc = float(a["allocation_ratio"])
            vrp_mult = self.vrp_equity_scale_inverted if (vrp_inverted and a.get("market") == "US_EQUITY") else 1.0
            raw_weights[s] = (tier_alloc * corr_penalty * vrp_mult) / ann_vol

        # 归一化并施加单品种上限（20%），剩余资金留作现金缓冲
        total_raw = sum(raw_weights.values())
        weights: Dict[str, float] = {}
        if total_raw > 0:
            for s, rw in raw_weights.items():
                w = rw / total_raw
                # 若触发 VRP 倒挂，美股缩减部分保留为现金对冲缓冲，不强行再分配给高风险资产
                weights[s] = round(min(self.max_single_weight, w), 4)

        total_invested = round(sum(weights.values()), 4)
        cash_buffer = round(max(0.0, 1.0 - total_invested), 4)

        # 3. 在共同有效样本外区间合成统一组合净值曲线（取最近最多 500 个共同/并集交易日）
        all_dates = sorted({d for m in ret_maps.values() for d in m.keys()})
        # 仅从至少有 50% 活跃资产有数据的日期起算，避免早期单一品种失真
        min_active = max(1, int(len(valid) * 0.5))
        eval_dates = [d for d in all_dates if sum(1 for s in syms if d in ret_maps[s]) >= min_active]

        eq = self.portfolio_capital
        peak = eq
        max_dd = 0.0
        port_rets: List[float] = []
        port_curve: List[Tuple[str, float]] = []

        for d in eval_dates:
            day_r = sum(weights[s] * ret_maps[s].get(d, 0.0) for s in syms)
            eq *= (1.0 + day_r)
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak if peak > 0 else 0.0
            if dd > max_dd:
                max_dd = dd
            port_rets.append(day_r)
            port_curve.append((d, round(eq, 2)))

        n_days = max(1, len(port_rets))
        total_ret = (eq / self.portfolio_capital) - 1.0
        ann_ret = (1.0 + total_ret) ** (252.0 / n_days) - 1.0 if total_ret > -0.99 else -1.0
        mean_pr = sum(port_rets) / n_days
        std_pr = math.sqrt(sum((r - mean_pr) ** 2 for r in port_rets) / max(1, n_days - 1))
        sharpe = (mean_pr / std_pr) * math.sqrt(252.0) if std_pr > 1e-10 else 0.0
        downside = [r for r in port_rets if r < 0]
        down_std = math.sqrt(sum(r ** 2 for r in downside) / max(1, len(downside))) if downside else 0.0
        sortino = (mean_pr / down_std) * math.sqrt(252.0) if down_std > 1e-10 else 0.0
        calmar = (ann_ret / max_dd) if max_dd > 1e-6 else 0.0

        return {
            "status": "PORTFOLIO_ACTIVE",
            "eval_period": f"{eval_dates[0]} -> {eval_dates[-1]}" if eval_dates else "-",
            "eval_days": len(eval_dates),
            "portfolio_capital": self.portfolio_capital,
            "total_invested_weight": total_invested,
            "cash_buffer_weight": cash_buffer,
            "vrp_hedge_triggered": vrp_inverted,
            "vrp_note": (
                f"VRP={vrp_pct:+.2f}% 处于倒挂避险区，美股风险预算自动缩减至 {self.vrp_equity_scale_inverted:.0%}"
                if vrp_inverted
                else "VRP 正常，美股按标准风险平价配仓"
            ),
            "weights": weights,
            "ann_vols": vol_map,
            "corr_penalties": corr_penalty_map,
            "high_corr_pairs": sorted(high_corr_pairs, key=lambda x: abs(float(x["corr"])), reverse=True),
            "portfolio_metrics": {
                "total_return": round(total_ret, 4),
                "annualized_return": round(ann_ret, 4),
                "sharpe": round(sharpe, 3),
                "sortino": round(sortino, 3),
                "calmar": round(calmar, 3),
                "max_drawdown": round(max_dd, 4),
                "final_equity": round(eq, 2),
            },
            "equity_curve": port_curve,
        }


# -----------------------------
# 8. CIOAgent（v4 首席投资官）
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
        return round(oos.sharpe + 0.25 * min(oos.calmar, 5.0) - 2.0 * oos.max_drawdown, 4)

    def run_pipeline(self, csv_path: Optional[str], output_json: str) -> Tuple[Dict, Dict[str, float]]:
        bars = self.data_agent.load(csv_path)
        split_idx = int(len(bars) * 0.6)
        candidates = self.research_agent.propose_candidates()

        results = []
        best_tier_a = None
        best_tier_b = None
        returns_lookup: Dict[str, Dict[str, float]] = {}

        for cfg in candidates:
            is_metrics, _, _, _ = self.validation_agent.run_backtest(bars, cfg, cfg.slow_window + 2, split_idx)
            oos_metrics, oos_orders, oos_curve, oos_rets_by_date = self.validation_agent.run_backtest(bars, cfg, split_idx, len(bars))
            verdict = RiskAgent.evaluate_tier(oos_metrics, self.max_drawdown_limit)
            score = self._score_candidate(oos_metrics)
            returns_lookup[cfg.name] = oos_rets_by_date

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

            if verdict.tier == "TIER_A_FULL" and (best_tier_a is None or score > best_tier_a["score"]):
                best_tier_a = record
            elif verdict.tier == "TIER_B_HALF" and (best_tier_b is None or score > best_tier_b["score"]):
                best_tier_b = record

        selected = best_tier_a if best_tier_a is not None else best_tier_b
        selected_rets = returns_lookup.get(selected["strategy"], {}) if selected else {}

        report = {
            "engine_version": "v4.0_portfolio_risk_parity",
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
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report, selected_rets


def main() -> None:
    parser = argparse.ArgumentParser(description="全自动 AI 量化交易工作组 v4（四策略族 + 组合级风险平价）")
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--capital", type=float, default=100000.0)
    parser.add_argument("--max-dd", type=float, default=0.20)
    parser.add_argument("--out", type=str, default="paper_trading_audit_v4.json")
    args = parser.parse_args()

    cio = CIOAgent(initial_capital=args.capital, max_drawdown_limit=args.max_dd)
    report, _ = cio.run_pipeline(csv_path=args.csv, output_json=args.out)
    print(f"=== v4 单品种验证: {report['data_source']} | {report['selected_tier_label']} | {report['selected_strategy']} ===")
    for c in report["candidates"]:
        oos = c["out_of_sample"]
        print(f"- {c['strategy']:<26} | {c['tier']:<11} | ret={oos['total_return']:+.2%} | sharpe={oos['sharpe']:+.2f} | dd={oos['max_drawdown']:.2%}")


if __name__ == "__main__":
    main()
