# 全球多市场 AI 量化工作组 v3 每日战报（2026-12-29）

- **运行时间（北京时间）**：2026-12-29 10:46:32
- **三级准入漏斗**：Tier A 正式满仓 **6** | Tier B 半仓观察 **4** | Tier C 淘汰 **2**
- **风控红线**：单品种独立模拟 100,000，硬回撤熔断锁定 **20%**（自动托管替换已开启）

## 一、国内大宗商品期货（7 品种）
| 品种 | 代码 | 漏斗级别 | 仓位 | 在役/候选策略 | 样本外收益 | 夏普 | 最大回撤 | 期末净值 | 托管动作 |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| 原油 | `SC0` | Tier A 正式满仓 | 100% | `VolTarget_Trend_15_45` | +30.97% | +0.62 | 17.33% | 130,970.17 | AUTO_DEPLOYED |
| 黄金 | `AU0` | Tier A 正式满仓 | 100% | `VolTarget_Trend_20_60` | +130.31% | +0.94 | 16.69% | 230,306.33 | AUTO_DEPLOYED |
| 铜 | `CU0` | Tier B 半仓观察 | 50% | `Efficiency_DualMom_20_60` | +34.57% | +0.42 | 15.42% | 134,574.73 | AUTO_DEPLOYED |
| 铝 | `AL0` | Tier C 淘汰 | 0% | `空仓(最优候选:Donchian_Breakout_20_10)` | +51.13% | +0.54 | 20.08% | 151,129.04 | STAY_CASH |
| PVC | `V0` | Tier B 半仓观察 | 50% | `VolTarget_Trend_10_30` | +52.08% | +0.57 | 19.10% | 152,076.83 | AUTO_DEPLOYED |
| 豆粕 | `M0` | Tier C 淘汰 | 0% | `空仓(最优候选:VolTarget_Trend_10_30)` | -14.35% | -0.28 | 18.86% | 85,654.86 | STAY_CASH |
| 棕榈油 | `P0` | Tier B 半仓观察 | 50% | `Donchian_Breakout_20_10` | +40.58% | +0.49 | 18.89% | 140,583.81 | AUTO_DEPLOYED |

## 二、美股与外盘期货扩展池
| 品种 | 代码 | 漏斗级别 | 仓位 | 在役/候选策略 | 样本外收益 | 夏普 | 最大回撤 | 期末净值 | 托管动作 |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| 标普500 ETF | `SPY` | Tier A 正式满仓 | 100% | `VolTarget_Trend_10_30` | +17.57% | +0.62 | 12.11% | 117,574.35 | AUTO_DEPLOYED |
| 纳指100 ETF | `QQQ` | Tier B 半仓观察 | 50% | `VolTarget_Trend_10_30` | +8.94% | +0.35 | 15.57% | 108,944.01 | AUTO_DEPLOYED |
| 英伟达 | `NVDA` | Tier A 正式满仓 | 100% | `Efficiency_DualMom_20_60` | +16.70% | +0.64 | 10.31% | 116,697.26 | AUTO_DEPLOYED |
| COMEX黄金 | `GC=F` | Tier A 正式满仓 | 100% | `VolTarget_Trend_20_60` | +53.85% | +1.43 | 15.53% | 153,850.64 | AUTO_DEPLOYED |
| WTI原油 | `CL=F` | Tier A 正式满仓 | 100% | `VolTarget_Trend_15_45` | +57.99% | +1.18 | 12.02% | 157,987.01 | AUTO_DEPLOYED |

## 三、美股期权与波动率溢价监控（VRP 框架）
- **SPY 现价**：738.58 | **20日已实现波动率 (RV20)**：20.56% | **VIX**：15.43% | **VRP (VIX-RV20)**：-5.13%
- **波动率状态判定**：倒挂避险区（暂停卖方，适合买权对冲）
- **30天平值 Put 参考 Greeks**：理论价 11.979 | Delta -0.4652 | Vega 0.8415 | Theta -0.1755/天

## 四、今日模拟盘自动托管替换记录
- **SC0（原油）**：[AUTO_DEPLOYED] 首次达标，自动上线 VolTarget_Trend_15_45（TIER_A_FULL，仓位系数 100%）
- **AU0（黄金）**：[AUTO_DEPLOYED] 首次达标，自动上线 VolTarget_Trend_20_60（TIER_A_FULL，仓位系数 100%）
- **CU0（铜）**：[AUTO_DEPLOYED] 首次达标，自动上线 Efficiency_DualMom_20_60（TIER_B_HALF，仓位系数 50%）
- **V0（PVC）**：[AUTO_DEPLOYED] 首次达标，自动上线 VolTarget_Trend_10_30（TIER_B_HALF，仓位系数 50%）
- **P0（棕榈油）**：[AUTO_DEPLOYED] 首次达标，自动上线 Donchian_Breakout_20_10（TIER_B_HALF，仓位系数 50%）
- **SPY（标普500 ETF）**：[AUTO_DEPLOYED] 首次达标，自动上线 VolTarget_Trend_10_30（TIER_A_FULL，仓位系数 100%）
- **QQQ（纳指100 ETF）**：[AUTO_DEPLOYED] 首次达标，自动上线 VolTarget_Trend_10_30（TIER_B_HALF，仓位系数 50%）
- **NVDA（英伟达）**：[AUTO_DEPLOYED] 首次达标，自动上线 Efficiency_DualMom_20_60（TIER_A_FULL，仓位系数 100%）
- **GC=F（COMEX黄金）**：[AUTO_DEPLOYED] 首次达标，自动上线 VolTarget_Trend_20_60（TIER_A_FULL，仓位系数 100%）
- **CL=F（WTI原油）**：[AUTO_DEPLOYED] 首次达标，自动上线 VolTarget_Trend_15_45（TIER_A_FULL，仓位系数 100%）

![全球多市场 v3 每日对比图](daily_chart.png)

> 注：本战报由 AI 量化工作组 v3 自动生成，严格限定于模拟盘研究与风控演进，不构成实盘投资建议。
