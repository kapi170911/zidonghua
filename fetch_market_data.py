#!/usr/bin/env python3
"""
免费公开历史行情自动下载器（适配 ai_quant_engine.py）
--------------------------------------------------
无需手动打开行情软件导出，运行后自动生成标准 CSV：
  date,open,high,low,close,volume

支持市场：
  1. 美股 / ETF / 国际期货（Yahoo Finance，通过 yfinance）
     例：python3 fetch_market_data.py --source yahoo --symbol QQQ --period 5y --out qqq.csv
     例：python3 fetch_market_data.py --source yahoo --symbol MES=F --period 2y --out mes.csv
  2. 国内期货主力连续（AKShare，国内免费开源数据源）
     例：python3 fetch_market_data.py --source cn_futures --symbol M0 --out m0.csv
     （常用主力连续代码：M0 豆粕, MA0 甲醇, C0 玉米, RB0 螺纹钢, FG0 玻璃）

首次使用请先在本机终端安装对应依赖：
  pip install yfinance akshare
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def save_bars_csv(rows, out_path: str) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "open", "high", "low", "close", "volume"])
        writer.writerows(rows)
    print(f"已保存 {len(rows)} 根 K 线至: {p.resolve()}")


def fetch_yahoo(symbol: str, period: str, interval: str, out_path: str) -> None:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise SystemExit("缺少 yfinance，请先执行: pip install yfinance") from exc

    df = yf.download(symbol, period=period, interval=interval, auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise SystemExit(f"未获取到 {symbol} 的行情数据，请检查代码或网络。")

    # 兼容 yfinance 多级列名
    if hasattr(df.columns, "levels") and len(df.columns.levels) > 1:
        df.columns = df.columns.get_level_values(0)

    rows = []
    for idx, r in df.iterrows():
        date_str = idx.strftime("%Y-%m-%d")
        rows.append([
            date_str,
            round(float(r["Open"]), 4),
            round(float(r["High"]), 4),
            round(float(r["Low"]), 4),
            round(float(r["Close"]), 4),
            round(float(r["Volume"]), 2),
        ])
    rows.sort(key=lambda x: x[0])
    save_bars_csv(rows, out_path)


def fetch_cn_futures(symbol: str, out_path: str) -> None:
    try:
        import akshare as ak
    except ImportError as exc:
        raise SystemExit("缺少 akshare，请先执行: pip install akshare") from exc

    df = ak.futures_main_sina(symbol=symbol)
    if df is None or df.empty:
        raise SystemExit(f"未获取到国内期货 {symbol} 的主力连续行情。")

    rows = []
    for _, r in df.iterrows():
        date_str = str(r["日期"])[:10]
        rows.append([
            date_str,
            round(float(r["开盘价"]), 4),
            round(float(r["最高价"]), 4),
            round(float(r["最低价"]), 4),
            round(float(r["收盘价"]), 4),
            round(float(r["成交量"]), 2),
        ])
    rows.sort(key=lambda x: x[0])
    save_bars_csv(rows, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="免费公开历史行情自动下载器")
    parser.add_argument("--source", choices=["yahoo", "cn_futures"], required=True, help="数据源：yahoo（美股/国际期货）或 cn_futures（国内期货主力连续）")
    parser.add_argument("--symbol", required=True, help="标的代码，如 QQQ、SPY、MES=F、M0、RB0")
    parser.add_argument("--period", default="5y", help="仅 yahoo 有效：如 1y、2y、5y、max")
    parser.add_argument("--interval", default="1d", help="仅 yahoo 有效：默认 1d")
    parser.add_argument("--out", default="market_data.csv", help="输出 CSV 文件路径")
    args = parser.parse_args()

    if args.source == "yahoo":
        fetch_yahoo(args.symbol, args.period, args.interval, args.out)
    else:
        fetch_cn_futures(args.symbol, args.out)

    print(f"下一步可直接运行回测与模拟盘引擎：\n  python3 ai_quant_engine.py --csv {args.out} --capital 5000 --max-dd 0.20")


if __name__ == "__main__":
    main()
