"""
主入口：截面多空交易系统
运行方式：
    python main.py                         # 完整流程
    python main.py --skip-fetch            # 使用缓存数据
    python main.py --start 2021-01-01 --end 2023-12-31  # 自定义时段
    python main.py --demo                  # 使用模拟数据（无需联网）
"""
import argparse
import logging
import os
import sys
import numpy as np
import pandas as pd

import config
from src.factor_calculator import build_composite_score, calc_factor_ic, calc_momentum_quality
from src.portfolio_constructor import get_rebalance_dates, build_portfolio_series
from src.backtester import run_backtest, print_metrics
from src.report_generator import generate_pdf_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── 模拟数据生成（Demo 模式，无需网络） ────────────────────────

def generate_demo_data(n_stocks: int = 200, start: str = None, end: str = None):
    """
    生成模拟的股票价格面板和基准指数数据，用于离线演示。
    """
    start = start or config.START_DATE
    end   = end   or config.END_DATE

    np.random.seed(42)
    dates  = pd.bdate_range(start, end)
    codes  = [f"{i:06d}" for i in range(1, n_stocks + 1)]

    # 模拟股票收益率：均值稍正，截面有分散度
    mu    = 0.0003
    sigma = 0.02
    ret   = np.random.normal(mu, sigma, size=(len(dates), n_stocks))

    # 加入截面动量效应（前20%延续，后20%均值回归）
    for t in range(20, len(dates)):
        past = ret[t-20:t, :].mean(axis=0)
        rank = past.argsort().argsort() / n_stocks   # 0~1
        signal = (rank - 0.5) * 0.002
        ret[t, :] += signal

    # 加入动量崩溃场景（在某些时间点）
    crash_dates = [dates[len(dates)//4], dates[len(dates)//2], dates[3*len(dates)//4]]
    for crash_date in crash_dates:
        crash_idx = dates.get_loc(crash_date)
        if crash_idx > 20:
            # 让过去表现好的股票大幅下跌
            past = ret[crash_idx-20:crash_idx, :].mean(axis=0)
            rank = past.argsort().argsort() / n_stocks
            # 前20%的股票下跌，后20%的股票上涨
            crash_effect = (0.5 - rank) * 0.05
            ret[crash_idx, :] += crash_effect

    price = pd.DataFrame(
        (1 + ret).cumprod(axis=0) * 10,
        index=dates,
        columns=codes,
    )

    # 模拟市场市值（初始化后固定，小市值偏向低编号）
    cap_base = np.exp(np.random.normal(5, 1, n_stocks))  # 亿元
    cap_panel = pd.DataFrame(
        np.tile(cap_base, (len(dates), 1)),
        index=dates,
        columns=codes,
    )

    # 基准指数（市场等权）
    benchmark_ret = ret.mean(axis=1)
    benchmark = pd.Series(
        (1 + benchmark_ret).cumprod() * 1000,
        index=dates,
        name="benchmark",
    )

    panels = {"close": price, "volume": None, "turnover": None}
    logger.info(f"[Demo] 模拟数据生成完成：{n_stocks} 只股票，{len(dates)} 个交易日")
    return panels, cap_panel, benchmark


# ── 主流程 ────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="截面多空交易系统")
    parser.add_argument("--skip-fetch", action="store_true", help="跳过数据下载，使用缓存")
    parser.add_argument("--demo",       action="store_true", help="使用模拟数据（无需联网）")
    parser.add_argument("--start",      default=config.START_DATE, help="回测开始日期")
    parser.add_argument("--end",        default=config.END_DATE,   help="回测结束日期")
    parser.add_argument("--stocks",     type=int, default=200,     help="股票数量上限")
    parser.add_argument("--momentum-quality", action="store_true", help="使用动量质量因子")
    args = parser.parse_args()

    # 动态覆盖配置
    config.START_DATE = args.start
    config.END_DATE   = args.end

    os.makedirs(config.DATA_DIR,    exist_ok=True)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    logger.info("=" * 55)
    logger.info("  截面多空量化交易系统 启动")
    logger.info(f"  回测区间：{config.START_DATE}  ~  {config.END_DATE}")
    logger.info("=" * 55)

    # ── Step 1：获取数据 ──────────────────────────────────────
    if args.demo:
        logger.info("[Step 1] Demo 模式：生成模拟数据...")
        panels, cap_panel, benchmark = generate_demo_data(
            n_stocks=args.stocks,
            start=args.start,
            end=args.end,
        )
    else:
        logger.info("[Step 1] 获取真实市场数据...")
        from src.data_fetcher import (
            get_stock_list, get_price_panel,
            get_index_price, get_market_cap_panel,
        )
        use_cache = args.skip_fetch

        stocks    = get_stock_list(use_cache=use_cache)
        panels    = get_price_panel(stocks, args.start, args.end,
                                    use_cache=use_cache, max_stocks=args.stocks)
        cap_panel = None   # 市值数据可选（获取耗时较长）
        benchmark = get_index_price("000300", args.start, args.end, use_cache=use_cache)

    close = panels["close"]
    if close is None or close.empty:
        logger.error("价格数据为空，退出")
        sys.exit(1)

    logger.info(f"价格面板尺寸：{close.shape}（日期 × 股票数）")

    # ── Step 2：因子计算 ──────────────────────────────────────
    logger.info("[Step 2] 计算截面因子得分...")
    if args.momentum_quality:
        logger.info("使用动量质量因子（防崩溃）...")
        composite_score = calc_momentum_quality(close, cap_panel)
    else:
        composite_score = build_composite_score(close, cap_panel)
    logger.info(f"因子得分矩阵：{composite_score.shape}")

    # ── Step 3：组合构建 ──────────────────────────────────────
    logger.info("[Step 3] 构建多空组合...")
    rebalance_dates = get_rebalance_dates(close.index, config.REBALANCE_FREQ)
    portfolios = build_portfolio_series(composite_score, rebalance_dates)
    logger.info(f"共 {len(portfolios)} 个调仓日")

    # ── Step 4：回测 ──────────────────────────────────────────
    logger.info("[Step 4] 运行回测引擎...")
    result = run_backtest(portfolios, close, benchmark)
    print_metrics(result["metrics"])

    # ── Step 5：IC 分析 ───────────────────────────────────────
    logger.info("[Step 5] 计算因子 IC...")
    fwd_return = close.pct_change(config.REBALANCE_FREQ).shift(-config.REBALANCE_FREQ)
    ic_series = calc_factor_ic(composite_score, fwd_return, periods=config.REBALANCE_FREQ)
    if not ic_series.empty:
        logger.info(f"IC 均值={ic_series.mean():.4f}, ICIR={ic_series.mean()/ic_series.std():.4f}")

    # ── Step 6：保存结果 ──────────────────────────────────────
    logger.info("[Step 6] 保存中间结果...")
    result["nav"].to_csv(os.path.join(config.RESULTS_DIR, "nav.csv"))
    result["daily_ret"].to_csv(os.path.join(config.RESULTS_DIR, "daily_returns.csv"))

    # ── Step 7：生成 PDF 报告 ──────────────────────────────────
    logger.info("[Step 7] 生成 PDF 报告...")
    pdf_path = os.path.join(config.RESULTS_DIR, "backtest_report.pdf")
    generate_pdf_report(
        nav        = result["nav"],
        daily_ret  = result["daily_ret"],
        metrics    = result["metrics"],
        turnover   = result["turnover"],
        output_path= pdf_path,
        ic_series  = ic_series,
    )

    logger.info("\n" + "=" * 55)
    logger.info("  全流程完成！")
    logger.info(f"  PDF 报告：{pdf_path}")
    logger.info(f"  净值数据：{config.RESULTS_DIR}/nav.csv")
    logger.info("=" * 55)


if __name__ == "__main__":
    main()
