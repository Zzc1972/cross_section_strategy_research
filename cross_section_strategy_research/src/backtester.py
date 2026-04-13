"""
回测引擎模块
"""
import numpy as np
import pandas as pd
import config


def run_backtest(portfolios: dict, close: pd.DataFrame, benchmark: pd.Series = None) -> dict:
    """
    运行回测
    """
    # 计算每日收益率
    daily_ret = close.pct_change()
    
    # 初始化结果
    nav = pd.Series(index=close.index, dtype=float)
    nav.iloc[0] = 1.0
    turnover = []
    turnover_dates = []
    
    # 跟踪当前持仓
    current_long = []
    current_short = []
    
    for i, date in enumerate(close.index[1:]):
        # 检查是否调仓日
        rebalance = False
        for rebalance_date, portfolio in portfolios.items():
            if date == rebalance_date:
                rebalance = True
                # 计算换手率
                if current_long or current_short:
                    long_turnover = len(set(current_long) - set(portfolio["long"])) / len(current_long) if current_long else 0
                    short_turnover = len(set(current_short) - set(portfolio["short"])) / len(current_short) if current_short else 0
                    turnover.append((long_turnover + short_turnover) / 2)
                    turnover_dates.append(rebalance_date)
                # 更新持仓
                current_long = portfolio["long"]
                current_short = portfolio["short"]
                break
        
        # 计算当日收益
        if current_long and current_short:
            # 等权重
            long_ret = daily_ret.loc[date, current_long].mean()
            short_ret = daily_ret.loc[date, current_short].mean()
            # 多空组合收益
            port_ret = long_ret - short_ret
            # 减去交易成本
            if rebalance:
                port_ret -= config.TRANSACTION_COST
        else:
            port_ret = 0
        
        # 更新净值
        nav.loc[date] = nav.iloc[i] * (1 + port_ret)
    
    # 计算指标
    metrics = calculate_metrics(nav, benchmark)
    
    return {
        "nav": nav,
        "daily_ret": nav.pct_change().dropna(),
        "metrics": metrics,
        "turnover": pd.Series(turnover, index=turnover_dates) if turnover else pd.Series()
    }


def calculate_metrics(nav: pd.Series, benchmark: pd.Series = None) -> dict:
    """
    计算回测指标
    """
    daily_ret = nav.pct_change().dropna()
    
    # 年化收益率
    annual_return = (nav.iloc[-1] / nav.iloc[0]) ** (252 / len(nav)) - 1
    
    # 年化波动率
    annual_volatility = daily_ret.std() * np.sqrt(252)
    
    # 夏普比率
    sharpe_ratio = (annual_return - config.RISK_FREE_RATE) / annual_volatility
    
    # 最大回撤
    drawdown = (nav / nav.cummax() - 1) * 100
    max_drawdown = drawdown.min()
    
    # 信息比率（如果有基准）
    if benchmark is not None:
        benchmark_ret = benchmark.pct_change().dropna()
        excess_ret = daily_ret - benchmark_ret.reindex(daily_ret.index)
        information_ratio = excess_ret.mean() / excess_ret.std() * np.sqrt(252)
    else:
        information_ratio = None
    
    return {
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown": max_drawdown,
        "information_ratio": information_ratio
    }

def print_metrics(metrics: dict) -> None:
    """
    打印回测指标
    """
    print("\n" + "=" * 40)
    print("回测指标")
    print("=" * 40)
    print(f"年化收益率: {metrics['annual_return']:.4f}")
    print(f"年化波动率: {metrics['annual_volatility']:.4f}")
    print(f"夏普比率: {metrics['sharpe_ratio']:.4f}")
    print(f"最大回撤: {metrics['max_drawdown']:.4f}%")
    if metrics['information_ratio'] is not None:
        print(f"信息比率: {metrics['information_ratio']:.4f}")
    print("=" * 40)
