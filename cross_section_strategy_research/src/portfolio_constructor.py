"""
组合构建模块
"""
import pandas as pd
import config


def get_rebalance_dates(dates: pd.DatetimeIndex, freq: int) -> list:
    """
    获取调仓日期列表
    """
    return dates[::freq].tolist()


def build_portfolio_series(factor_score: pd.DataFrame, rebalance_dates: list) -> dict:
    """
    构建多空组合
    """
    portfolios = {}
    
    for i, date in enumerate(rebalance_dates):
        if i == len(rebalance_dates) - 1:
            end_date = factor_score.index[-1]
        else:
            end_date = rebalance_dates[i + 1] - pd.Timedelta(days=1)
        
        # 获取因子得分
        score = factor_score.loc[date].dropna()
        if len(score) < 20:
            continue
        
        # 排序并划分多空组合
        sorted_score = score.sort_values(ascending=False)
        n_top = int(len(sorted_score) * config.TOP_PCT)
        n_bottom = int(len(sorted_score) * config.BOTTOM_PCT)
        
        long_stocks = sorted_score.head(n_top).index.tolist()
        short_stocks = sorted_score.tail(n_bottom).index.tolist()
        
        portfolios[date] = {
            "long": long_stocks,
            "short": short_stocks,
            "end_date": end_date
        }
    
    return portfolios
