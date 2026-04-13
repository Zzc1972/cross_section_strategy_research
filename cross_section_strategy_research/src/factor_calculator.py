"""
因子计算模块
"""
import numpy as np
import pandas as pd
import config


def calc_momentum(close: pd.DataFrame, window: int = None) -> pd.DataFrame:
    """
    计算动量因子
    公式：过去N日收益率
    """
    window = window or config.MOMENTUM_WINDOW
    return close.pct_change(window)


def calc_volatility(close: pd.DataFrame, window: int = None) -> pd.DataFrame:
    """
    计算波动率因子
    公式：过去N日收益率的标准差
    """
    window = window or config.VOLATILITY_WINDOW
    return close.pct_change().rolling(window).std()


def calc_market_cap(cap_panel: pd.DataFrame) -> pd.DataFrame:
    """
    计算市值因子
    """
    if cap_panel is None:
        return None
    return cap_panel


def standardize_factor(factor: pd.DataFrame) -> pd.DataFrame:
    """
    因子标准化（Z-score）
    """
    return (factor - factor.mean(axis=1).values.reshape(-1, 1)) / factor.std(axis=1).values.reshape(-1, 1)


def build_composite_score(close: pd.DataFrame, cap_panel: pd.DataFrame) -> pd.DataFrame:
    """
    构建复合因子得分
    """
    # 计算各因子
    momentum = calc_momentum(close)
    volatility = calc_volatility(close)
    market_cap = calc_market_cap(cap_panel)

    # 因子标准化
    mom_std = standardize_factor(momentum)
    vol_std = standardize_factor(-volatility)  # 低波动为正

    # 等权重组合
    if market_cap is not None:
        cap_std = standardize_factor(-market_cap)  # 小市值为正
        composite = (mom_std + vol_std + cap_std) / 3
    else:
        composite = (mom_std + vol_std) / 2

    return composite


def calc_factor_ic(factor: pd.DataFrame, fwd_return: pd.DataFrame, periods: int = 1) -> pd.Series:
    """
    计算因子IC（信息系数）
    """
    ic_list = []
    for date in factor.index:
        if date not in fwd_return.index:
            continue
        factor_vals = factor.loc[date].dropna()
        return_vals = fwd_return.loc[date].dropna()
        common = factor_vals.index.intersection(return_vals.index)
        if len(common) > 10:
            ic = factor_vals.loc[common].corr(return_vals.loc[common])
            ic_list.append(ic)
    return pd.Series(ic_list, index=factor.index[:len(ic_list)])


def calc_momentum_quality(close: pd.DataFrame, cap_panel: pd.DataFrame) -> pd.DataFrame:
    """
    计算动量质量因子（防崩溃）
    结合动量持续性和波动率调整
    """
    # 计算基础动量
    momentum = calc_momentum(close)
    
    # 计算动量持续性（过去不同时间窗口的动量一致性）
    momentum_10 = calc_momentum(close, window=10)
    momentum_30 = calc_momentum(close, window=30)
    
    # 计算动量一致性（不同窗口动量的方向一致性）
    # 计算三个动量的符号
    sign_mom = np.sign(momentum)
    sign_mom_10 = np.sign(momentum_10)
    sign_mom_30 = np.sign(momentum_30)
    
    # 计算一致性得分：三个符号的平均值的绝对值
    consistency = abs((sign_mom + sign_mom_10 + sign_mom_30) / 3)
    
    # 波动率调整的动量
    volatility = calc_volatility(close)
    # 处理除以零和NaN的情况
    vol_adjusted_momentum = momentum / volatility.replace(0, np.nan)
    vol_adjusted_momentum = vol_adjusted_momentum.fillna(0)
    
    # 因子标准化
    mom_std = standardize_factor(vol_adjusted_momentum)
    consistency_std = standardize_factor(consistency)
    
    # 结合小市值因子
    if cap_panel is not None:
        cap_std = standardize_factor(-cap_panel)  # 小市值为正
        composite = (mom_std + consistency_std + cap_std) / 3
    else:
        composite = (mom_std + consistency_std) / 2
    
    return composite
