"""
数据获取模块
"""
import os
import time
import pandas as pd
import akshare as ak
import config


def get_stock_list(use_cache: bool = True) -> list:
    """
    获取股票列表
    """
    cache_file = os.path.join(config.DATA_DIR, "stock_list.csv")
    
    if use_cache and os.path.exists(cache_file):
        df = pd.read_csv(cache_file)
        return df["code"].tolist()
    
    # 使用akshare获取股票列表
    stock_df = ak.stock_info_a_code_name()
    stock_list = stock_df["code"].tolist()
    
    # 保存缓存
    os.makedirs(config.DATA_DIR, exist_ok=True)
    stock_df.to_csv(cache_file, index=False)
    
    return stock_list


def get_price_panel(stocks: list, start_date: str, end_date: str, 
                   use_cache: bool = True, max_stocks: int = 200) -> dict:
    """
    获取价格面板
    """
    cache_file = os.path.join(config.DATA_DIR, f"price_panel_{start_date}_{end_date}.pkl")
    
    if use_cache and os.path.exists(cache_file):
        panels = pd.read_pickle(cache_file)
        return panels
    
    # 限制股票数量
    stocks = stocks[:max_stocks]
    
    # 获取价格数据
    close_data = []
    volume_data = []
    turnover_data = []
    
    for i, stock in enumerate(stocks):
        try:
            # 使用akshare获取股票数据
            df = ak.stock_zh_a_daily(symbol=stock, start_date=start_date, end_date=end_date)
            if not df.empty:
                df = df.set_index("date")
                close_data.append(df["close"])
                volume_data.append(df["volume"])
                turnover_data.append(df["amount"] / df["close"] / 100000000)  # 换手率
            
            # 避免请求过于频繁
            if i % 10 == 0:
                time.sleep(1)
        except Exception as e:
            print(f"获取{stock}数据失败: {e}")
    
    # 构建面板
    close = pd.concat(close_data, axis=1)
    close.columns = stocks[:len(close_data)]
    
    volume = pd.concat(volume_data, axis=1)
    volume.columns = stocks[:len(volume_data)]
    
    turnover = pd.concat(turnover_data, axis=1)
    turnover.columns = stocks[:len(turnover_data)]
    
    panels = {
        "close": close,
        "volume": volume,
        "turnover": turnover
    }
    
    # 保存缓存
    os.makedirs(config.DATA_DIR, exist_ok=True)
    pd.to_pickle(panels, cache_file)
    
    return panels


def get_index_price(index_code: str, start_date: str, end_date: str, 
                   use_cache: bool = True) -> pd.Series:
    """
    获取指数价格
    """
    cache_file = os.path.join(config.DATA_DIR, f"index_{index_code}_{start_date}_{end_date}.pkl")
    
    if use_cache and os.path.exists(cache_file):
        return pd.read_pickle(cache_file)
    
    # 使用akshare获取指数数据
    df = ak.stock_zh_index_daily(symbol=index_code)
    df = df.set_index("date")
    price = df["close"]
    
    # 保存缓存
    os.makedirs(config.DATA_DIR, exist_ok=True)
    pd.to_pickle(price, cache_file)
    
    return price


def get_market_cap_panel(stocks: list, start_date: str, end_date: str, 
                        use_cache: bool = True) -> pd.DataFrame:
    """
    获取市值面板
    """
    cache_file = os.path.join(config.DATA_DIR, f"market_cap_{start_date}_{end_date}.pkl")
    
    if use_cache and os.path.exists(cache_file):
        return pd.read_pickle(cache_file)
    
    # 这里简化处理，实际应该从财务数据获取
    # 暂时返回None，由因子计算模块处理
    return None
