"""
全局配置
"""
import os

# 回测时间范围
START_DATE = "2021-01-01"
END_DATE   = "2023-12-31"

# 调仓频率（交易日）
REBALANCE_FREQ = 20

# 多空组合比例
TOP_PCT = 0.1    # 多头比例
BOTTOM_PCT = 0.1 # 空头比例

# 数据与结果目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# 因子配置
MOMENTUM_WINDOW = 20    # 动量计算窗口（交易日）
VOLATILITY_WINDOW = 20  # 波动率计算窗口（交易日）

# 交易成本（双边）
TRANSACTION_COST = 0.001

# 风险-free rate
RISK_FREE_RATE = 0.02
