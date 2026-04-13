"""
报告生成模块
"""
import os
import matplotlib.pyplot as plt
import pandas as pd


def generate_pdf_report(nav: pd.Series, daily_ret: pd.Series, metrics: dict, 
                       turnover: pd.Series, output_path: str, ic_series: pd.Series = None) -> None:
    """
    生成报告（生成图片和文本报告）
    """
    # 创建结果目录
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 生成文本报告
    report_path = os.path.join(os.path.dirname(output_path), "backtest_report.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("截面多空策略回测报告\n")
        f.write("=" * 50 + "\n")
        f.write(f"回测期间: {nav.index[0]} 至 {nav.index[-1]}\n")
        f.write(f"交易天数: {len(nav)}\n")
        f.write("\n回测指标\n")
        f.write("-" * 30 + "\n")
        f.write(f"年化收益率: {metrics['annual_return']:.4f}\n")
        f.write(f"年化波动率: {metrics['annual_volatility']:.4f}\n")
        f.write(f"夏普比率: {metrics['sharpe_ratio']:.4f}\n")
        f.write(f"最大回撤: {metrics['max_drawdown']:.4f}%\n")
        if metrics['information_ratio'] is not None:
            f.write(f"信息比率: {metrics['information_ratio']:.4f}\n")
        
        if ic_series is not None:
            f.write("\n因子IC分析\n")
            f.write("-" * 30 + "\n")
            f.write(f"IC均值: {ic_series.mean():.4f}\n")
            f.write(f"ICIR: {ic_series.mean()/ic_series.std():.4f}\n")
    
    # 绘制净值曲线
    plt.figure(figsize=(10, 6))
    plt.plot(nav.index, nav, label="策略净值")
    plt.title("策略净值曲线")
    plt.xlabel("日期")
    plt.ylabel("净值")
    plt.legend()
    plt.grid(True)
    
    # 保存图表
    img_path = os.path.join(os.path.dirname(output_path), "nav_plot.png")
    plt.savefig(img_path)
    plt.close()
    
    # 绘制IC分布图（如果有）
    if ic_series is not None:
        plt.figure(figsize=(10, 6))
        plt.hist(ic_series, bins=20)
        plt.title("IC分布")
        plt.xlabel("IC值")
        plt.ylabel("频率")
        plt.grid(True)
        
        # 保存图表
        ic_img_path = os.path.join(os.path.dirname(output_path), "ic_hist.png")
        plt.savefig(ic_img_path)
        plt.close()
    
    print(f"报告已生成: {report_path}")
    print(f"净值曲线: {img_path}")
    if ic_series is not None:
        print(f"IC分布图: {ic_img_path}")

