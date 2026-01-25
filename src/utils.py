"""
Utility Functions Module
Helper functions for the basket trading system
"""
import numpy as np
import pandas as pd
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, List
import matplotlib.pyplot as plt
import seaborn as sns


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to config file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_results(
    results: Dict[str, Any], 
    filepath: str,
    format: str = 'csv'
) -> None:
    """
    Save results to file
    
    Args:
        results: Results dictionary or DataFrame
        filepath: Output file path
        format: Output format ('csv', 'json', 'pickle')
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    if isinstance(results, pd.DataFrame):
        if format == 'csv':
            results.to_csv(filepath)
        elif format == 'json':
            results.to_json(filepath)
        elif format == 'pickle':
            results.to_pickle(filepath)
    elif isinstance(results, dict):
        df = pd.DataFrame(results)
        if format == 'csv':
            df.to_csv(filepath)
        elif format == 'json':
            df.to_json(filepath)


def plot_equity_curves(
    returns_dict: Dict[str, pd.Series],
    title: str = "Strategy Comparison",
    figsize: tuple = (12, 6),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot equity curves for multiple strategies
    
    Args:
        returns_dict: Dictionary of {name: returns_series}
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = plt.cm.Set1(np.linspace(0, 1, len(returns_dict)))
    
    for (name, returns), color in zip(returns_dict.items(), colors):
        equity = (1 + returns).cumprod()
        ax.plot(equity.index, equity.values, label=name, color=color, linewidth=1.5)
    
    ax.set_title(title, fontsize=14)
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Cumulative Return', fontsize=12)
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_drawdown(
    returns: pd.Series,
    title: str = "Drawdown",
    figsize: tuple = (12, 4),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot drawdown chart
    
    Args:
        returns: Returns series
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max * 100
    
    ax.fill_between(drawdown.index, drawdown.values, 0, alpha=0.5, color='red')
    ax.plot(drawdown.index, drawdown.values, color='darkred', linewidth=1)
    
    ax.set_title(title, fontsize=14)
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Drawdown (%)', fontsize=12)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_rolling_sharpe(
    returns_dict: Dict[str, pd.Series],
    window: int = 63,
    title: str = "Rolling Sharpe Ratio",
    figsize: tuple = (12, 5),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot rolling Sharpe ratio
    
    Args:
        returns_dict: Dictionary of {name: returns_series}
        window: Rolling window size
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = plt.cm.Set1(np.linspace(0, 1, len(returns_dict)))
    
    for (name, returns), color in zip(returns_dict.items(), colors):
        rolling_sharpe = returns.rolling(window).apply(
            lambda x: x.mean() / x.std() * np.sqrt(252) if x.std() != 0 else 0
        )
        ax.plot(rolling_sharpe.index, rolling_sharpe.values, label=name, color=color, linewidth=1.5)
    
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax.set_title(f"{title} ({window}-day)", fontsize=14)
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Sharpe Ratio', fontsize=12)
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_spread_and_signals(
    spread: pd.Series,
    signals: pd.DataFrame,
    title: str = "Spread and Trading Signals",
    figsize: tuple = (14, 8),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot spread with z-score and trading signals
    
    Args:
        spread: Spread series
        signals: Signals DataFrame from strategy
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
    
    # Spread
    ax1 = axes[0]
    ax1.plot(spread.index, spread.values, color='blue', linewidth=1)
    ax1.set_ylabel('Spread', fontsize=11)
    ax1.set_title(title, fontsize=14)
    ax1.grid(True, alpha=0.3)
    
    # Z-Score with thresholds
    ax2 = axes[1]
    z_score = signals['z_score']
    ax2.plot(z_score.index, z_score.values, color='blue', linewidth=1)
    ax2.axhline(y=2, color='red', linestyle='--', alpha=0.7, label='Entry')
    ax2.axhline(y=-2, color='red', linestyle='--', alpha=0.7)
    ax2.axhline(y=0.5, color='green', linestyle='--', alpha=0.7, label='Exit')
    ax2.axhline(y=-0.5, color='green', linestyle='--', alpha=0.7)
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    ax2.set_ylabel('Z-Score', fontsize=11)
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    # Position
    ax3 = axes[2]
    positions = signals['position']
    ax3.fill_between(positions.index, positions.values, 0, 
                     where=positions > 0, alpha=0.5, color='green', label='Long')
    ax3.fill_between(positions.index, positions.values, 0, 
                     where=positions < 0, alpha=0.5, color='red', label='Short')
    ax3.set_ylabel('Position', fontsize=11)
    ax3.set_xlabel('Date', fontsize=11)
    ax3.legend(loc='upper right')
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_optimization_convergence(
    convergence_history: List[float],
    title: str = "Bayesian Optimization Convergence",
    figsize: tuple = (10, 5),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot optimization convergence
    
    Args:
        convergence_history: List of scores at each iteration
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.plot(range(1, len(convergence_history) + 1), convergence_history, 
            color='blue', linewidth=1.5, marker='o', markersize=3)
    
    # Best so far line
    best_so_far = pd.Series(convergence_history).cummax()
    ax.plot(range(1, len(best_so_far) + 1), best_so_far, 
            color='green', linewidth=2, linestyle='--', label='Best so far')
    
    ax.set_title(title, fontsize=14)
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Objective (Sharpe Ratio)', fontsize=12)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def generate_report(
    bo_returns: pd.Series,
    johansen_returns: pd.Series,
    output_dir: str = "results/reports"
) -> str:
    """
    Generate comparison report
    
    Args:
        bo_returns: Bayesian optimization returns
        johansen_returns: Johansen baseline returns
        output_dir: Output directory
        
    Returns:
        Report as string
    """
    from .metrics import PerformanceMetrics
    
    metrics = PerformanceMetrics()
    bo_metrics = metrics.calculate_all(bo_returns)
    johansen_metrics = metrics.calculate_all(johansen_returns)
    
    report = []
    report.append("="*60)
    report.append(" BASKET TRADING STRATEGY COMPARISON REPORT")
    report.append("="*60)
    report.append("")
    report.append(f"Date Range: {bo_returns.index[0].strftime('%Y-%m-%d')} to {bo_returns.index[-1].strftime('%Y-%m-%d')}")
    report.append(f"Total Trading Days: {len(bo_returns)}")
    report.append("")
    report.append("-"*60)
    report.append(" PERFORMANCE METRICS")
    report.append("-"*60)
    report.append("")
    report.append(f"{'Metric':<25} {'Bayesian Opt':>15} {'Johansen':>15}")
    report.append("-"*55)
    report.append(f"{'Sharpe Ratio':<25} {bo_metrics['sharpe_ratio']:>15.3f} {johansen_metrics['sharpe_ratio']:>15.3f}")
    report.append(f"{'Sortino Ratio':<25} {bo_metrics['sortino_ratio']:>15.3f} {johansen_metrics['sortino_ratio']:>15.3f}")
    report.append(f"{'Calmar Ratio':<25} {bo_metrics['calmar_ratio']:>15.3f} {johansen_metrics['calmar_ratio']:>15.3f}")
    report.append(f"{'Total Return':<25} {bo_metrics['total_return']*100:>14.2f}% {johansen_metrics['total_return']*100:>14.2f}%")
    report.append(f"{'Annualized Return':<25} {bo_metrics['annualized_return']*100:>14.2f}% {johansen_metrics['annualized_return']*100:>14.2f}%")
    report.append(f"{'Max Drawdown':<25} {bo_metrics['max_drawdown']*100:>14.2f}% {johansen_metrics['max_drawdown']*100:>14.2f}%")
    report.append(f"{'Annualized Vol':<25} {bo_metrics['annualized_volatility']*100:>14.2f}% {johansen_metrics['annualized_volatility']*100:>14.2f}%")
    report.append(f"{'Win Rate':<25} {bo_metrics['win_rate']*100:>14.2f}% {johansen_metrics['win_rate']*100:>14.2f}%")
    report.append(f"{'Profit Factor':<25} {bo_metrics['profit_factor']:>15.3f} {johansen_metrics['profit_factor']:>15.3f}")
    report.append("")
    report.append("-"*60)
    report.append(" IMPROVEMENT ANALYSIS")
    report.append("-"*60)
    
    sharpe_imp = bo_metrics['sharpe_ratio'] - johansen_metrics['sharpe_ratio']
    return_imp = bo_metrics['total_return'] - johansen_metrics['total_return']
    dd_imp = bo_metrics['max_drawdown'] - johansen_metrics['max_drawdown']
    
    report.append(f"{'Sharpe Improvement:':<25} {sharpe_imp:>+.3f}")
    report.append(f"{'Return Improvement:':<25} {return_imp*100:>+.2f}%")
    report.append(f"{'Drawdown Improvement:':<25} {dd_imp*100:>+.2f}%")
    report.append("")
    report.append("="*60)
    
    report_text = "\n".join(report)
    
    # Save report
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    with open(f"{output_dir}/comparison_report.txt", 'w') as f:
        f.write(report_text)
    
    return report_text
