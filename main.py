"""
Main Execution Script for Basket Trading with Bayesian Optimization

This script demonstrates the complete workflow:
1. Load price data for a basket of assets
2. Apply Johansen cointegration test (baseline)
3. Optimize weights using Bayesian Optimization
4. Run walk-forward backtests
5. Compare performance and generate reports
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from src.data_loader import DataLoader
from src.cointegration import JohansenCointegration
from src.bayesian_optimizer import BayesianWeightOptimizer, MultiObjectiveBayesianOptimizer
from src.trading_strategy import SpreadTradingStrategy
from src.backtester import Backtester, WalkForwardBacktester
from src.metrics import PerformanceMetrics
from src.utils import (
    load_config,
    plot_equity_curves,
    plot_drawdown,
    plot_rolling_sharpe,
    plot_optimization_convergence,
    generate_report
)


def main():
    """Main execution function"""
    
    print("="*60)
    print(" BASKET TRADING WITH BAYESIAN OPTIMIZATION")
    print("="*60)
    
    # =========================================================================
    # Configuration
    # =========================================================================
    
    # Try to load config, use defaults if not available
    try:
        config = load_config("config/config.yaml")
        TICKERS = config['data']['tickers']
        START_DATE = config['data']['start_date']
        END_DATE = config['data']['end_date']
        TRAIN_RATIO = config['data']['train_ratio']
        ENTRY_THRESHOLD = config['strategy']['entry_threshold']
        EXIT_THRESHOLD = config['strategy']['exit_threshold']
        TRANSACTION_COST = config['strategy']['transaction_cost']
        N_CALLS = config['optimizer']['n_calls']
        N_RANDOM_STARTS = config['optimizer']['n_random_starts']
        IN_SAMPLE_SIZE = config['walk_forward']['in_sample_size']
        OUT_SAMPLE_SIZE = config['walk_forward']['out_sample_size']
    except:
        # Default configuration
        TICKERS = ['XLF', 'XLK', 'XLE', 'XLV', 'XLI']
        START_DATE = '2018-01-01'
        END_DATE = '2024-01-01'
        TRAIN_RATIO = 0.7
        ENTRY_THRESHOLD = 2.0
        EXIT_THRESHOLD = 0.5
        TRANSACTION_COST = 0.001
        N_CALLS = 100
        N_RANDOM_STARTS = 20
        IN_SAMPLE_SIZE = 252
        OUT_SAMPLE_SIZE = 63
    
    print(f"\nAssets: {TICKERS}")
    print(f"Period: {START_DATE} to {END_DATE}")
    
    # =========================================================================
    # Step 1: Load Data
    # =========================================================================
    print("\n" + "-"*60)
    print("[STEP 1] Loading Data")
    print("-"*60)
    
    loader = DataLoader(TICKERS, START_DATE, END_DATE)
    prices = loader.fetch_data()
    print(f"Loaded {len(prices)} trading days for {len(TICKERS)} assets")
    print(f"Date range: {prices.index[0].strftime('%Y-%m-%d')} to {prices.index[-1].strftime('%Y-%m-%d')}")
    
    # =========================================================================
    # Step 2: Split Data
    # =========================================================================
    print("\n" + "-"*60)
    print("[STEP 2] Splitting Data")
    print("-"*60)
    
    train_data, test_data = loader.get_train_test_split(train_ratio=TRAIN_RATIO)
    print(f"Training set: {len(train_data)} days ({train_data.index[0].strftime('%Y-%m-%d')} to {train_data.index[-1].strftime('%Y-%m-%d')})")
    print(f"Testing set: {len(test_data)} days ({test_data.index[0].strftime('%Y-%m-%d')} to {test_data.index[-1].strftime('%Y-%m-%d')})")
    
    # =========================================================================
    # Step 3: Johansen Cointegration Test (Baseline)
    # =========================================================================
    print("\n" + "-"*60)
    print("[STEP 3] Johansen Cointegration Test (Baseline)")
    print("-"*60)
    
    johansen = JohansenCointegration()
    johansen.fit(train_data)
    
    is_coint, n_coint = johansen.test_cointegration()
    johansen_weights = johansen.get_weights()
    
    print(f"Cointegrated: {is_coint}")
    print(f"Number of cointegrating vectors: {n_coint}")
    print(f"Johansen weights: [{', '.join([f'{w:.4f}' for w in johansen_weights])}]")
    
    # Calculate half-life
    spread = johansen.get_spread(train_data)
    half_life = johansen.get_half_life(spread)
    print(f"Mean reversion half-life: {half_life:.1f} days")
    
    # Backtest on test data
    strategy = SpreadTradingStrategy(
        entry_threshold=ENTRY_THRESHOLD,
        exit_threshold=EXIT_THRESHOLD,
        transaction_cost=TRANSACTION_COST
    )
    backtester = Backtester(strategy)
    johansen_result = backtester.run(test_data, johansen_weights)
    
    print(f"\nJohansen Out-of-Sample Performance:")
    print(f"  Sharpe Ratio: {johansen_result.metrics['sharpe_ratio']:.3f}")
    print(f"  Total Return: {johansen_result.metrics['total_return']*100:.2f}%")
    print(f"  Max Drawdown: {johansen_result.metrics['max_drawdown']*100:.2f}%")
    print(f"  Trades: {johansen_result.trades}")
    
    # =========================================================================
    # Step 4: Bayesian Optimization
    # =========================================================================
    print("\n" + "-"*60)
    print("[STEP 4] Bayesian Optimization")
    print("-"*60)
    
    optimizer = BayesianWeightOptimizer(
        n_assets=len(TICKERS),
        objective='sharpe',
        n_calls=N_CALLS,
        n_random_starts=N_RANDOM_STARTS
    )
    
    print(f"Running {N_CALLS} optimization iterations...")
    bo_weights = optimizer.optimize(
        train_data,
        entry_threshold=ENTRY_THRESHOLD,
        exit_threshold=EXIT_THRESHOLD,
        transaction_cost=TRANSACTION_COST,
        verbose=False
    )
    
    summary = optimizer.get_optimization_summary()
    print(f"\nBO weights: [{', '.join([f'{w:.4f}' for w in bo_weights])}]")
    print(f"Best in-sample Sharpe: {summary['best_score']:.3f}")
    
    # Backtest on test data
    strategy = SpreadTradingStrategy(
        entry_threshold=ENTRY_THRESHOLD,
        exit_threshold=EXIT_THRESHOLD,
        transaction_cost=TRANSACTION_COST
    )
    backtester = Backtester(strategy)
    bo_result = backtester.run(test_data, bo_weights)
    
    print(f"\nBO Out-of-Sample Performance:")
    print(f"  Sharpe Ratio: {bo_result.metrics['sharpe_ratio']:.3f}")
    print(f"  Total Return: {bo_result.metrics['total_return']*100:.2f}%")
    print(f"  Max Drawdown: {bo_result.metrics['max_drawdown']*100:.2f}%")
    print(f"  Trades: {bo_result.trades}")
    
    # =========================================================================
    # Step 5: Walk-Forward Analysis
    # =========================================================================
    print("\n" + "-"*60)
    print("[STEP 5] Walk-Forward Analysis")
    print("-"*60)
    
    wf_backtester = WalkForwardBacktester(
        in_sample_size=IN_SAMPLE_SIZE,
        out_sample_size=OUT_SAMPLE_SIZE,
        strategy_params={
            'entry_threshold': ENTRY_THRESHOLD,
            'exit_threshold': EXIT_THRESHOLD,
            'transaction_cost': TRANSACTION_COST
        },
        optimizer_params={
            'n_calls': 50,
            'n_random_starts': 10
        }
    )
    
    # Compare methods
    returns_dict = wf_backtester.compare_methods(prices, verbose=True)
    
    # =========================================================================
    # Step 6: Generate Visualizations
    # =========================================================================
    print("\n" + "-"*60)
    print("[STEP 6] Generating Visualizations")
    print("-"*60)
    
    # Create output directory
    Path("results/plots").mkdir(parents=True, exist_ok=True)
    
    # Equity curves
    print("  Plotting equity curves...")
    plot_equity_curves(
        returns_dict,
        title="Strategy Comparison: Bayesian Optimization vs Johansen",
        save_path="results/plots/equity_curves.png"
    )
    
    # Drawdowns
    print("  Plotting drawdowns...")
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    for ax, (name, returns) in zip(axes, returns_dict.items()):
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max * 100
        
        ax.fill_between(drawdown.index, drawdown.values, 0, alpha=0.5, color='red')
        ax.plot(drawdown.index, drawdown.values, color='darkred', linewidth=1)
        ax.set_title(f'{name.title()} Drawdown')
        ax.set_ylabel('Drawdown (%)')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("results/plots/drawdowns.png", dpi=150)
    plt.close()
    
    # Rolling Sharpe
    print("  Plotting rolling Sharpe ratios...")
    plot_rolling_sharpe(
        returns_dict,
        window=63,
        title="Rolling Sharpe Ratio Comparison",
        save_path="results/plots/rolling_sharpe.png"
    )
    
    # Optimization convergence
    print("  Plotting optimization convergence...")
    plot_optimization_convergence(
        summary['convergence_history'],
        title="Bayesian Optimization Convergence (In-Sample)",
        save_path="results/plots/convergence.png"
    )
    
    plt.close('all')
    
    # =========================================================================
    # Step 7: Generate Report
    # =========================================================================
    print("\n" + "-"*60)
    print("[STEP 7] Generating Report")
    print("-"*60)
    
    report = generate_report(
        returns_dict['bayesian'],
        returns_dict['johansen'],
        output_dir="results/reports"
    )
    print(report)
    
    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "="*60)
    print(" COMPLETE!")
    print("="*60)
    print("\nOutputs saved to:")
    print("  - results/plots/equity_curves.png")
    print("  - results/plots/drawdowns.png")
    print("  - results/plots/rolling_sharpe.png")
    print("  - results/plots/convergence.png")
    print("  - results/reports/comparison_report.txt")


if __name__ == "__main__":
    main()
