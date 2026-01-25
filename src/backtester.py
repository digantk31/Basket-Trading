"""
Backtesting Framework Module
Provides backtesting engine and walk-forward analysis
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from .trading_strategy import SpreadTradingStrategy
from .cointegration import JohansenCointegration
from .bayesian_optimizer import BayesianWeightOptimizer
from .metrics import PerformanceMetrics


@dataclass
class BacktestResult:
    """Container for backtest results"""
    returns: pd.Series
    cumulative_returns: pd.Series
    positions: pd.Series
    metrics: Dict[str, float]
    trades: int
    weights: np.ndarray


class Backtester:
    """
    Backtesting engine for spread trading strategies
    """
    
    def __init__(
        self,
        strategy: SpreadTradingStrategy,
        initial_capital: float = 100000.0
    ):
        """
        Initialize backtester
        
        Args:
            strategy: Trading strategy instance
            initial_capital: Starting capital
        """
        self.strategy = strategy
        self.initial_capital = initial_capital
        self.metrics_calculator = PerformanceMetrics()
        
    def run(
        self, 
        prices: pd.DataFrame, 
        weights: np.ndarray
    ) -> BacktestResult:
        """
        Run backtest with given weights
        
        Args:
            prices: Price DataFrame (columns = assets)
            weights: Cointegrating weights
            
        Returns:
            BacktestResult with performance data
        """
        # Normalize weights
        normalized_weights = weights / np.sum(np.abs(weights))
        
        # Calculate spread
        spread = pd.Series(
            prices.values @ normalized_weights, 
            index=prices.index,
            name='spread'
        )
        
        # Generate signals
        signals = self.strategy.generate_signals(spread)
        
        # Calculate returns
        returns = self.strategy.calculate_returns(signals)
        cumulative_returns = (1 + returns).cumprod()
        
        # Calculate metrics
        metrics = self.metrics_calculator.calculate_all(returns)
        
        # Count trades (each entry-exit pair)
        trades = int(signals['signal'].abs().sum() // 2)
        
        return BacktestResult(
            returns=returns,
            cumulative_returns=cumulative_returns,
            positions=signals['position'],
            metrics=metrics,
            trades=trades,
            weights=normalized_weights
        )


class WalkForwardBacktester:
    """
    Walk-forward backtesting with rolling optimization
    
    This approach:
    1. Optimizes weights on in-sample data
    2. Tests on out-of-sample data
    3. Rolls forward and repeats
    """
    
    def __init__(
        self,
        in_sample_size: int = 252,
        out_sample_size: int = 63,
        strategy_params: Optional[Dict] = None,
        optimizer_params: Optional[Dict] = None
    ):
        """
        Initialize walk-forward backtester
        
        Args:
            in_sample_size: Number of days for in-sample optimization
            out_sample_size: Number of days for out-of-sample testing
            strategy_params: Parameters for trading strategy
            optimizer_params: Parameters for Bayesian optimizer
        """
        self.in_sample_size = in_sample_size
        self.out_sample_size = out_sample_size
        self.strategy_params = strategy_params or {}
        self.optimizer_params = optimizer_params or {}
        
    def run(
        self, 
        prices: pd.DataFrame,
        use_bayesian: bool = True,
        verbose: bool = True
    ) -> Tuple[List[BacktestResult], pd.Series]:
        """
        Run walk-forward backtest
        
        Args:
            prices: Full price DataFrame
            use_bayesian: Use Bayesian optimization (True) or Johansen (False)
            verbose: Print progress
            
        Returns:
            Tuple of (list of BacktestResults per window, combined returns series)
        """
        n_assets = prices.shape[1]
        results = []
        all_returns = []
        
        window_start = 0
        window_num = 0
        
        total_windows = (len(prices) - self.in_sample_size - self.out_sample_size) // self.out_sample_size + 1
        
        if verbose:
            method = "Bayesian Optimization" if use_bayesian else "Johansen"
            print(f"\nStarting Walk-Forward Backtest with {method}")
            print(f"In-sample: {self.in_sample_size} days, Out-sample: {self.out_sample_size} days")
            print(f"Total windows: ~{total_windows}")
        
        while window_start + self.in_sample_size + self.out_sample_size <= len(prices):
            # Split data
            in_sample_end = window_start + self.in_sample_size
            out_sample_end = in_sample_end + self.out_sample_size
            
            train_data = prices.iloc[window_start:in_sample_end]
            test_data = prices.iloc[in_sample_end:out_sample_end]
            
            if verbose:
                print(f"\n[Window {window_num + 1}] Train: {train_data.index[0].strftime('%Y-%m-%d')} to {train_data.index[-1].strftime('%Y-%m-%d')}")
                print(f"            Test:  {test_data.index[0].strftime('%Y-%m-%d')} to {test_data.index[-1].strftime('%Y-%m-%d')}")
            
            # Get weights
            if use_bayesian:
                optimizer = BayesianWeightOptimizer(
                    n_assets=n_assets,
                    **self.optimizer_params
                )
                weights = optimizer.optimize(
                    train_data,
                    entry_threshold=self.strategy_params.get('entry_threshold', 2.0),
                    exit_threshold=self.strategy_params.get('exit_threshold', 0.5),
                    transaction_cost=self.strategy_params.get('transaction_cost', 0.001),
                    verbose=False
                )
            else:
                johansen = JohansenCointegration()
                johansen.fit(train_data)
                weights = johansen.get_weights()
            
            # Backtest on out-of-sample
            strategy = SpreadTradingStrategy(**self.strategy_params)
            backtester = Backtester(strategy)
            result = backtester.run(test_data, weights)
            
            results.append(result)
            all_returns.append(result.returns)
            
            if verbose:
                print(f"            Weights: [{', '.join([f'{w:.3f}' for w in weights])}]")
                print(f"            Sharpe: {result.metrics['sharpe_ratio']:.3f}, Return: {result.metrics['total_return']*100:.2f}%")
            
            window_start += self.out_sample_size
            window_num += 1
        
        # Combine all returns
        combined_returns = pd.concat(all_returns)
        
        if verbose:
            metrics = PerformanceMetrics()
            final_metrics = metrics.calculate_all(combined_returns)
            print(f"\n{'='*50}")
            print(f"Walk-Forward Summary")
            print(f"{'='*50}")
            print(f"Total Windows: {len(results)}")
            print(f"Combined Sharpe Ratio: {final_metrics['sharpe_ratio']:.3f}")
            print(f"Combined Total Return: {final_metrics['total_return']*100:.2f}%")
            print(f"Combined Max Drawdown: {final_metrics['max_drawdown']*100:.2f}%")
        
        return results, combined_returns
    
    def compare_methods(
        self, 
        prices: pd.DataFrame,
        verbose: bool = True
    ) -> Dict[str, pd.Series]:
        """
        Compare Bayesian Optimization vs Johansen baseline
        
        Args:
            prices: Full price DataFrame
            verbose: Print progress
            
        Returns:
            Dictionary with returns for each method
        """
        if verbose:
            print("\n" + "="*60)
            print(" COMPARING BAYESIAN OPTIMIZATION VS JOHANSEN BASELINE")
            print("="*60)
        
        # Run BO
        print("\n>>> Running Bayesian Optimization...")
        bo_results, bo_returns = self.run(prices, use_bayesian=True, verbose=verbose)
        
        # Run Johansen
        print("\n>>> Running Johansen Baseline...")
        johansen_results, johansen_returns = self.run(prices, use_bayesian=False, verbose=verbose)
        
        # Final comparison
        metrics = PerformanceMetrics()
        bo_metrics = metrics.calculate_all(bo_returns)
        johansen_metrics = metrics.calculate_all(johansen_returns)
        
        if verbose:
            print("\n" + "="*60)
            print(" FINAL COMPARISON")
            print("="*60)
            print(f"\n{'Metric':<25} {'Bayesian Opt':>15} {'Johansen':>15}")
            print("-"*55)
            print(f"{'Sharpe Ratio':<25} {bo_metrics['sharpe_ratio']:>15.3f} {johansen_metrics['sharpe_ratio']:>15.3f}")
            print(f"{'Total Return':<25} {bo_metrics['total_return']*100:>14.2f}% {johansen_metrics['total_return']*100:>14.2f}%")
            print(f"{'Max Drawdown':<25} {bo_metrics['max_drawdown']*100:>14.2f}% {johansen_metrics['max_drawdown']*100:>14.2f}%")
            print(f"{'Calmar Ratio':<25} {bo_metrics['calmar_ratio']:>15.3f} {johansen_metrics['calmar_ratio']:>15.3f}")
            print(f"{'Win Rate':<25} {bo_metrics['win_rate']*100:>14.2f}% {johansen_metrics['win_rate']*100:>14.2f}%")
            print("-"*55)
            
            improvement = bo_metrics['sharpe_ratio'] - johansen_metrics['sharpe_ratio']
            print(f"\nSharpe Ratio Improvement: {improvement:+.3f}")
        
        return {
            'bayesian': bo_returns,
            'johansen': johansen_returns
        }
