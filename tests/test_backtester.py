"""
Tests for Backtester Module
"""
import pytest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.backtester import Backtester, WalkForwardBacktester, BacktestResult
from src.trading_strategy import SpreadTradingStrategy
from src.metrics import PerformanceMetrics


class TestBacktester:
    """Test suite for Backtester class"""
    
    @pytest.fixture
    def sample_prices(self):
        """Create sample price data"""
        np.random.seed(42)
        n = 300
        dates = pd.date_range(start='2020-01-01', periods=n, freq='D')
        
        y2 = np.cumsum(np.random.randn(n) * 0.5) + 100
        y1 = 1.5 * y2 + np.random.randn(n) * 2 + 50
        y3 = 0.8 * y2 + np.random.randn(n) * 2 + 30
        
        return pd.DataFrame({
            'Asset1': y1,
            'Asset2': y2,
            'Asset3': y3
        }, index=dates)
    
    @pytest.fixture
    def strategy(self):
        """Create trading strategy"""
        return SpreadTradingStrategy(
            entry_threshold=2.0,
            exit_threshold=0.5,
            transaction_cost=0.001
        )
    
    def test_initialization(self, strategy):
        """Test Backtester initialization"""
        backtester = Backtester(strategy)
        
        assert backtester.strategy is strategy
        assert backtester.initial_capital == 100000.0
        
    def test_initialization_custom_capital(self, strategy):
        """Test initialization with custom capital"""
        backtester = Backtester(strategy, initial_capital=50000.0)
        
        assert backtester.initial_capital == 50000.0
        
    def test_run(self, sample_prices, strategy):
        """Test backtest run"""
        backtester = Backtester(strategy)
        weights = np.array([0.5, -0.3, 0.2])
        
        result = backtester.run(sample_prices, weights)
        
        assert isinstance(result, BacktestResult)
        assert isinstance(result.returns, pd.Series)
        assert isinstance(result.cumulative_returns, pd.Series)
        assert isinstance(result.positions, pd.Series)
        assert isinstance(result.metrics, dict)
        
    def test_run_returns_structure(self, sample_prices, strategy):
        """Test backtest returns structure"""
        backtester = Backtester(strategy)
        weights = np.array([0.4, -0.4, 0.2])
        
        result = backtester.run(sample_prices, weights)
        
        # Check returns
        assert len(result.returns) == len(sample_prices)
        
        # Check metrics
        assert 'sharpe_ratio' in result.metrics
        assert 'max_drawdown' in result.metrics
        assert 'total_return' in result.metrics
        
    def test_run_different_weights(self, sample_prices, strategy):
        """Test that different weights produce different results"""
        backtester = Backtester(strategy)
        
        weights1 = np.array([0.5, -0.3, 0.2])
        weights2 = np.array([-0.5, 0.3, 0.2])
        
        result1 = backtester.run(sample_prices, weights1)
        result2 = backtester.run(sample_prices, weights2)
        
        # Results should be different
        assert result1.metrics['total_return'] != result2.metrics['total_return']


class TestWalkForwardBacktester:
    """Test suite for WalkForwardBacktester"""
    
    @pytest.fixture
    def sample_prices(self):
        """Create longer sample price data for walk-forward"""
        np.random.seed(42)
        n = 600
        dates = pd.date_range(start='2020-01-01', periods=n, freq='D')
        
        y2 = np.cumsum(np.random.randn(n) * 0.5) + 100
        y1 = 1.5 * y2 + np.random.randn(n) * 2 + 50
        
        return pd.DataFrame({
            'Asset1': y1,
            'Asset2': y2
        }, index=dates)
    
    def test_initialization(self):
        """Test WalkForwardBacktester initialization"""
        wf = WalkForwardBacktester(
            in_sample_size=252,
            out_sample_size=63
        )
        
        assert wf.in_sample_size == 252
        assert wf.out_sample_size == 63
        
    def test_initialization_with_params(self):
        """Test initialization with strategy params"""
        wf = WalkForwardBacktester(
            in_sample_size=200,
            out_sample_size=50,
            strategy_params={'entry_threshold': 1.5}
        )
        
        assert wf.strategy_params['entry_threshold'] == 1.5
        
    def test_run_johansen(self, sample_prices):
        """Test walk-forward with Johansen method"""
        wf = WalkForwardBacktester(
            in_sample_size=200,
            out_sample_size=50,
            strategy_params={
                'entry_threshold': 2.0,
                'exit_threshold': 0.5
            }
        )
        
        results, combined_returns = wf.run(
            sample_prices, 
            use_bayesian=False,
            verbose=False
        )
        
        assert len(results) > 0
        assert isinstance(combined_returns, pd.Series)
        
    def test_run_bayesian(self, sample_prices):
        """Test walk-forward with Bayesian optimization"""
        wf = WalkForwardBacktester(
            in_sample_size=150,
            out_sample_size=50,
            strategy_params={
                'entry_threshold': 2.0,
                'exit_threshold': 0.5
            },
            optimizer_params={
                'n_calls': 10,
                'n_random_starts': 5
            }
        )
        
        results, combined_returns = wf.run(
            sample_prices, 
            use_bayesian=True,
            verbose=False
        )
        
        assert len(results) > 0
        assert isinstance(combined_returns, pd.Series)


class TestPerformanceMetrics:
    """Test suite for PerformanceMetrics"""
    
    @pytest.fixture
    def sample_returns(self):
        """Create sample returns"""
        np.random.seed(42)
        returns = pd.Series(np.random.randn(252) * 0.01)
        return returns
    
    def test_sharpe_ratio(self, sample_returns):
        """Test Sharpe ratio calculation"""
        metrics = PerformanceMetrics()
        sharpe = metrics.sharpe_ratio(sample_returns)
        
        assert isinstance(sharpe, float)
        
    def test_sortino_ratio(self, sample_returns):
        """Test Sortino ratio calculation"""
        metrics = PerformanceMetrics()
        sortino = metrics.sortino_ratio(sample_returns)
        
        assert isinstance(sortino, float)
        
    def test_max_drawdown(self, sample_returns):
        """Test max drawdown calculation"""
        metrics = PerformanceMetrics()
        dd = metrics.max_drawdown(sample_returns)
        
        assert isinstance(dd, float)
        assert dd <= 0  # Drawdown should be negative
        
    def test_calculate_all(self, sample_returns):
        """Test calculating all metrics"""
        metrics = PerformanceMetrics()
        all_metrics = metrics.calculate_all(sample_returns)
        
        expected_keys = [
            'sharpe_ratio', 'sortino_ratio', 'max_drawdown',
            'calmar_ratio', 'profit_factor', 'win_rate',
            'total_return', 'annualized_return', 'annualized_volatility'
        ]
        
        for key in expected_keys:
            assert key in all_metrics
            
    def test_empty_returns(self):
        """Test handling of empty returns"""
        metrics = PerformanceMetrics()
        empty_returns = pd.Series([])
        
        assert metrics.sharpe_ratio(empty_returns) == 0.0
        assert metrics.total_return(empty_returns) == 0.0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
