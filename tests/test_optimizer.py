"""
Tests for Bayesian Optimizer Module
"""
import pytest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.bayesian_optimizer import BayesianWeightOptimizer, MultiObjectiveBayesianOptimizer


class TestBayesianWeightOptimizer:
    """Test suite for BayesianWeightOptimizer class"""
    
    @pytest.fixture
    def sample_prices(self):
        """Create sample price data"""
        np.random.seed(42)
        n = 300
        dates = pd.date_range(start='2020-01-01', periods=n, freq='D')
        
        # Create somewhat cointegrated series
        y2 = np.cumsum(np.random.randn(n) * 0.5) + 100
        y1 = 1.5 * y2 + np.random.randn(n) * 2 + 50
        y3 = 0.8 * y2 + np.random.randn(n) * 2 + 30
        
        return pd.DataFrame({
            'Asset1': y1,
            'Asset2': y2,
            'Asset3': y3
        }, index=dates)
    
    def test_initialization(self):
        """Test BayesianWeightOptimizer initialization"""
        optimizer = BayesianWeightOptimizer(n_assets=3)
        
        assert optimizer.n_assets == 3
        assert optimizer.objective == 'sharpe'
        assert optimizer.n_calls == 100
        assert len(optimizer.space) == 3
        
    def test_initialization_custom_params(self):
        """Test initialization with custom parameters"""
        optimizer = BayesianWeightOptimizer(
            n_assets=5,
            objective='calmar',
            n_calls=50,
            n_random_starts=10
        )
        
        assert optimizer.n_assets == 5
        assert optimizer.objective == 'calmar'
        assert optimizer.n_calls == 50
        assert len(optimizer.space) == 5
        
    def test_normalize_weights(self):
        """Test weight normalization"""
        optimizer = BayesianWeightOptimizer(n_assets=3)
        
        weights = np.array([2.0, -1.0, 1.0])
        normalized = optimizer._normalize_weights(weights)
        
        assert abs(np.sum(np.abs(normalized)) - 1.0) < 0.01
        
    def test_normalize_weights_zero(self):
        """Test normalization with zero weights"""
        optimizer = BayesianWeightOptimizer(n_assets=3)
        
        weights = np.array([0.0, 0.0, 0.0])
        normalized = optimizer._normalize_weights(weights)
        
        # Should return equal weights
        assert len(normalized) == 3
        
    def test_calculate_spread(self, sample_prices):
        """Test spread calculation"""
        optimizer = BayesianWeightOptimizer(n_assets=3)
        
        weights = np.array([0.5, -0.3, 0.2])
        spread = optimizer._calculate_spread(sample_prices, weights)
        
        assert isinstance(spread, pd.Series)
        assert len(spread) == len(sample_prices)
        
    def test_optimize(self, sample_prices):
        """Test optimization (with reduced iterations for speed)"""
        optimizer = BayesianWeightOptimizer(
            n_assets=3,
            objective='sharpe',
            n_calls=15,  # Reduced for testing
            n_random_starts=5
        )
        
        weights = optimizer.optimize(
            sample_prices,
            entry_threshold=2.0,
            exit_threshold=0.5,
            verbose=False
        )
        
        assert weights is not None
        assert len(weights) == 3
        assert abs(np.sum(np.abs(weights)) - 1.0) < 0.01
        
    def test_get_optimization_summary(self, sample_prices):
        """Test getting optimization summary"""
        optimizer = BayesianWeightOptimizer(
            n_assets=3,
            n_calls=10,
            n_random_starts=5
        )
        
        optimizer.optimize(sample_prices, verbose=False)
        summary = optimizer.get_optimization_summary()
        
        assert 'optimal_weights' in summary
        assert 'best_score' in summary
        assert 'convergence_history' in summary
        
    def test_get_summary_before_optimize(self):
        """Test summary raises error before optimization"""
        optimizer = BayesianWeightOptimizer(n_assets=3)
        
        with pytest.raises(ValueError, match="Must call optimize"):
            optimizer.get_optimization_summary()


class TestMultiObjectiveBayesianOptimizer:
    """Test suite for MultiObjectiveBayesianOptimizer"""
    
    @pytest.fixture
    def sample_prices(self):
        """Create sample price data"""
        np.random.seed(42)
        n = 200
        dates = pd.date_range(start='2020-01-01', periods=n, freq='D')
        
        y2 = np.cumsum(np.random.randn(n) * 0.5) + 100
        y1 = 1.5 * y2 + np.random.randn(n) * 2 + 50
        
        return pd.DataFrame({
            'Asset1': y1,
            'Asset2': y2
        }, index=dates)
    
    def test_initialization(self):
        """Test multi-objective optimizer initialization"""
        optimizer = MultiObjectiveBayesianOptimizer(
            n_assets=2,
            objectives=['sharpe', 'calmar']
        )
        
        assert optimizer.objectives == ['sharpe', 'calmar']
        assert len(optimizer.objective_weights) == 2
        
    def test_custom_objective_weights(self):
        """Test custom objective weights"""
        optimizer = MultiObjectiveBayesianOptimizer(
            n_assets=2,
            objectives=['sharpe', 'calmar', 'sortino'],
            objective_weights=[0.5, 0.3, 0.2]
        )
        
        assert optimizer.objective_weights == [0.5, 0.3, 0.2]
        
    def test_optimize(self, sample_prices):
        """Test multi-objective optimization"""
        optimizer = MultiObjectiveBayesianOptimizer(
            n_assets=2,
            objectives=['sharpe', 'calmar'],
            n_calls=10,
            n_random_starts=5
        )
        
        weights = optimizer.optimize(sample_prices, verbose=False)
        
        assert weights is not None
        assert len(weights) == 2


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
