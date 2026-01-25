"""
Tests for Cointegration Module
"""
import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cointegration import JohansenCointegration


class TestJohansenCointegration:
    """Test suite for JohansenCointegration class"""
    
    @pytest.fixture
    def sample_prices(self):
        """Create sample cointegrated price data"""
        np.random.seed(42)
        n = 500
        dates = pd.date_range(start='2020-01-01', periods=n, freq='D')
        
        # Create cointegrated series: Y1 = 2*Y2 + noise
        y2 = np.cumsum(np.random.randn(n)) + 100
        y1 = 2 * y2 + np.random.randn(n) * 0.5 + 50
        y3 = 0.5 * y2 + np.random.randn(n) * 0.5 + 30
        
        return pd.DataFrame({
            'Asset1': y1,
            'Asset2': y2,
            'Asset3': y3
        }, index=dates)
    
    @pytest.fixture
    def random_walk_prices(self):
        """Create non-cointegrated random walk data"""
        np.random.seed(123)
        n = 500
        dates = pd.date_range(start='2020-01-01', periods=n, freq='D')
        
        return pd.DataFrame({
            'Asset1': np.cumsum(np.random.randn(n)) + 100,
            'Asset2': np.cumsum(np.random.randn(n)) + 100,
            'Asset3': np.cumsum(np.random.randn(n)) + 100
        }, index=dates)
    
    def test_initialization(self):
        """Test JohansenCointegration initialization"""
        johansen = JohansenCointegration()
        assert johansen.det_order == 0
        assert johansen.k_ar_diff == 1
        assert johansen.weights is None
        
    def test_initialization_custom_params(self):
        """Test initialization with custom parameters"""
        johansen = JohansenCointegration(det_order=1, k_ar_diff=2)
        assert johansen.det_order == 1
        assert johansen.k_ar_diff == 2
        
    def test_fit(self, sample_prices):
        """Test fit method"""
        johansen = JohansenCointegration()
        result = johansen.fit(sample_prices)
        
        assert result is johansen  # Should return self
        assert johansen.weights is not None
        assert len(johansen.weights) == 3
        assert johansen.eigenvalues is not None
        
    def test_get_weights(self, sample_prices):
        """Test get_weights method"""
        johansen = JohansenCointegration()
        johansen.fit(sample_prices)
        
        weights = johansen.get_weights()
        assert len(weights) == 3
        # Normalized weights should sum to ~1 in absolute terms
        assert abs(np.sum(np.abs(weights)) - 1.0) < 0.01
        
    def test_get_weights_unnormalized(self, sample_prices):
        """Test get_weights without normalization"""
        johansen = JohansenCointegration()
        johansen.fit(sample_prices)
        
        weights_norm = johansen.get_weights(normalize=True)
        weights_unnorm = johansen.get_weights(normalize=False)
        
        # Both should have same direction
        assert np.sign(weights_norm[0]) == np.sign(weights_unnorm[0])
        
    def test_get_weights_before_fit(self):
        """Test get_weights raises error before fit"""
        johansen = JohansenCointegration()
        with pytest.raises(ValueError, match="Must call fit"):
            johansen.get_weights()
            
    def test_get_spread(self, sample_prices):
        """Test get_spread method"""
        johansen = JohansenCointegration()
        johansen.fit(sample_prices)
        
        spread = johansen.get_spread(sample_prices)
        
        assert isinstance(spread, pd.Series)
        assert len(spread) == len(sample_prices)
        assert spread.name == 'spread'
        
    def test_test_cointegration_positive(self, sample_prices):
        """Test cointegration detection on cointegrated data"""
        johansen = JohansenCointegration()
        johansen.fit(sample_prices)
        
        is_coint, n_coint = johansen.test_cointegration(significance=0.05)
        
        assert isinstance(is_coint, bool)
        assert isinstance(n_coint, int)
        # Cointegrated data should be detected
        assert is_coint is True
        assert n_coint >= 1
        
    def test_get_half_life(self, sample_prices):
        """Test half-life calculation"""
        johansen = JohansenCointegration()
        johansen.fit(sample_prices)
        
        spread = johansen.get_spread(sample_prices)
        half_life = johansen.get_half_life(spread)
        
        assert isinstance(half_life, float)
        # Half-life should be positive for mean-reverting series
        assert half_life > 0
        
    def test_get_test_statistics(self, sample_prices):
        """Test getting detailed statistics"""
        johansen = JohansenCointegration()
        johansen.fit(sample_prices)
        
        stats = johansen.get_test_statistics()
        
        assert isinstance(stats, pd.DataFrame)
        assert 'Trace Statistic' in stats.columns
        assert 'Eigenvalue' in stats.columns
        
    def test_summary(self, sample_prices):
        """Test summary method"""
        johansen = JohansenCointegration()
        johansen.fit(sample_prices)
        
        summary = johansen.summary()
        
        assert isinstance(summary, str)
        assert 'Cointegrated' in summary
        assert 'Weights' in summary


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
