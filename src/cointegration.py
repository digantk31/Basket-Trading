"""
Cointegration Analysis Module - Johansen Test Implementation
Provides baseline cointegrating weights for comparison with Bayesian optimization
"""
import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from typing import Tuple, Optional
import warnings


class JohansenCointegration:
    """
    Implements Johansen cointegration test for multiple time series
    Used as baseline for comparison with Bayesian optimization
    """
    
    def __init__(self, det_order: int = 0, k_ar_diff: int = 1):
        """
        Initialize Johansen test
        
        Args:
            det_order: Deterministic term order 
                       (-1: no deterministic, 0: constant, 1: trend)
            k_ar_diff: Number of lagged differences in the VAR model
        """
        self.det_order = det_order
        self.k_ar_diff = k_ar_diff
        self.result = None
        self.weights: Optional[np.ndarray] = None
        self.eigenvalues: Optional[np.ndarray] = None
        
    def fit(self, prices: pd.DataFrame) -> 'JohansenCointegration':
        """
        Perform Johansen cointegration test
        
        Args:
            prices: DataFrame with price series (columns = assets)
            
        Returns:
            self with fitted results
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.result = coint_johansen(prices.values, self.det_order, self.k_ar_diff)
        
        self.eigenvalues = self.result.eig
        # Use first eigenvector (strongest cointegrating relationship)
        self.weights = self.result.evec[:, 0]
        
        # Normalize weights so they sum to 1 in absolute terms
        self.weights = self.weights / np.sum(np.abs(self.weights))
        
        return self
    
    def get_weights(self, normalize: bool = True) -> np.ndarray:
        """
        Get cointegrating weights
        
        Args:
            normalize: If True, normalize weights to sum to 1 (absolute)
            
        Returns:
            Array of cointegrating weights
        """
        if self.weights is None:
            raise ValueError("Must call fit() first")
            
        weights = self.weights.copy()
        if normalize:
            weights = weights / np.sum(np.abs(weights))
            
        return weights
    
    def get_spread(self, prices: pd.DataFrame) -> pd.Series:
        """
        Calculate spread (cointegrating relationship) using weights
        
        Args:
            prices: DataFrame with price series
            
        Returns:
            Series of spread values
        """
        if self.weights is None:
            raise ValueError("Must call fit() first")
            
        spread = prices.values @ self.weights
        return pd.Series(spread, index=prices.index, name='spread')
    
    def test_cointegration(self, significance: float = 0.05) -> Tuple[bool, int]:
        """
        Test for number of cointegrating relationships
        
        Args:
            significance: Significance level (0.01, 0.05, or 0.10)
            
        Returns:
            Tuple of (is_cointegrated, num_cointegrating_vectors)
        """
        if self.result is None:
            raise ValueError("Must call fit() first")
            
        # Map significance to column index in critical values table
        sig_map = {0.10: 0, 0.05: 1, 0.01: 2}
        sig_idx = sig_map.get(significance, 1)
        
        trace_stat = self.result.lr1
        critical_values = self.result.cvt[:, sig_idx]
        
        # Count cointegrating vectors
        num_coint = int(np.sum(trace_stat > critical_values))
        is_cointegrated = num_coint > 0
        
        return is_cointegrated, num_coint
    
    def get_half_life(self, spread: pd.Series) -> float:
        """
        Calculate mean reversion half-life using Ornstein-Uhlenbeck process
        
        The half-life indicates how quickly the spread reverts to its mean.
        Shorter half-life = faster mean reversion = better for trading.
        
        Args:
            spread: Spread time series
            
        Returns:
            Half-life in periods (days)
        """
        spread_lag = spread.shift(1).dropna()
        spread_diff = spread.diff().dropna()
        
        # Align series
        spread_lag = spread_lag.iloc[1:]
        spread_diff = spread_diff.iloc[1:]
        
        # OLS regression: delta_spread = theta * (spread_lag - mean) + epsilon
        spread_lag_mean = spread_lag - spread_lag.mean()
        
        # Calculate theta coefficient
        theta = np.sum(spread_diff * spread_lag_mean) / np.sum(spread_lag_mean ** 2)
        
        if theta >= 0:
            return np.inf  # No mean reversion
            
        half_life = -np.log(2) / theta
        return half_life
    
    def get_test_statistics(self) -> pd.DataFrame:
        """
        Get detailed test statistics
        
        Returns:
            DataFrame with trace and max eigenvalue statistics
        """
        if self.result is None:
            raise ValueError("Must call fit() first")
            
        n_vars = len(self.result.lr1)
        
        stats = pd.DataFrame({
            'Trace Statistic': self.result.lr1,
            'Critical Value (90%)': self.result.cvt[:, 0],
            'Critical Value (95%)': self.result.cvt[:, 1],
            'Critical Value (99%)': self.result.cvt[:, 2],
            'Max Eigen Statistic': self.result.lr2,
            'Eigenvalue': self.eigenvalues
        }, index=[f'r <= {i}' for i in range(n_vars)])
        
        return stats
    
    def summary(self) -> str:
        """
        Get summary of cointegration test results
        
        Returns:
            String summary of results
        """
        if self.result is None:
            raise ValueError("Must call fit() first")
            
        is_coint, n_coint = self.test_cointegration()
        
        summary_lines = [
            "=" * 50,
            "Johansen Cointegration Test Results",
            "=" * 50,
            f"Cointegrated: {is_coint}",
            f"Number of cointegrating vectors: {n_coint}",
            f"Eigenvalues: {self.eigenvalues}",
            f"Weights (normalized): {self.weights}",
            "=" * 50
        ]
        
        return "\n".join(summary_lines)
