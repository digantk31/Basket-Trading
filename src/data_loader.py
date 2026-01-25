"""
Data Loading and Preprocessing Module
Handles data fetching from Yahoo Finance and preprocessing for basket trading
"""
import yfinance as yf
import pandas as pd
import numpy as np
from typing import List, Tuple, Optional
from datetime import datetime


class DataLoader:
    """Handles data fetching and preprocessing for basket trading"""
    
    def __init__(self, tickers: List[str], start_date: str, end_date: str):
        """
        Initialize DataLoader
        
        Args:
            tickers: List of asset tickers (e.g., ['SPY', 'QQQ', 'IWM'])
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
        """
        self.tickers = tickers
        self.start_date = start_date
        self.end_date = end_date
        self.prices: Optional[pd.DataFrame] = None
        self.returns: Optional[pd.DataFrame] = None
        
    def fetch_data(self) -> pd.DataFrame:
        """
        Fetch adjusted close prices from Yahoo Finance
        
        Returns:
            DataFrame with adjusted close prices
        """
        print(f"Fetching data for {self.tickers}...")
        data = yf.download(
            self.tickers, 
            start=self.start_date, 
            end=self.end_date,
            auto_adjust=True,
            progress=False
        )['Close']
        
        # Handle single ticker case
        if len(self.tickers) == 1:
            data = data.to_frame(name=self.tickers[0])
            
        self.prices = data.dropna()
        print(f"Loaded {len(self.prices)} days of data")
        return self.prices
    
    def calculate_returns(self, log_returns: bool = True) -> pd.DataFrame:
        """
        Calculate returns from prices
        
        Args:
            log_returns: If True, calculate log returns; otherwise simple returns
            
        Returns:
            DataFrame with returns
        """
        if self.prices is None:
            self.fetch_data()
            
        if log_returns:
            self.returns = np.log(self.prices / self.prices.shift(1)).dropna()
        else:
            self.returns = self.prices.pct_change().dropna()
            
        return self.returns
    
    def get_train_test_split(self, train_ratio: float = 0.7) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split data into training and testing sets
        
        Args:
            train_ratio: Fraction of data to use for training
            
        Returns:
            Tuple of (train_data, test_data) DataFrames
        """
        if self.prices is None:
            self.fetch_data()
            
        split_idx = int(len(self.prices) * train_ratio)
        train_data = self.prices.iloc[:split_idx]
        test_data = self.prices.iloc[split_idx:]
        
        return train_data, test_data
    
    def get_rolling_windows(
        self, 
        window_size: int, 
        step_size: int
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """
        Generate rolling train/test windows for walk-forward analysis
        
        Args:
            window_size: Size of training window (in days)
            step_size: Size of test/step window (in days)
            
        Returns:
            List of (train_df, test_df) tuples
        """
        if self.prices is None:
            self.fetch_data()
            
        windows = []
        n = len(self.prices)
        
        for start in range(0, n - window_size - step_size + 1, step_size):
            train_end = start + window_size
            test_end = min(train_end + step_size, n)
            
            train = self.prices.iloc[start:train_end]
            test = self.prices.iloc[train_end:test_end]
            
            windows.append((train, test))
            
        return windows
    
    def normalize_prices(self, prices: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Normalize prices to start at 100
        
        Args:
            prices: Price DataFrame (uses self.prices if None)
            
        Returns:
            Normalized price DataFrame
        """
        if prices is None:
            prices = self.prices
        if prices is None:
            raise ValueError("No prices available. Call fetch_data() first.")
            
        return prices / prices.iloc[0] * 100
    
    def get_correlation_matrix(self) -> pd.DataFrame:
        """
        Get correlation matrix of returns
        
        Returns:
            Correlation matrix DataFrame
        """
        if self.returns is None:
            self.calculate_returns()
        return self.returns.corr()
    
    def summary(self) -> pd.DataFrame:
        """
        Get summary statistics of price data
        
        Returns:
            DataFrame with summary statistics
        """
        if self.prices is None:
            self.fetch_data()
            
        stats = {
            'Start Date': self.prices.index[0],
            'End Date': self.prices.index[-1],
            'Trading Days': len(self.prices),
            'Assets': len(self.tickers)
        }
        
        for ticker in self.tickers:
            stats[f'{ticker} Start'] = self.prices[ticker].iloc[0]
            stats[f'{ticker} End'] = self.prices[ticker].iloc[-1]
            stats[f'{ticker} Return'] = (self.prices[ticker].iloc[-1] / self.prices[ticker].iloc[0] - 1) * 100
            
        return pd.Series(stats)
