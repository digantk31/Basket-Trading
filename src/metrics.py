"""
Performance Metrics Module
Calculates various trading performance metrics
"""
import numpy as np
import pandas as pd
from typing import Dict


class PerformanceMetrics:
    """
    Calculate various trading performance metrics
    """
    
    def __init__(self, risk_free_rate: float = 0.02, periods_per_year: int = 252):
        """
        Initialize metrics calculator
        
        Args:
            risk_free_rate: Annual risk-free rate (default 2%)
            periods_per_year: Number of trading periods per year (252 for daily)
        """
        self.risk_free_rate = risk_free_rate
        self.periods_per_year = periods_per_year
        
    def sharpe_ratio(self, returns: pd.Series) -> float:
        """
        Calculate annualized Sharpe ratio
        
        Args:
            returns: Series of periodic returns
            
        Returns:
            Annualized Sharpe ratio
        """
        if len(returns) == 0 or returns.std() == 0:
            return 0.0
        excess_returns = returns - self.risk_free_rate / self.periods_per_year
        return float(excess_returns.mean() / returns.std() * np.sqrt(self.periods_per_year))
    
    def sortino_ratio(self, returns: pd.Series) -> float:
        """
        Calculate annualized Sortino ratio (downside risk-adjusted)
        
        Args:
            returns: Series of periodic returns
            
        Returns:
            Annualized Sortino ratio
        """
        if len(returns) == 0:
            return 0.0
        excess_returns = returns - self.risk_free_rate / self.periods_per_year
        downside_returns = returns[returns < 0]
        
        if len(downside_returns) == 0 or downside_returns.std() == 0:
            return np.inf if excess_returns.mean() > 0 else 0.0
            
        return float(excess_returns.mean() / downside_returns.std() * np.sqrt(self.periods_per_year))
    
    def max_drawdown(self, returns: pd.Series) -> float:
        """
        Calculate maximum drawdown
        
        Args:
            returns: Series of periodic returns
            
        Returns:
            Maximum drawdown (negative value)
        """
        if len(returns) == 0:
            return 0.0
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max
        return float(drawdown.min())
    
    def calmar_ratio(self, returns: pd.Series) -> float:
        """
        Calculate Calmar ratio (annualized return / max drawdown)
        
        Args:
            returns: Series of periodic returns
            
        Returns:
            Calmar ratio
        """
        annual_return = self.annualized_return(returns)
        max_dd = abs(self.max_drawdown(returns))
        
        if max_dd == 0:
            return np.inf if annual_return > 0 else 0.0
        return float(annual_return / max_dd)
    
    def profit_factor(self, returns: pd.Series) -> float:
        """
        Calculate profit factor (gross profits / gross losses)
        
        Args:
            returns: Series of periodic returns
            
        Returns:
            Profit factor
        """
        gross_profits = returns[returns > 0].sum()
        gross_losses = abs(returns[returns < 0].sum())
        
        if gross_losses == 0:
            return np.inf if gross_profits > 0 else 0.0
        return float(gross_profits / gross_losses)
    
    def win_rate(self, returns: pd.Series) -> float:
        """
        Calculate win rate (fraction of positive returns)
        
        Args:
            returns: Series of periodic returns
            
        Returns:
            Win rate (0 to 1)
        """
        if len(returns) == 0:
            return 0.0
        return float((returns > 0).sum() / len(returns))
    
    def total_return(self, returns: pd.Series) -> float:
        """
        Calculate total cumulative return
        
        Args:
            returns: Series of periodic returns
            
        Returns:
            Total return
        """
        if len(returns) == 0:
            return 0.0
        return float((1 + returns).prod() - 1)
    
    def annualized_return(self, returns: pd.Series) -> float:
        """
        Calculate annualized return
        
        Args:
            returns: Series of periodic returns
            
        Returns:
            Annualized return
        """
        total_ret = self.total_return(returns)
        n_years = len(returns) / self.periods_per_year
        
        if n_years == 0:
            return 0.0
        return float((1 + total_ret) ** (1 / n_years) - 1)
    
    def annualized_volatility(self, returns: pd.Series) -> float:
        """
        Calculate annualized volatility
        
        Args:
            returns: Series of periodic returns
            
        Returns:
            Annualized volatility
        """
        if len(returns) == 0:
            return 0.0
        return float(returns.std() * np.sqrt(self.periods_per_year))
    
    def information_ratio(self, returns: pd.Series, benchmark_returns: pd.Series) -> float:
        """
        Calculate Information Ratio vs benchmark
        
        Args:
            returns: Strategy returns
            benchmark_returns: Benchmark returns
            
        Returns:
            Information ratio
        """
        if len(returns) == 0:
            return 0.0
        active_returns = returns - benchmark_returns
        
        if active_returns.std() == 0:
            return np.inf if active_returns.mean() > 0 else 0.0
            
        return float(active_returns.mean() / active_returns.std() * np.sqrt(self.periods_per_year))
    
    def calculate_all(self, returns: pd.Series) -> Dict[str, float]:
        """
        Calculate all metrics
        
        Args:
            returns: Series of periodic returns
            
        Returns:
            Dictionary with all metrics
        """
        return {
            'sharpe_ratio': self.sharpe_ratio(returns),
            'sortino_ratio': self.sortino_ratio(returns),
            'max_drawdown': self.max_drawdown(returns),
            'calmar_ratio': self.calmar_ratio(returns),
            'profit_factor': self.profit_factor(returns),
            'win_rate': self.win_rate(returns),
            'total_return': self.total_return(returns),
            'annualized_return': self.annualized_return(returns),
            'annualized_volatility': self.annualized_volatility(returns)
        }
    
    def print_summary(self, returns: pd.Series, name: str = "Strategy") -> None:
        """
        Print formatted summary of all metrics
        
        Args:
            returns: Series of periodic returns
            name: Name of the strategy
        """
        metrics = self.calculate_all(returns)
        
        print(f"\n{'='*50}")
        print(f" {name} Performance Summary")
        print(f"{'='*50}")
        print(f" Sharpe Ratio:        {metrics['sharpe_ratio']:>10.3f}")
        print(f" Sortino Ratio:       {metrics['sortino_ratio']:>10.3f}")
        print(f" Calmar Ratio:        {metrics['calmar_ratio']:>10.3f}")
        print(f" Max Drawdown:        {metrics['max_drawdown']*100:>9.2f}%")
        print(f" Total Return:        {metrics['total_return']*100:>9.2f}%")
        print(f" Annualized Return:   {metrics['annualized_return']*100:>9.2f}%")
        print(f" Annualized Vol:      {metrics['annualized_volatility']*100:>9.2f}%")
        print(f" Win Rate:            {metrics['win_rate']*100:>9.2f}%")
        print(f" Profit Factor:       {metrics['profit_factor']:>10.3f}")
        print(f"{'='*50}")
