"""
Basket Trading with Bayesian Optimization
A Python package for optimizing cointegrating weights using Bayesian Optimization
"""

from .data_loader import DataLoader
from .cointegration import JohansenCointegration
from .bayesian_optimizer import BayesianWeightOptimizer, MultiObjectiveBayesianOptimizer
from .trading_strategy import SpreadTradingStrategy, PositionType, Trade
from .backtester import Backtester, WalkForwardBacktester, BacktestResult
from .metrics import PerformanceMetrics

__version__ = '1.0.0'
__all__ = [
    'DataLoader',
    'JohansenCointegration',
    'BayesianWeightOptimizer',
    'MultiObjectiveBayesianOptimizer',
    'SpreadTradingStrategy',
    'PositionType',
    'Trade',
    'Backtester',
    'WalkForwardBacktester',
    'BacktestResult',
    'PerformanceMetrics'
]
