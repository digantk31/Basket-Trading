"""
Bayesian Optimization Module for Cointegrating Weight Optimization
Uses Gaussian Process-based optimization to find weights that maximize trading performance
"""
import numpy as np
import pandas as pd
from skopt import gp_minimize
from skopt.space import Real
from typing import Callable, List, Tuple, Dict, Any, Optional


class BayesianWeightOptimizer:
    """
    Uses Bayesian Optimization to find optimal cointegrating weights
    that maximize trading performance metrics
    """
    
    def __init__(
        self, 
        n_assets: int,
        objective: str = 'sharpe',
        n_calls: int = 100,
        n_random_starts: int = 20,
        random_state: int = 42
    ):
        """
        Initialize Bayesian Optimizer
        
        Args:
            n_assets: Number of assets in the basket
            objective: Optimization objective ('sharpe', 'return_vol', 'sortino', 'calmar')
            n_calls: Total number of function evaluations
            n_random_starts: Number of random initial evaluations
            random_state: Random seed for reproducibility
        """
        self.n_assets = n_assets
        self.objective = objective
        self.n_calls = n_calls
        self.n_random_starts = n_random_starts
        self.random_state = random_state
        
        # Define search space for weights (-1 to 1 for long/short positions)
        self.space = [Real(-1.0, 1.0, name=f'w{i}') for i in range(n_assets)]
        
        self.result = None
        self.optimal_weights: Optional[np.ndarray] = None
        self.optimization_history: List[Dict] = []
        
    def _normalize_weights(self, weights: np.ndarray) -> np.ndarray:
        """Normalize weights to sum to 1 in absolute terms"""
        abs_sum = np.sum(np.abs(weights))
        if abs_sum == 0:
            return np.ones(len(weights)) / len(weights)
        return weights / abs_sum
    
    def _calculate_spread(self, prices: pd.DataFrame, weights: np.ndarray) -> pd.Series:
        """Calculate spread from prices and weights"""
        normalized_weights = self._normalize_weights(weights)
        spread = prices.values @ normalized_weights
        return pd.Series(spread, index=prices.index)
    
    def _calculate_objective(
        self, 
        spread: pd.Series, 
        entry_threshold: float,
        exit_threshold: float,
        transaction_cost: float = 0.001
    ) -> float:
        """
        Calculate objective function based on trading performance
        
        Args:
            spread: Spread time series
            entry_threshold: Z-score threshold for entry
            exit_threshold: Z-score threshold for exit
            transaction_cost: Transaction cost as fraction
            
        Returns:
            Negative of objective (for minimization)
        """
        # Standardize spread using rolling statistics
        lookback = min(20, len(spread) // 4)
        if lookback < 5:
            return 1e6  # Not enough data
            
        rolling_mean = spread.rolling(window=lookback, min_periods=lookback).mean()
        rolling_std = spread.rolling(window=lookback, min_periods=lookback).std()
        
        # Avoid division by zero
        rolling_std = rolling_std.replace(0, np.nan)
        z_score = (spread - rolling_mean) / rolling_std
        z_score = z_score.dropna()
        
        if len(z_score) < 10:
            return 1e6  # Not enough data
        
        # Generate trading signals
        position = 0
        positions = []
        returns_list = []
        
        spread_aligned = spread.loc[z_score.index]
        prev_spread = spread_aligned.iloc[0]
        
        for i in range(len(z_score)):
            z = z_score.iloc[i]
            
            # Entry signals
            if position == 0:
                if z > entry_threshold:
                    position = -1  # Short spread (expect reversion down)
                elif z < -entry_threshold:
                    position = 1   # Long spread (expect reversion up)
                    
            # Exit signals
            elif position == 1 and z > -exit_threshold:
                position = 0
            elif position == -1 and z < exit_threshold:
                position = 0
                
            positions.append(position)
            
            if i > 0:
                current_spread = spread_aligned.iloc[i]
                if abs(prev_spread) > 0:
                    spread_return = (current_spread - prev_spread) / abs(prev_spread)
                else:
                    spread_return = 0
                    
                strategy_return = positions[i-1] * spread_return
                
                # Apply transaction costs on position changes
                if positions[i] != positions[i-1]:
                    strategy_return -= transaction_cost
                    
                returns_list.append(strategy_return)
                
            prev_spread = spread_aligned.iloc[i]
        
        if len(returns_list) == 0:
            return 1e6
            
        returns = pd.Series(returns_list)
        
        # Handle edge cases
        if returns.std() == 0 or np.isnan(returns.std()):
            return 1e6
        
        # Calculate objective metric
        if self.objective == 'sharpe':
            metric = returns.mean() / returns.std() * np.sqrt(252)
        elif self.objective == 'return_vol':
            metric = returns.mean() / returns.std()
        elif self.objective == 'sortino':
            downside_returns = returns[returns < 0]
            if len(downside_returns) == 0 or downside_returns.std() == 0:
                metric = returns.mean() * np.sqrt(252) if returns.mean() > 0 else 0
            else:
                metric = returns.mean() / downside_returns.std() * np.sqrt(252)
        elif self.objective == 'calmar':
            cumulative = (1 + returns).cumprod()
            max_dd = (cumulative / cumulative.cummax() - 1).min()
            if max_dd == 0:
                metric = returns.sum() * 252 if returns.sum() > 0 else 0
            else:
                metric = (returns.mean() * 252) / abs(max_dd)
        else:
            metric = returns.mean() / returns.std() * np.sqrt(252)
        
        # Handle NaN
        if np.isnan(metric):
            return 1e6
            
        return -metric  # Negative because gp_minimize minimizes
    
    def optimize(
        self, 
        train_prices: pd.DataFrame,
        entry_threshold: float = 2.0,
        exit_threshold: float = 0.5,
        transaction_cost: float = 0.001,
        verbose: bool = True
    ) -> np.ndarray:
        """
        Run Bayesian Optimization to find optimal weights
        
        Args:
            train_prices: Training price data
            entry_threshold: Z-score threshold for entry
            exit_threshold: Z-score threshold for exit
            transaction_cost: Transaction cost as fraction
            verbose: Print optimization progress
            
        Returns:
            Optimal weights array (normalized)
        """
        self.optimization_history = []
        
        def objective_function(params):
            weights = np.array(params)
            spread = self._calculate_spread(train_prices, weights)
            score = self._calculate_objective(
                spread, entry_threshold, exit_threshold, transaction_cost
            )
            
            # Store history
            if score < 1e5:  # Only store valid results
                self.optimization_history.append({
                    'weights': weights.copy(),
                    'score': -score  # Store positive value
                })
            return score
        
        if verbose:
            print(f"Starting Bayesian Optimization with {self.n_calls} iterations...")
        
        # Run optimization
        self.result = gp_minimize(
            objective_function,
            self.space,
            n_calls=self.n_calls,
            n_random_starts=self.n_random_starts,
            random_state=self.random_state,
            verbose=verbose
        )
        
        self.optimal_weights = self._normalize_weights(np.array(self.result.x))
        
        if verbose:
            print(f"Optimization complete. Best {self.objective}: {-self.result.fun:.4f}")
            
        return self.optimal_weights
    
    def get_optimization_summary(self) -> Dict[str, Any]:
        """
        Get summary of optimization results
        
        Returns:
            Dictionary with optimization summary
        """
        if self.result is None:
            raise ValueError("Must call optimize() first")
            
        return {
            'optimal_weights': self.optimal_weights,
            'best_score': -self.result.fun,
            'n_iterations': len(self.optimization_history),
            'convergence_history': [h['score'] for h in self.optimization_history],
            'objective': self.objective
        }


class MultiObjectiveBayesianOptimizer(BayesianWeightOptimizer):
    """
    Multi-objective Bayesian Optimization for optimizing multiple criteria simultaneously
    Uses weighted sum approach to combine objectives
    """
    
    def __init__(
        self, 
        n_assets: int,
        objectives: List[str] = None,
        objective_weights: Optional[List[float]] = None,
        **kwargs
    ):
        """
        Initialize Multi-objective optimizer
        
        Args:
            n_assets: Number of assets
            objectives: List of objectives to optimize (e.g., ['sharpe', 'calmar'])
            objective_weights: Weights for combining objectives (default: equal weights)
            **kwargs: Additional arguments passed to parent class
        """
        super().__init__(n_assets, **kwargs)
        self.objectives = objectives or ['sharpe', 'calmar']
        self.objective_weights = objective_weights or [1.0/len(self.objectives)] * len(self.objectives)
        
    def _calculate_multi_objective(
        self, 
        spread: pd.Series, 
        entry_threshold: float,
        exit_threshold: float,
        transaction_cost: float = 0.001
    ) -> float:
        """
        Calculate weighted combination of multiple objectives
        
        Returns:
            Negative of combined score (for minimization)
        """
        combined_score = 0
        
        for obj, weight in zip(self.objectives, self.objective_weights):
            original_objective = self.objective
            self.objective = obj
            # Get positive score (negate the negative return from _calculate_objective)
            score = -self._calculate_objective(
                spread, entry_threshold, exit_threshold, transaction_cost
            )
            self.objective = original_objective
            
            # Handle invalid scores
            if score < -1e5:
                return 1e6
                
            combined_score += weight * score
            
        return -combined_score  # Negative for minimization
    
    def optimize(
        self, 
        train_prices: pd.DataFrame,
        entry_threshold: float = 2.0,
        exit_threshold: float = 0.5,
        transaction_cost: float = 0.001,
        verbose: bool = True
    ) -> np.ndarray:
        """
        Run Multi-objective Bayesian Optimization
        
        Args:
            train_prices: Training price data
            entry_threshold: Z-score threshold for entry
            exit_threshold: Z-score threshold for exit
            transaction_cost: Transaction cost as fraction
            verbose: Print optimization progress
            
        Returns:
            Optimal weights array (normalized)
        """
        self.optimization_history = []
        
        def objective_function(params):
            weights = np.array(params)
            spread = self._calculate_spread(train_prices, weights)
            score = self._calculate_multi_objective(
                spread, entry_threshold, exit_threshold, transaction_cost
            )
            
            if score < 1e5:
                self.optimization_history.append({
                    'weights': weights.copy(),
                    'score': -score
                })
            return score
        
        if verbose:
            print(f"Starting Multi-objective BO with objectives: {self.objectives}")
            print(f"Objective weights: {self.objective_weights}")
        
        self.result = gp_minimize(
            objective_function,
            self.space,
            n_calls=self.n_calls,
            n_random_starts=self.n_random_starts,
            random_state=self.random_state,
            verbose=verbose
        )
        
        self.optimal_weights = self._normalize_weights(np.array(self.result.x))
        
        if verbose:
            print(f"Optimization complete. Best combined score: {-self.result.fun:.4f}")
            
        return self.optimal_weights
