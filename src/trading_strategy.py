"""
Trading Strategy Module
Implements mean reversion trading strategy on spread
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional, List
from enum import Enum


class PositionType(Enum):
    """Enum for position types"""
    LONG = 1
    SHORT = -1
    FLAT = 0


@dataclass
class Trade:
    """Represents a single trade"""
    entry_date: pd.Timestamp
    exit_date: Optional[pd.Timestamp]
    entry_price: float
    exit_price: Optional[float]
    position: PositionType
    pnl: Optional[float] = None
    
    def close(self, exit_date: pd.Timestamp, exit_price: float) -> None:
        """Close the trade and calculate P&L"""
        self.exit_date = exit_date
        self.exit_price = exit_price
        if self.position == PositionType.LONG:
            self.pnl = exit_price - self.entry_price
        else:
            self.pnl = self.entry_price - exit_price
            
    def is_open(self) -> bool:
        """Check if trade is still open"""
        return self.exit_date is None
    
    def duration(self) -> Optional[pd.Timedelta]:
        """Get trade duration"""
        if self.exit_date is None:
            return None
        return self.exit_date - self.entry_date


class SpreadTradingStrategy:
    """
    Mean reversion trading strategy on spread
    
    Trading Logic:
    - Go LONG spread when z-score < -entry_threshold (expect reversion up)
    - Go SHORT spread when z-score > entry_threshold (expect reversion down)
    - Exit when z-score crosses exit_threshold toward zero
    - Optional stop-loss and take-profit levels
    """
    
    def __init__(
        self,
        entry_threshold: float = 2.0,
        exit_threshold: float = 0.5,
        stop_loss: Optional[float] = 3.0,
        take_profit: Optional[float] = None,
        lookback_period: int = 20,
        transaction_cost: float = 0.001
    ):
        """
        Initialize trading strategy
        
        Args:
            entry_threshold: Z-score threshold for entry (absolute value)
            exit_threshold: Z-score threshold for exit (absolute value)
            stop_loss: Z-score threshold for stop loss (exit if exceeded)
            take_profit: Z-score threshold for take profit
            lookback_period: Period for calculating rolling statistics
            transaction_cost: Transaction cost as fraction of trade value
        """
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold
        self.stop_loss = stop_loss
        self.take_profit = take_profit
        self.lookback_period = lookback_period
        self.transaction_cost = transaction_cost
        
        self.trades: List[Trade] = []
        self.current_position = PositionType.FLAT
        self.current_trade: Optional[Trade] = None
        
    def calculate_zscore(self, spread: pd.Series) -> pd.Series:
        """
        Calculate rolling z-score of spread
        
        Args:
            spread: Spread time series
            
        Returns:
            Z-score series
        """
        rolling_mean = spread.rolling(window=self.lookback_period, min_periods=1).mean()
        rolling_std = spread.rolling(window=self.lookback_period, min_periods=1).std()
        
        # Avoid division by zero
        rolling_std = rolling_std.replace(0, np.nan)
        z_score = (spread - rolling_mean) / rolling_std
        
        return z_score
    
    def generate_signals(self, spread: pd.Series) -> pd.DataFrame:
        """
        Generate trading signals from spread
        
        Args:
            spread: Spread time series
            
        Returns:
            DataFrame with columns: spread, z_score, signal, position
            - signal: 1 for buy, -1 for sell, 0 for hold
            - position: current position after signal
        """
        z_score = self.calculate_zscore(spread)
        
        signals = pd.DataFrame(index=spread.index)
        signals['spread'] = spread
        signals['z_score'] = z_score
        signals['signal'] = 0
        signals['position'] = 0
        
        position = 0
        self.trades = []
        self.current_trade = None
        
        for i in range(len(signals)):
            z = signals['z_score'].iloc[i]
            date = signals.index[i]
            price = signals['spread'].iloc[i]
            
            if pd.isna(z):
                signals.iloc[i, signals.columns.get_loc('position')] = 0
                continue
            
            prev_position = position
            signal = 0
            
            # Check for stop loss
            if self.stop_loss and abs(z) > self.stop_loss:
                if position != 0:
                    signal = -position  # Exit
                    position = 0
                    if self.current_trade:
                        self.current_trade.close(date, price)
                        self.trades.append(self.current_trade)
                        self.current_trade = None
                        
            # Check for take profit
            elif self.take_profit and position != 0:
                should_exit = False
                if position == 1 and z > -self.take_profit:
                    should_exit = True
                elif position == -1 and z < self.take_profit:
                    should_exit = True
                    
                if should_exit:
                    signal = -position
                    position = 0
                    if self.current_trade:
                        self.current_trade.close(date, price)
                        self.trades.append(self.current_trade)
                        self.current_trade = None
                        
            # Entry signals (only if flat)
            elif position == 0:
                if z > self.entry_threshold:
                    signal = -1  # Short spread
                    position = -1
                    self.current_trade = Trade(
                        entry_date=date,
                        exit_date=None,
                        entry_price=price,
                        exit_price=None,
                        position=PositionType.SHORT
                    )
                elif z < -self.entry_threshold:
                    signal = 1  # Long spread
                    position = 1
                    self.current_trade = Trade(
                        entry_date=date,
                        exit_date=None,
                        entry_price=price,
                        exit_price=None,
                        position=PositionType.LONG
                    )
                    
            # Exit signals
            elif position == 1 and z > -self.exit_threshold:
                signal = -1  # Exit long
                position = 0
                if self.current_trade:
                    self.current_trade.close(date, price)
                    self.trades.append(self.current_trade)
                    self.current_trade = None
                    
            elif position == -1 and z < self.exit_threshold:
                signal = 1  # Exit short
                position = 0
                if self.current_trade:
                    self.current_trade.close(date, price)
                    self.trades.append(self.current_trade)
                    self.current_trade = None
                
            signals.iloc[i, signals.columns.get_loc('signal')] = signal
            signals.iloc[i, signals.columns.get_loc('position')] = position
        
        self.current_position = PositionType(position) if position != 0 else PositionType.FLAT
        
        return signals
    
    def calculate_returns(self, signals: pd.DataFrame) -> pd.Series:
        """
        Calculate strategy returns from signals
        
        Args:
            signals: DataFrame from generate_signals()
            
        Returns:
            Series of daily returns
        """
        # Calculate spread returns
        spread_returns = signals['spread'].pct_change()
        
        # Strategy returns = position * spread returns
        strategy_returns = signals['position'].shift(1) * spread_returns
        
        # Apply transaction costs on position changes
        position_changes = signals['position'].diff().abs()
        transaction_costs = position_changes * self.transaction_cost
        strategy_returns = strategy_returns - transaction_costs
        
        return strategy_returns.fillna(0)
    
    def get_trade_summary(self) -> pd.DataFrame:
        """
        Get summary of all trades
        
        Returns:
            DataFrame with trade details
        """
        if not self.trades:
            return pd.DataFrame()
            
        trade_data = []
        for trade in self.trades:
            trade_data.append({
                'Entry Date': trade.entry_date,
                'Exit Date': trade.exit_date,
                'Entry Price': trade.entry_price,
                'Exit Price': trade.exit_price,
                'Position': trade.position.name,
                'P&L': trade.pnl,
                'Duration': trade.duration()
            })
            
        return pd.DataFrame(trade_data)
    
    def get_trade_statistics(self) -> dict:
        """
        Calculate trade statistics
        
        Returns:
            Dictionary with trade stats
        """
        if not self.trades:
            return {'total_trades': 0}
            
        pnls = [t.pnl for t in self.trades if t.pnl is not None]
        
        if not pnls:
            return {'total_trades': len(self.trades)}
            
        winning_trades = [p for p in pnls if p > 0]
        losing_trades = [p for p in pnls if p < 0]
        
        return {
            'total_trades': len(self.trades),
            'winning_trades': len(winning_trades),
            'losing_trades': len(losing_trades),
            'win_rate': len(winning_trades) / len(pnls) if pnls else 0,
            'avg_win': np.mean(winning_trades) if winning_trades else 0,
            'avg_loss': np.mean(losing_trades) if losing_trades else 0,
            'total_pnl': sum(pnls),
            'avg_pnl': np.mean(pnls),
            'max_win': max(pnls) if pnls else 0,
            'max_loss': min(pnls) if pnls else 0
        }
