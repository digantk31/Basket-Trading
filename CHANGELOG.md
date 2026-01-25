# Changelog

All notable changes to this project will be documented in this file.

## [1.0.0] - 2026-01-21

### Added
- Initial release
- Johansen cointegration test for baseline weight calculation
- Bayesian Optimization for weight optimization (maximizing Sharpe ratio)
- Walk-forward analysis with rolling windows
- Performance metrics: Sharpe, Sortino, Calmar, Max Drawdown, Profit Factor
- Mean reversion trading strategy with z-score signals
- Visualization: equity curves, drawdowns, rolling Sharpe, convergence plots
- Jupyter notebooks for interactive analysis
- Unit tests for core modules
- YAML configuration for easy parameter tuning
- Support for sector ETFs (XLF, XLK, XLE, XLV, XLI)

### Results
- Bayesian Optimization outperformed Johansen baseline by +0.411 Sharpe ratio
- Total return improvement: +31.81%
- Max drawdown improvement: +8.45%
