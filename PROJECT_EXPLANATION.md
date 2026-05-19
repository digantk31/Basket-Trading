# 📚 Basket Trading Project - Complete Explanation Guide

---

# Part 1: Basic Concepts (For Absolute Beginners)

---

## 🎯 What is This Project About?

**Simple Answer:** This project is a smart computer program that helps decide how to trade stocks to make money.

**Slightly Technical Answer:** It's an algorithmic trading system that uses advanced math (Bayesian Optimization) to find the best way to trade a group of related stocks together.

---

## 📖 Key Terms You Need to Know

### 1. **What is a "Basket" of Stocks?**

Instead of buying just one stock, we buy a **group (basket) of stocks** together.

**Example in your project:**
- XLF = Financial sector ETF (banks, insurance companies)
- XLK = Technology sector ETF (Apple, Microsoft, Google)
- XLE = Energy sector ETF (oil, gas companies)
- XLV = Healthcare sector ETF (pharma, hospitals)
- XLI = Industrial sector ETF (manufacturing, construction)

**Why a basket?** Because these stocks are related and move together in certain patterns.

---

### 2. **What is an ETF?**

**ETF = Exchange Traded Fund**

Think of it like a "basket within a basket":
- Instead of buying 1 Apple stock, 1 Microsoft stock, 1 Google stock...
- You buy 1 XLK ETF which contains ALL tech companies together
- It's like buying a combo meal instead of individual items

---

### 3. **What is "Cointegration"?**

This is the KEY concept of your project!

**Simple Explanation:**
Two (or more) stocks are **cointegrated** if they tend to move together over time.

**Real Life Example:**
- Imagine two friends walking their dogs
- Sometimes one dog goes left, sometimes right
- But they're both tied to the same leash (cointegration)
- They might separate temporarily, but they always come back together

**In stocks:**
- XLF and XLK might go up and down independently day-to-day
- But over time, they maintain a certain relationship
- When they get "too far apart", they come back together

**This is your trading opportunity!**

---

### 4. **What is "Mean Reversion"?**

**The Core Trading Strategy**

**Simple Idea:** "What goes up must come down" (and vice versa)

**How it works:**
```
Normal situation:  Stock A and Stock B move together
                   [====A====B====]

Opportunity:       Stock A went up too much (or B went down)
                   [====A========]
                   [========B====]
                   
Action:            SELL A (expect it to go down)
                   BUY B (expect it to go up)
                   
Later:             They come back together = PROFIT!
                   [====A====B====]
```

---

### 5. **What is a "Spread"?**

The **spread** is the "distance" between the stocks in your basket.

**Formula:** 
```
Spread = (Weight1 × Price1) + (Weight2 × Price2) + ... 
```

**Example:**
- If XLF = ₹100 and XLK = ₹200
- Weights: XLF = 0.6, XLK = 0.4
- Spread = (0.6 × 100) + (0.4 × 200) = 60 + 80 = 140

**Why it matters:**
- When spread is HIGH → stocks have drifted apart → TRADING OPPORTUNITY
- When spread is NORMAL → stocks are together → NO ACTION

---

### 6. **What is Z-Score?**

**Simple Explanation:** Z-score tells you "how weird" the current spread is.

```
Z-Score = (Current Spread - Average Spread) / Standard Deviation
```

| Z-Score | Meaning | Action |
|---------|---------|--------|
| Z > +2 | Spread is VERY HIGH (unusual) | SHORT (expect it to fall) |
| Z < -2 | Spread is VERY LOW (unusual) | LONG (expect it to rise) |
| -0.5 < Z < +0.5 | Spread is NORMAL | EXIT (take profits) |

---

### 7. **What is "Johansen Cointegration Test"?**

This is a **mathematical test** to:
1. Check if stocks are actually cointegrated (move together)
2. Find the "weights" for each stock in the basket

**Output:** A set of weights like [0.35, -0.25, 0.15, 0.10, 0.15]

**Problem:** These weights are calculated from PAST data and may not work well in FUTURE.

---

### 8. **What is "Bayesian Optimization"?**

This is the **STAR** of your project!

**The Problem:**
- Johansen test gives weights based on math formulas
- But we want weights that actually make PROFIT

**The Solution - Bayesian Optimization:**

Think of it like a **smart treasure hunter**:

```
Traditional approach: Try every possible combination (takes forever!)
                      Try weights [0.1, 0.1, 0.1, 0.1, 0.6]
                      Try weights [0.1, 0.1, 0.1, 0.2, 0.5]
                      Try weights [0.1, 0.1, 0.1, 0.3, 0.4]
                      ... millions of combinations!

Bayesian Optimization: Be SMART about it!
                       Step 1: Try a few random combinations
                       Step 2: Build a "map" of what works
                       Step 3: Focus on promising areas
                       Step 4: Keep improving until you find the best
```

**Why it's better:**
- Johansen: "Here are weights based on statistical theory"
- Bayesian: "Here are weights that actually maximize your profits!"

---

### 9. **What is "Sharpe Ratio"?**

This measures **how good a trading strategy is**.

**Simple Explanation:**
```
Sharpe Ratio = Reward ÷ Risk
```

| Sharpe Ratio | Meaning |
|--------------|---------|
| < 0 | Losing money! Bad strategy |
| 0 - 1 | OK, but not great |
| 1 - 2 | Good strategy |
| > 2 | Excellent strategy |

**Your results:**
- Johansen: Sharpe = -0.415 (losing money!)
- Bayesian: Sharpe = -0.003 (breaking even, much better!)

---

### 10. **What is "Walk-Forward Analysis"?**

**The Testing Method**

**Problem:** If we only test on past data, we might be "cheating" (overfitting)

**Solution - Walk Forward:**
```
Time: |==========DATA==========|

Traditional:  |---Train---|---Test---|
              (Use past)   (Test future)

Walk-Forward: |--Train--|--Test--|
                        |--Train--|--Test--|
                                  |--Train--|--Test--|
              
              (Multiple rolling windows, more reliable!)
```

**Your project:** 19 rolling windows, each training on 1 year and testing on 3 months.

---

# Part 2: How The Code Works

---

## 🗂️ Project Structure Explained

```
Basket Trading/
│
├── main.py                 ← The "boss" file that runs everything
│
├── src/                    ← All the smart code lives here
│   ├── data_loader.py      ← Downloads stock prices from Yahoo
│   ├── cointegration.py    ← Does the Johansen test
│   ├── bayesian_optimizer.py ← The star! Finds best weights
│   ├── trading_strategy.py ← Decides when to buy/sell
│   ├── backtester.py       ← Tests the strategy on past data
│   ├── metrics.py          ← Calculates Sharpe, returns, etc.
│   └── utils.py            ← Helper functions, plotting
│
├── config/
│   └── config.yaml         ← Settings (dates, thresholds, etc.)
│
├── notebooks/              ← Jupyter notebooks for exploration
├── tests/                  ← Unit tests to verify code works
└── results/                ← Output: charts, reports
```

---

## 🔄 Step-by-Step Execution Flow

When you run `python main.py`, here's what happens:

### **Step 1: Load Data** (`data_loader.py`)
```python
# What it does:
# 1. Connects to Yahoo Finance
# 2. Downloads daily closing prices for XLF, XLK, XLE, XLV, XLI
# 3. Period: 2018-01-01 to 2024-01-01 (6 years)

loader = DataLoader(['XLF', 'XLK', 'XLE', 'XLV', 'XLI'], '2018-01-01', '2024-01-01')
prices = loader.fetch_data()
# Result: DataFrame with 1500+ rows of daily prices
```

---

### **Step 2: Split Data**
```python
# 70% for Training (learning)
# 30% for Testing (proving it works)

train_data, test_data = loader.get_train_test_split(train_ratio=0.7)
```

**Why split?**
- Training: The computer LEARNS patterns here
- Testing: We check if it actually works on UNSEEN data
- This prevents "cheating" (memorizing past data)

---

### **Step 3: Johansen Test (Baseline)** (`cointegration.py`)
```python
# What it does:
# 1. Checks if stocks are cointegrated
# 2. Finds mathematical weights

johansen = JohansenCointegration()
johansen.fit(train_data)
johansen_weights = johansen.get_weights()
# Result: weights like [0.35, -0.25, 0.15, 0.10, 0.15]
```

**Important outputs:**
- `is_cointegrated`: True/False - Are stocks related?
- `n_cointegrating_vectors`: How many relationships found
- `half_life`: How fast does spread return to normal? (smaller = better)

---

### **Step 4: Bayesian Optimization** (`bayesian_optimizer.py`)
```python
# What it does:
# 1. Tries different weight combinations
# 2. Measures which weights give best Sharpe ratio
# 3. Learns and improves over 100 iterations

optimizer = BayesianWeightOptimizer(
    n_assets=5,           # We have 5 ETFs
    objective='sharpe',   # Maximize Sharpe ratio
    n_calls=100,          # Try 100 times
    n_random_starts=20    # First 20 are random exploration
)

bo_weights = optimizer.optimize(train_data)
# Result: Optimized weights that maximize profit!
```

**How BO works internally:**
1. **Random Phase:** Try 20 random weight combinations
2. **Build Model:** Use Gaussian Process to predict which areas are promising
3. **Smart Search:** Focus on promising areas (exploration vs exploitation)
4. **Converge:** After 100 iterations, find the best weights

---

### **Step 5: Trading Strategy** (`trading_strategy.py`)
```python
# What it does:
# 1. Calculate z-score of spread
# 2. Generate buy/sell signals

strategy = SpreadTradingStrategy(
    entry_threshold=2.0,    # Enter trade when z > 2 or z < -2
    exit_threshold=0.5,     # Exit trade when z near 0
    transaction_cost=0.001  # 0.1% cost per trade
)

signals = strategy.generate_signals(spread)
# Result: DataFrame with 'position': 1 (long), -1 (short), 0 (flat)
```

**Trading Rules:**
| Condition | Action | Why |
|-----------|--------|-----|
| Z-score < -2.0 | BUY (go LONG) | Spread too low, expect it to rise |
| Z-score > +2.0 | SELL (go SHORT) | Spread too high, expect it to fall |
| -0.5 < Z-score < +0.5 | EXIT | Spread is normal, take profit |

---

### **Step 6: Backtesting** (`backtester.py`)
```python
# What it does:
# Simulates trading on historical data to see profits/losses

backtester = Backtester(strategy)
result = backtester.run(test_data, weights)

# Result includes:
# - total_return: +10% or -5%
# - sharpe_ratio: Risk-adjusted return
# - max_drawdown: Biggest loss from peak
# - num_trades: How many trades made
```

---

### **Step 7: Walk-Forward Analysis**
```python
# What it does:
# Tests on multiple rolling windows for reliability

wf_backtester = WalkForwardBacktester(
    in_sample_size=252,   # Train on 1 year (252 trading days)
    out_sample_size=63    # Test on 3 months (63 trading days)
)

# Runs 19 windows, each time:
# 1. Train on 252 days
# 2. Test on next 63 days
# 3. Move forward and repeat
```

---

### **Step 8: Generate Reports**
```python
# Creates:
# - Equity curve chart (cumulative returns over time)
# - Drawdown chart (losses from peak)
# - Rolling Sharpe ratio chart
# - Optimization convergence chart
# - Comparison report (BO vs Johansen)
```

---

# Part 3: Understanding The Results

---

## 📊 Your Project's Results

| Metric | Bayesian Optimization | Johansen Baseline | Winner |
|--------|----------------------|-------------------|--------|
| **Sharpe Ratio** | -0.003 | -0.415 | ✅ BO (+0.411 better) |
| **Total Return** | -11.29% | -43.10% | ✅ BO (+31.81% better) |
| **Max Drawdown** | -48.38% | -56.83% | ✅ BO (+8.45% better) |
| **Profit Factor** | 1.027 | 0.893 | ✅ BO (+0.134 better) |

---

## 🔑 Key Takeaways

1. **Both methods lost money** (negative returns), BUT...
2. **Bayesian Optimization lost MUCH LESS** than Johansen
3. **BO is clearly superior** for finding weights that work out-of-sample

**Why the losses?**
- Market conditions 2018-2024 were challenging
- But the important thing is: BO adapted better!

---

# Part 4: How to Explain This Project

---

## 🎤 30-Second Elevator Pitch

> "My project uses AI-powered optimization to trade stock ETFs. Traditional methods use mathematical formulas to find trading parameters, but they often don't work in real markets. I use Bayesian Optimization - a smart search algorithm - that finds parameters by maximizing actual profits. In my tests, Bayesian Optimization reduced losses by 31% compared to the traditional approach."

---

## 🎤 2-Minute Explanation

> "Imagine you have a group of related stocks that tend to move together - like financial companies (XLF) and tech companies (XLK). Sometimes they drift apart temporarily, but eventually come back together.
>
> My project automatically detects these moments and trades on them. When stocks drift apart, we bet they'll come back - this is called 'mean reversion'.
>
> The tricky part is figuring out the exact 'weights' for each stock in our basket. Traditional methods use the Johansen Cointegration test - a statistical formula. But these weights often don't work well in real trading.
>
> So I used Bayesian Optimization - a smart AI search algorithm. Instead of using a formula, it actually TESTS different weights and learns which ones make the most profit.
>
> The result? Bayesian Optimization reduced my losses by 31% compared to the traditional approach. While both methods lost money in this difficult market period, BO clearly adapted better."

---

## 🎤 Technical Interview Answer

> "This project implements a basket trading strategy using mean reversion principles on cointegrated ETFs. 
>
> The baseline uses the Johansen cointegration test to derive eigenvector weights. However, these in-sample optimal weights often fail out-of-sample due to parameter instability.
>
> To address this, I implemented Bayesian Optimization using Gaussian Processes from scikit-optimize. The objective function maximizes the Sharpe ratio over the training period. Walk-forward analysis with 252-day in-sample and 63-day out-of-sample windows validates the approach.
>
> Results show BO achieves a Sharpe ratio of -0.003 versus -0.415 for Johansen, representing a 0.411 improvement. Total return improved from -43% to -11%, demonstrating superior out-of-sample generalization."

---

# Part 5: Common Questions & Answers

---

**Q: Why use 5 ETFs?**
> A: More ETFs = more complex relationships to exploit. 5 sector ETFs from different industries provide diversification while maintaining cointegration.

**Q: Why did both methods lose money?**
> A: 2018-2024 was a volatile period (COVID, rate hikes). Mean reversion strategies struggle when markets trend strongly. But BO still outperformed significantly.

**Q: What is the practical use?**
> A: Hedge funds and prop trading firms use similar strategies. This demonstrates proficiency in algorithmic trading, optimization, and quantitative finance.

**Q: How is Bayesian Optimization different from random search?**
> A: Random search tries combinations blindly. BO builds a probabilistic model and intelligently focuses on promising areas, finding better solutions faster.

**Q: What does "transaction cost" mean?**
> A: Every time you buy/sell, you pay a fee (broker fees, bid-ask spread). We assume 0.1% cost per trade in this simulation.

---

# Part 6: Key Code Snippets to Remember

---

## 1. Z-Score Calculation
```python
def calculate_zscore(spread, lookback=20):
    mean = spread.rolling(lookback).mean()
    std = spread.rolling(lookback).std()
    z_score = (spread - mean) / std
    return z_score
```

## 2. Trading Signal Generation
```python
if z_score < -2.0:
    position = 1    # Go LONG
elif z_score > 2.0:
    position = -1   # Go SHORT
elif abs(z_score) < 0.5:
    position = 0    # EXIT
```

## 3. Sharpe Ratio Calculation
```python
def sharpe_ratio(returns, risk_free_rate=0.02):
    excess_returns = returns.mean() - risk_free_rate/252
    return excess_returns / returns.std() * np.sqrt(252)
```

## 4. Bayesian Optimization (Simplified)
```python
from skopt import gp_minimize

result = gp_minimize(
    objective_function,    # Function to minimize (negative Sharpe)
    search_space,          # Weight ranges [-1, 1] for each asset
    n_calls=100,           # Total evaluations
    n_random_starts=20     # Random explorations first
)
best_weights = result.x
```
