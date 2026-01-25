# Setup Guide

## Quick Installation

### Windows
```bash
# Clone the repository
git clone https://github.com/digantk31/Basket-Trading.git
cd Basket-Trading

# Create virtual environment
python -m venv venv

# Activate (Command Prompt)
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the project
python main.py
```

### Linux/Mac
```bash
# Clone the repository
git clone https://github.com/digantk31/Basket-Trading.git
cd Basket-Trading

# Create virtual environment
python3 -m venv venv

# Activate
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the project
python main.py
```

## Troubleshooting

### Common Issues

**1. ModuleNotFoundError**
```bash
pip install -r requirements.txt
```

**2. yfinance data download fails**
- Check internet connection
- Verify ticker symbols in `config/config.yaml`

**3. Insufficient memory**
- Reduce `n_calls` in optimizer config
- Use smaller date range

## Verifying Installation
```bash
# Run tests
pytest tests/ -v

# Expected: All tests should pass
```
