"""
check_universe.py — Verify data availability from 2015 for all 25 candidate assets.
Prints first/last date, total rows, and % missing for each ticker.
"""
import yfinance as yf
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# 25-asset cross-sectionally diverse universe
# Grouped by asset class to ensure genuine diversification
UNIVERSE = {
    # US Equity — broad
    'SPY':  'US Large-Cap Equity',
    'QQQ':  'US Tech/Growth',
    'IWM':  'US Small-Cap',
    'IWD':  'US Value',
    # International Equity
    'EFA':  'Developed Intl Equity',
    'EEM':  'Emerging Markets Equity',
    'EWJ':  'Japan Equity',
    'EWZ':  'Brazil Equity',
    # US Sector ETFs
    'XLK':  'Technology Sector',
    'XLF':  'Financials Sector',
    'XLE':  'Energy Sector',
    'XLV':  'Healthcare Sector',
    'XLI':  'Industrials Sector',
    'XLU':  'Utilities Sector',
    # Fixed Income
    'TLT':  'Long-Duration Treasuries',
    'IEF':  'Intermediate Treasuries',
    'HYG':  'High-Yield Corporate Bonds',
    'LQD':  'Investment-Grade Corp Bonds',
    'TIP':  'TIPS (Inflation-Linked)',
    # Real Assets & Commodities
    'GLD':  'Gold',
    'SLV':  'Silver',
    'USO':  'Crude Oil',
    'DBA':  'Agriculture',
    # Alternatives
    'VNQ':  'US REITs',
    'BTC-USD': 'Bitcoin (from 2017)',
}

FROM = "2015-01-01"
TO   = "2026-03-01"

print(f"{'Ticker':<10} {'Asset Class':<35} {'First Date':<12} {'Last Date':<12} {'Rows':>6} {'Missing%':>9}")
print("-" * 90)

results = {}
for ticker, label in UNIVERSE.items():
    try:
        df = yf.download(ticker, start=FROM, end=TO, auto_adjust=True, progress=False)
        close = df['Close'].squeeze().dropna()
        first = str(close.index[0].date())
        last  = str(close.index[-1].date())
        rows  = len(close)
        # Expected trading days from 2015-01-01 to 2026-03-01 ≈ 2820
        expected = 2820
        missing_pct = max(0, (expected - rows) / expected * 100)
        print(f"{ticker:<10} {label:<35} {first:<12} {last:<12} {rows:>6} {missing_pct:>8.1f}%")
        results[ticker] = {'label': label, 'first': first, 'last': last, 'rows': rows}
    except Exception as e:
        print(f"{ticker:<10} {label:<35} ERROR: {e}")

# Identify any tickers with data starting after 2016 (need special handling)
print("\n--- Tickers with late start (after 2016-01-01) ---")
for t, v in results.items():
    if v['first'] > '2016-01-01':
        print(f"  {t}: starts {v['first']}")
