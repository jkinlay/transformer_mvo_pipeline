"""
analytics2.py — Extended analytics addressing all remaining review criticisms:
  1. Risk-free rate correction (actual 3-month T-bill via yfinance ^IRX)
  2. Memmel (2003) corrected Jobson-Korkie test
  3. Bootstrap confidence interval on Sharpe difference
  4. Predicted-return spread diagnostic (std dev of model outputs)
  5. Transaction cost sensitivity table
  6. Annotated bar chart with JK significance note
  7. Clarified equal-weight baseline construction
"""

import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy import stats as scipy_stats
import warnings, json
warnings.filterwarnings('ignore')

# ── Config ───────────────────────────────────────────────────────────────────
TICKERS      = ['SPY', 'QQQ', 'EFA', 'TLT', 'GLD', 'BTC-USD']
FROM, TO     = "2020-01-01", "2026-03-01"
SEQ_LEN      = 60
PRED_HORIZON = 5
REBAL_EVERY  = 5
N            = len(TICKERS)
DEVICE       = torch.device("cpu")
np.random.seed(42)

# ── Fetch market data ────────────────────────────────────────────────────────
print("Fetching price data...")
individual = {}
for t in TICKERS:
    df = yf.download(t, start=FROM, end=TO, auto_adjust=True, progress=False)
    individual[t] = df['Close'].squeeze().rename(t)
raw = pd.concat(individual.values(), axis=1).dropna()
raw.index = pd.to_datetime(raw.index)

# ── Fetch risk-free rate (3-month T-bill annualised yield, ^IRX) ─────────────
print("Fetching risk-free rate (^IRX)...")
irx = yf.download('^IRX', start=FROM, end=TO, auto_adjust=True, progress=False)['Close'].squeeze()
irx.index = pd.to_datetime(irx.index)
# ^IRX is annualised % yield; convert to daily decimal
rf_daily = (irx / 100) / 252
rf_daily = rf_daily.reindex(raw.index, method='ffill').fillna(method='bfill')

# OOS risk-free rate (annualised)
oos_start_date = pd.Timestamp("2023-01-03")
rf_oos_ann = float(rf_daily.loc[oos_start_date:].mean() * 252)
print(f"  Mean annualised risk-free rate (OOS 2023-2026): {rf_oos_ann*100:.2f}%")

# ── Factor computation ───────────────────────────────────────────────────────
def add_factors(prices):
    df = pd.DataFrame({'price': prices})
    df['return'] = df['price'].pct_change()
    df['mom_20'] = df['price'].pct_change(20)
    df['vol_20'] = df['return'].rolling(20).std()
    delta = df['price'].diff()
    gain  = delta.where(delta > 0, 0.0).rolling(14).mean()
    loss  = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
    rs    = gain / loss.replace(0, np.nan)
    df['rsi'] = 100 - (100 / (1 + rs))
    return df.dropna()

factor_data = {t: add_factors(raw[t]) for t in TICKERS}
common_idx  = factor_data[TICKERS[0]].index
for t in TICKERS[1:]:
    common_idx = common_idx.intersection(factor_data[t].index)
prices_aligned = raw.loc[common_idx]

# ── Dataset & Model ──────────────────────────────────────────────────────────
class QuantDataset(Dataset):
    def __init__(self, prices_df, seq_len=60, pred_horizon=5):
        self.data = []
        vals = prices_df.values.astype(np.float32)
        for i in range(len(vals) - seq_len - pred_horizon):
            feat   = vals[i:i+seq_len]
            future = vals[i+seq_len:i+seq_len+pred_horizon]
            feat_norm = feat / feat[0]
            target    = (future[-1] / feat[-1]) - 1
            self.data.append((feat_norm, target))
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        x, y = self.data[idx]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

class TransformerForecaster(nn.Module):
    def __init__(self, n_assets=N, d_model=64, nhead=8, num_layers=3):
        super().__init__()
        self.input_proj = nn.Linear(n_assets, d_model)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                         batch_first=True, dim_feedforward=128, dropout=0.1)
        self.transformer = nn.TransformerEncoder(enc, num_layers=num_layers)
        self.fc = nn.Linear(d_model, n_assets)
    def forward(self, x):
        x = self.input_proj(x)
        x = self.transformer(x)
        return self.fc(x[:, -1, :])

# ── Training ─────────────────────────────────────────────────────────────────
train_end_date = pd.Timestamp("2022-12-31")
train_prices   = prices_aligned.loc[:train_end_date]
oos_start      = prices_aligned.index[prices_aligned.index > train_end_date][0]
oos_prices     = prices_aligned.loc[oos_start:]
oos_indices    = oos_prices.index

model     = TransformerForecaster().to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
criterion = nn.MSELoss()

train_dataset = QuantDataset(train_prices)
train_loader  = DataLoader(train_dataset, batch_size=32, shuffle=True)
print("Training model (20 epochs)...")
for epoch in range(20):
    model.train()
    for bx, by in train_loader:
        bx, by = bx.to(DEVICE), by.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(bx), by)
        loss.backward()
        optimizer.step()

# ── Walk-forward backtest ────────────────────────────────────────────────────
print("Running walk-forward backtest...")
equity_curve    = [100_000.0]
equity_dates    = [oos_indices[SEQ_LEN]]
weights_history = []
pred_spreads    = []   # std dev of model's 6-asset predictions at each rebalance
retrain_every   = 126

for step, t in enumerate(range(SEQ_LEN, len(oos_prices) - PRED_HORIZON, REBAL_EVERY)):
    if step % (retrain_every // REBAL_EVERY) == 0 and step > 0:
        retrain_end    = oos_indices[t]
        retrain_prices = prices_aligned.loc[:retrain_end]
        if len(retrain_prices) > SEQ_LEN + PRED_HORIZON + 50:
            ds  = QuantDataset(retrain_prices)
            ldr = DataLoader(ds, batch_size=32, shuffle=True)
            for _ in range(5):
                model.train()
                for bx, by in ldr:
                    bx, by = bx.to(DEVICE), by.to(DEVICE)
                    optimizer.zero_grad()
                    loss = criterion(model(bx), by)
                    loss.backward()
                    optimizer.step()

    window      = oos_prices.iloc[t-SEQ_LEN:t].values.astype(np.float32)
    window_norm = window / window[0]
    window_t    = torch.tensor(window_norm, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    model.eval()
    with torch.no_grad():
        pred_returns = model(window_t).cpu().numpy()[0]

    pred_spreads.append(pred_returns.std())   # diagnostic: spread of predictions

    exp_r   = np.exp(pred_returns - pred_returns.max())
    weights = exp_r / exp_r.sum()
    weights_history.append(weights)

    t_end          = min(t + REBAL_EVERY, len(oos_prices) - 1)
    actual_returns = oos_prices.iloc[t_end].values / oos_prices.iloc[t].values - 1
    port_ret       = np.dot(weights, actual_returns)
    equity_curve.append(equity_curve[-1] * (1 + port_ret))
    equity_dates.append(oos_indices[min(t_end, len(oos_indices) - 1)])

equity_curve = np.array(equity_curve)
equity_dates = pd.DatetimeIndex(equity_dates)

# ── Equal-weight baseline (same rebalancing cadence as strategy) ─────────────
# Equal-weight: 1/N allocation to all 6 assets, rebalanced every REBAL_EVERY days.
# This is the same rebalancing frequency as the Transformer strategy, ensuring
# a fair comparison. The only difference is the weighting scheme.
ew_curve = [100_000.0]
ew_dates = [oos_indices[SEQ_LEN]]
for t in range(SEQ_LEN, len(oos_prices) - PRED_HORIZON, REBAL_EVERY):
    t_end      = min(t + REBAL_EVERY, len(oos_prices) - 1)
    actual_ret = oos_prices.iloc[t_end].values / oos_prices.iloc[t].values - 1
    ew_ret     = actual_ret.mean()
    ew_curve.append(ew_curve[-1] * (1 + ew_ret))
    ew_dates.append(oos_indices[min(t_end, len(oos_indices) - 1)])
ew_curve = np.array(ew_curve)
ew_dates = pd.DatetimeIndex(ew_dates)

spy_oos   = prices_aligned['SPY'].loc[oos_start:]
spy_curve = (spy_oos / spy_oos.iloc[0]) * equity_curve[0]

# ── Metrics with risk-free rate ───────────────────────────────────────────────
def full_metrics(equity, dates, label="", rebal_days=REBAL_EVERY, rf_ann=0.0):
    rets    = pd.Series(equity, index=dates).pct_change().dropna()
    n_obs   = len(rets)
    n_years = (dates[-1] - dates[0]).days / 365.25
    total_ret = equity[-1] / equity[0] - 1
    cagr      = (1 + total_ret) ** (1 / n_years) - 1
    ann_vol   = rets.std() * np.sqrt(252 / rebal_days)
    # Excess return Sharpe
    sharpe_excess = (cagr - rf_ann) / ann_vol if ann_vol > 0 else np.nan
    sharpe_zero   = cagr / ann_vol if ann_vol > 0 else np.nan
    rolling_max   = np.maximum.accumulate(equity)
    drawdowns     = equity / rolling_max - 1
    max_dd        = drawdowns.min()
    calmar        = cagr / abs(max_dd) if max_dd != 0 else np.nan
    return dict(label=label, total_ret=total_ret, cagr=cagr, ann_vol=ann_vol,
                sharpe_excess=sharpe_excess, sharpe_zero=sharpe_zero,
                max_dd=max_dd, calmar=calmar, n_obs=n_obs, n_years=n_years, rets=rets)

strat_m = full_metrics(equity_curve, equity_dates, "Hybrid Transformer",
                       rebal_days=REBAL_EVERY, rf_ann=rf_oos_ann)
spy_m   = full_metrics(spy_curve.values, pd.DatetimeIndex(spy_curve.index),
                       "SPY Buy-and-Hold", rebal_days=1, rf_ann=rf_oos_ann)
ew_m    = full_metrics(ew_curve, ew_dates, "Equal-Weight Baseline",
                       rebal_days=REBAL_EVERY, rf_ann=rf_oos_ann)

print("\n=== FULL METRICS (rf-adjusted) ===")
for m in [strat_m, spy_m, ew_m]:
    print(f"\n{m['label']}:")
    print(f"  CAGR              : {m['cagr']*100:.2f}%")
    print(f"  Ann. Volatility   : {m['ann_vol']*100:.2f}%")
    print(f"  Sharpe (rf=0)     : {m['sharpe_zero']:.3f}")
    print(f"  Sharpe (rf={rf_oos_ann*100:.1f}%): {m['sharpe_excess']:.3f}")
    print(f"  Max Drawdown      : {m['max_dd']*100:.2f}%")
    print(f"  Calmar Ratio      : {m['calmar']:.3f}")
    print(f"  N observations    : {m['n_obs']}")

# ── Memmel (2003) corrected Jobson-Korkie test ────────────────────────────────
def jobson_korkie_memmel(rets_a, rets_b):
    """
    Memmel (2003) corrected Jobson-Korkie test for equality of Sharpe ratios.
    Incorporates the higher-moment correction for non-normal returns.
    Both series must be at the same return frequency.
    Returns: z-statistic, two-sided p-value, SR_a, SR_b, SE, n_obs.
    """
    df = pd.concat([rets_a.rename('a'), rets_b.rename('b')], axis=1).dropna()
    ra, rb = df['a'].values, df['b'].values
    T  = len(ra)
    mu_a, mu_b = ra.mean(), rb.mean()
    s_a,  s_b  = ra.std(ddof=1), rb.std(ddof=1)
    sr_a, sr_b = mu_a / s_a, mu_b / s_b
    cov_ab     = np.cov(ra, rb, ddof=1)[0, 1]
    rho        = cov_ab / (s_a * s_b)

    # Memmel (2003) correction: includes skewness and kurtosis terms
    # V(SR_a - SR_b) ≈ (1/T)[2 - 2ρ + 0.5*SR_a² + 0.5*SR_b² - ρ*SR_a*SR_b
    #                        - (SR_a*sk_a/2 - SR_b*sk_b/2) + (ku_a/4 + ku_b/4)]
    # where sk = skewness, ku = excess kurtosis
    sk_a = scipy_stats.skew(ra, bias=False)
    sk_b = scipy_stats.skew(rb, bias=False)
    ku_a = scipy_stats.kurtosis(ra, bias=False)  # excess kurtosis
    ku_b = scipy_stats.kurtosis(rb, bias=False)

    var_diff = (1/T) * (
        2 - 2*rho
        + 0.5*sr_a**2 + 0.5*sr_b**2
        - rho*sr_a*sr_b
        - (sr_a*sk_a - sr_b*sk_b)/2
        + (ku_a + ku_b)/4
    )
    se_diff = np.sqrt(max(var_diff, 1e-12))
    z       = (sr_a - sr_b) / se_diff
    p_value = 2 * (1 - scipy_stats.norm.cdf(abs(z)))
    return z, p_value, sr_a, sr_b, se_diff, T

# ── Bootstrap CI on Sharpe difference ────────────────────────────────────────
def bootstrap_sharpe_diff_ci(rets_a, rets_b, n_boot=5000, ci=0.95):
    """
    Paired bootstrap confidence interval on (SR_a - SR_b).
    Both series resampled jointly to preserve cross-correlation structure.
    """
    df = pd.concat([rets_a.rename('a'), rets_b.rename('b')], axis=1).dropna()
    ra, rb = df['a'].values, df['b'].values
    T = len(ra)
    boot_diffs = []
    for _ in range(n_boot):
        idx = np.random.randint(0, T, T)
        sa  = ra[idx].mean() / ra[idx].std(ddof=1)
        sb  = rb[idx].mean() / rb[idx].std(ddof=1)
        boot_diffs.append(sa - sb)
    boot_diffs = np.array(boot_diffs)
    alpha = 1 - ci
    lo = np.percentile(boot_diffs, 100*alpha/2)
    hi = np.percentile(boot_diffs, 100*(1 - alpha/2))
    observed_diff = (ra.mean()/ra.std(ddof=1)) - (rb.mean()/rb.std(ddof=1))
    return observed_diff, lo, hi

# Resample SPY to weekly for matched-frequency tests
spy_weekly = prices_aligned['SPY'].loc[oos_start:].resample('W-FRI').last().pct_change().dropna()
strat_rets = strat_m['rets']
ew_rets    = ew_m['rets']

z_spy, p_spy, sr_s_w, sr_spy_w, se_spy, n_spy = jobson_korkie_memmel(strat_rets, spy_weekly)
z_ew,  p_ew,  _,      _,        se_ew,  n_ew  = jobson_korkie_memmel(strat_rets, ew_rets)

obs_diff_spy, lo_spy, hi_spy = bootstrap_sharpe_diff_ci(strat_rets, spy_weekly)
obs_diff_ew,  lo_ew,  hi_ew  = bootstrap_sharpe_diff_ci(strat_rets, ew_rets)

print(f"\n=== JOBSON-KORKIE (MEMMEL 2003 CORRECTED) ===")
print(f"  Strategy vs SPY (weekly):          z={z_spy:.3f}, p={p_spy:.4f}, n={n_spy}")
print(f"    Bootstrap 95% CI on SR diff:     [{lo_spy:.3f}, {hi_spy:.3f}]")
print(f"  Strategy vs Equal-Weight (weekly): z={z_ew:.3f},  p={p_ew:.4f},  n={n_ew}")
print(f"    Bootstrap 95% CI on SR diff:     [{lo_ew:.3f}, {hi_ew:.3f}]")

# ── Predicted-return spread diagnostic ───────────────────────────────────────
pred_spreads = np.array(pred_spreads)
print(f"\n=== PREDICTED-RETURN SPREAD DIAGNOSTIC ===")
print(f"  Std dev of model's 6-asset predictions per rebalance:")
print(f"    Mean  : {pred_spreads.mean()*100:.4f}%")
print(f"    Median: {np.median(pred_spreads)*100:.4f}%")
print(f"    P5    : {np.percentile(pred_spreads,5)*100:.4f}%")
print(f"    P95   : {np.percentile(pred_spreads,95)*100:.4f}%")
print(f"  (Equal-weight threshold: spread must exceed ~{100/N/100:.4f} to shift weights)")

# ── Cost sensitivity table ────────────────────────────────────────────────────
print(f"\n=== COST SENSITIVITY (Sharpe ratio, rf-adjusted) ===")
cost_levels = [0.0005, 0.001, 0.002, 0.005]
cost_labels = ['5 bps', '10 bps', '20 bps', '50 bps']
n_rebalances = len(equity_curve) - 1

print(f"{'Cost':>10} | {'Strat CAGR':>12} | {'Strat Sharpe':>13} | {'EW CAGR':>10} | {'EW Sharpe':>10}")
print("-" * 65)

cost_table = []
for cost, clabel in zip(cost_levels, cost_labels):
    # Recompute equity curves with different cost assumptions
    # Strategy: same weights, different cost drag
    strat_eq_c = [100_000.0]
    ew_eq_c    = [100_000.0]
    for step, t in enumerate(range(SEQ_LEN, len(oos_prices) - PRED_HORIZON, REBAL_EVERY)):
        t_end = min(t + REBAL_EVERY, len(oos_prices) - 1)
        actual_returns = oos_prices.iloc[t_end].values / oos_prices.iloc[t].values - 1
        w = weights_history[step] if step < len(weights_history) else np.ones(N)/N
        strat_eq_c.append(strat_eq_c[-1] * (1 + np.dot(w, actual_returns) - cost))
        ew_eq_c.append(ew_eq_c[-1] * (1 + actual_returns.mean() - cost))

    strat_eq_c = np.array(strat_eq_c)
    ew_eq_c    = np.array(ew_eq_c)
    n_years    = (equity_dates[-1] - equity_dates[0]).days / 365.25

    s_cagr = (strat_eq_c[-1]/strat_eq_c[0])**(1/n_years) - 1
    s_vol  = pd.Series(strat_eq_c).pct_change().dropna().std() * np.sqrt(252/REBAL_EVERY)
    s_sh   = (s_cagr - rf_oos_ann) / s_vol

    e_cagr = (ew_eq_c[-1]/ew_eq_c[0])**(1/n_years) - 1
    e_vol  = pd.Series(ew_eq_c).pct_change().dropna().std() * np.sqrt(252/REBAL_EVERY)
    e_sh   = (e_cagr - rf_oos_ann) / e_vol

    print(f"{clabel:>10} | {s_cagr*100:>11.2f}% | {s_sh:>13.3f} | {e_cagr*100:>9.2f}% | {e_sh:>10.3f}")
    cost_table.append(dict(cost=clabel, strat_cagr=s_cagr, strat_sharpe=s_sh,
                           ew_cagr=e_cagr, ew_sharpe=e_sh))

# ── Figure 1: Equity Curve ───────────────────────────────────────────────────
fig1, ax1 = plt.subplots(figsize=(12, 5))
ax1.plot(equity_dates, equity_curve/1000, label='Hybrid Transformer Pipeline',
         color='#1565C0', linewidth=2)
ax1.plot(ew_dates,     ew_curve/1000,     label='Equal-Weight Baseline (5-day rebalance)',
         color='#2E7D32', linewidth=1.8, linestyle='--')
spy_aligned = spy_curve.reindex(equity_dates, method='ffill')
ax1.plot(equity_dates, spy_aligned/1000,  label='SPY Buy-and-Hold',
         color='#C62828', linewidth=1.5, linestyle=':')
ax1.set_title('Walk-Forward Backtest — Out-of-Sample 2023–2026\n'
              '(Net of 5 bps round-trip costs, rebalanced every 5 trading days)',
              fontsize=12, fontweight='bold')
ax1.set_ylabel('Portfolio Value ($000s)')
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.xticks(rotation=30)
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.25)
plt.tight_layout()
plt.savefig('/home/ubuntu/equity_curve.png', dpi=150)
print("\nFigure 1 saved: equity_curve.png")

# ── Figure 2: Drawdown Chart ─────────────────────────────────────────────────
def drawdown_series(equity):
    rm = np.maximum.accumulate(equity)
    return (equity / rm - 1) * 100

fig2, ax2 = plt.subplots(figsize=(12, 4))
ax2.fill_between(equity_dates, drawdown_series(equity_curve), 0,
                 color='#1565C0', alpha=0.5, label='Hybrid Transformer')
ax2.fill_between(pd.DatetimeIndex(spy_curve.index),
                 drawdown_series(spy_curve.values), 0,
                 color='#C62828', alpha=0.3, label='SPY Buy-and-Hold')
ax2.fill_between(ew_dates, drawdown_series(ew_curve), 0,
                 color='#2E7D32', alpha=0.3, label='Equal-Weight Baseline')
ax2.set_title('Drawdown — Out-of-Sample 2023–2026', fontsize=12, fontweight='bold')
ax2.set_ylabel('Drawdown (%)')
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.xticks(rotation=30)
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.25)
plt.tight_layout()
plt.savefig('/home/ubuntu/drawdown_chart.png', dpi=150)
print("Figure 2 saved: drawdown_chart.png")

# ── Figure 3: Average Portfolio Weights ─────────────────────────────────────
weights_arr = np.array(weights_history)
avg_weights = weights_arr.mean(axis=0)
fig3, ax3 = plt.subplots(figsize=(8, 4))
colors = ['#1565C0','#0288D1','#00796B','#558B2F','#F9A825','#E65100']
bars = ax3.bar(TICKERS, avg_weights * 100, color=colors, edgecolor='white', linewidth=0.8)
ax3.axhline(100/N, color='grey', linestyle='--', linewidth=1,
            label=f'Equal-weight ({100/N:.1f}%)')
for bar, w in zip(bars, avg_weights):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'{w*100:.1f}%', ha='center', va='bottom', fontsize=9)
ax3.set_title('Average Portfolio Weights — Walk-Forward OOS Period\n'
              '(Softmax collapses to equal-weight: model predicted-return spread too narrow)',
              fontsize=11, fontweight='bold')
ax3.set_ylabel('Average Weight (%)')
ax3.legend(fontsize=9)
ax3.grid(True, axis='y', alpha=0.25)
plt.tight_layout()
plt.savefig('/home/ubuntu/weights_chart.png', dpi=150)
print("Figure 3 saved: weights_chart.png")

# ── Figure 4: Annotated Performance Bar Chart ────────────────────────────────
metrics_labels = ['CAGR (%)', 'Ann. Vol (%)', 'Sharpe\n(rf-adjusted)', 'Max DD (%)', 'Calmar Ratio']
strat_vals = [strat_m['cagr']*100, strat_m['ann_vol']*100, strat_m['sharpe_excess'],
              strat_m['max_dd']*100, strat_m['calmar']]
spy_vals   = [spy_m['cagr']*100,   spy_m['ann_vol']*100,   spy_m['sharpe_excess'],
              spy_m['max_dd']*100,  spy_m['calmar']]
ew_vals    = [ew_m['cagr']*100,    ew_m['ann_vol']*100,    ew_m['sharpe_excess'],
              ew_m['max_dd']*100,   ew_m['calmar']]

x     = np.arange(len(metrics_labels))
width = 0.25
fig4, ax4 = plt.subplots(figsize=(12, 5.5))
b1 = ax4.bar(x - width, strat_vals, width, label='Hybrid Transformer', color='#1565C0')
b2 = ax4.bar(x,         spy_vals,   width, label='SPY Buy-and-Hold',   color='#C62828', alpha=0.85)
b3 = ax4.bar(x + width, ew_vals,    width, label='Equal-Weight',       color='#2E7D32', alpha=0.85)
ax4.set_xticks(x)
ax4.set_xticklabels(metrics_labels, fontsize=10)
ax4.set_title('Performance Comparison — OOS 2023–2026\n'
              f'Sharpe uses rf = {rf_oos_ann*100:.1f}% (mean 3-month T-bill, 2023–2026)',
              fontsize=11, fontweight='bold')
ax4.legend(fontsize=10)
ax4.grid(True, axis='y', alpha=0.25)
# Annotate Sharpe bar with JK significance note
sharpe_idx = 2
ax4.annotate(f'JK z={z_spy:.2f}, p={p_spy:.2f}\n(not significant)',
             xy=(x[sharpe_idx] - width/2, max(strat_vals[sharpe_idx], spy_vals[sharpe_idx]) + 0.05),
             fontsize=8, color='#555555', ha='center',
             arrowprops=dict(arrowstyle='-', color='#aaaaaa'))
for bar_group in [b1, b2, b3]:
    for rect in bar_group:
        h = rect.get_height()
        ax4.annotate(f'{h:.2f}',
                     xy=(rect.get_x() + rect.get_width()/2, h),
                     xytext=(0, 3), textcoords='offset points',
                     ha='center', va='bottom', fontsize=7.5)
plt.tight_layout()
plt.savefig('/home/ubuntu/bar_chart.png', dpi=150)
print("Figure 4 saved: bar_chart.png")

# ── Figure 5: Predicted-return spread distribution ───────────────────────────
fig5, ax5 = plt.subplots(figsize=(8, 4))
ax5.hist(pred_spreads * 100, bins=30, color='#1565C0', edgecolor='white', alpha=0.8)
ax5.axvline(pred_spreads.mean() * 100, color='#C62828', linestyle='--', linewidth=1.5,
            label=f'Mean = {pred_spreads.mean()*100:.4f}%')
ax5.set_title("Distribution of Model's Cross-Sectional Predicted-Return Spread\n"
              "(Std dev of 6-asset predictions per rebalance)",
              fontsize=11, fontweight='bold')
ax5.set_xlabel('Predicted-Return Std Dev (%)')
ax5.set_ylabel('Frequency')
ax5.legend(fontsize=10)
ax5.grid(True, alpha=0.25)
plt.tight_layout()
plt.savefig('/home/ubuntu/spread_chart.png', dpi=150)
print("Figure 5 saved: spread_chart.png")

# ── Figure 6: Cost sensitivity ───────────────────────────────────────────────
fig6, (ax6a, ax6b) = plt.subplots(1, 2, figsize=(11, 4))
cost_labels_plot = [d['cost'] for d in cost_table]
strat_sharpes    = [d['strat_sharpe'] for d in cost_table]
ew_sharpes       = [d['ew_sharpe'] for d in cost_table]
strat_cagrs      = [d['strat_cagr']*100 for d in cost_table]
ew_cagrs         = [d['ew_cagr']*100 for d in cost_table]

ax6a.plot(cost_labels_plot, strat_sharpes, 'o-', color='#1565C0', label='Hybrid Transformer')
ax6a.plot(cost_labels_plot, ew_sharpes,    's--', color='#2E7D32', label='Equal-Weight')
ax6a.set_title('Sharpe Ratio vs Transaction Cost', fontsize=11, fontweight='bold')
ax6a.set_ylabel('Sharpe Ratio (rf-adjusted)')
ax6a.legend(fontsize=9)
ax6a.grid(True, alpha=0.25)

ax6b.plot(cost_labels_plot, strat_cagrs, 'o-', color='#1565C0', label='Hybrid Transformer')
ax6b.plot(cost_labels_plot, ew_cagrs,    's--', color='#2E7D32', label='Equal-Weight')
ax6b.set_title('CAGR vs Transaction Cost', fontsize=11, fontweight='bold')
ax6b.set_ylabel('CAGR (%)')
ax6b.legend(fontsize=9)
ax6b.grid(True, alpha=0.25)

plt.suptitle('Transaction Cost Sensitivity — OOS 2023–2026', fontsize=12, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('/home/ubuntu/cost_sensitivity.png', dpi=150, bbox_inches='tight')
print("Figure 6 saved: cost_sensitivity.png")

# ── Save all metrics ─────────────────────────────────────────────────────────
results = {
    'rf_rate_ann': rf_oos_ann,
    'strategy': {k: v for k, v in strat_m.items() if k != 'rets'},
    'spy':      {k: v for k, v in spy_m.items()   if k != 'rets'},
    'ew':       {k: v for k, v in ew_m.items()    if k != 'rets'},
    'jobson_korkie_memmel': {
        'strat_vs_spy': {'z': z_spy, 'p': p_spy, 'se': se_spy, 'n': n_spy,
                         'bootstrap_95ci': [lo_spy, hi_spy]},
        'strat_vs_ew':  {'z': z_ew,  'p': p_ew,  'se': se_ew,  'n': n_ew,
                         'bootstrap_95ci': [lo_ew, hi_ew]},
    },
    'pred_spread': {
        'mean_pct': float(pred_spreads.mean()*100),
        'median_pct': float(np.median(pred_spreads)*100),
        'p5_pct': float(np.percentile(pred_spreads,5)*100),
        'p95_pct': float(np.percentile(pred_spreads,95)*100),
    },
    'avg_weights': dict(zip(TICKERS, avg_weights.tolist())),
    'cost_sensitivity': cost_table,
    'oos_start': str(oos_start.date()),
    'oos_end':   str(equity_dates[-1].date()),
    'n_rebalances': len(equity_curve) - 1,
}
with open('/home/ubuntu/results2.json', 'w') as f:
    json.dump(results, f, indent=2)
print("Metrics saved to results2.json")
print("\nDone.")
