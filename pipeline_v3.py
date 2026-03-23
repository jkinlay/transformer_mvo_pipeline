"""
pipeline_v3.py — Three-way walk-forward comparison:
  1. Equal-Weight (EW)                   — naive baseline
  2. MVO with flat forecasts (MVO-Flat)  — isolates optimiser contribution
  3. MVO with Transformer forecasts      — isolates model's marginal contribution

Design:
  - 25-asset cross-sectionally diverse universe
  - Data: 2015-01-01 to 2026-03-01
  - In-sample: 2015-01-01 to 2019-12-31 (5 years)
  - OOS: 2020-01-01 to 2026-02-28 (~6.2 years, ~74 monthly steps)
  - Rebalancing: monthly (21 trading days)
  - Covariance: expanding window, re-estimated every rebalance
  - Transformer: retrained semi-annually (every 6 months)
  - Burn-in: 252 days minimum before first OOS step
  - Costs: 10 bps round-trip (more realistic for monthly rebalancing)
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
from scipy.optimize import minimize
import warnings, json
warnings.filterwarnings('ignore')

# ── Config ────────────────────────────────────────────────────────────────────
UNIVERSE = {
    'SPY': 'US Large-Cap Equity',
    'QQQ': 'US Tech/Growth',
    'IWM': 'US Small-Cap',
    'IWD': 'US Value',
    'EFA': 'Developed Intl Equity',
    'EEM': 'Emerging Markets',
    'EWJ': 'Japan Equity',
    'EWZ': 'Brazil Equity',
    'XLK': 'Technology Sector',
    'XLF': 'Financials Sector',
    'XLE': 'Energy Sector',
    'XLV': 'Healthcare Sector',
    'XLI': 'Industrials Sector',
    'XLU': 'Utilities Sector',
    'TLT': 'Long Treasuries',
    'IEF': 'Interm. Treasuries',
    'HYG': 'High-Yield Bonds',
    'LQD': 'IG Corp Bonds',
    'TIP': 'TIPS',
    'GLD': 'Gold',
    'SLV': 'Silver',
    'USO': 'Crude Oil',
    'DBA': 'Agriculture',
    'VNQ': 'US REITs',
    'BTC-USD': 'Bitcoin',
}
TICKERS      = list(UNIVERSE.keys())
N            = len(TICKERS)
FROM, TO     = "2015-01-01", "2026-03-01"
SEQ_LEN      = 60          # look-back window for Transformer input
PRED_HORIZON = 21          # predict 1-month forward return
REBAL_EVERY  = 21          # monthly rebalancing
COST         = 0.001       # 10 bps round-trip (realistic for monthly)
MAX_WEIGHT   = 0.20        # 20% cap per asset in cvxpy
DEVICE       = torch.device("cpu")
np.random.seed(42)
torch.manual_seed(42)

# ── Fetch data ────────────────────────────────────────────────────────────────
print("Fetching price data (25 assets, 2015–2026)...")
individual = {}
for t in TICKERS:
    df = yf.download(t, start=FROM, end=TO, auto_adjust=True, progress=False)
    individual[t] = df['Close'].squeeze().rename(t)
raw = pd.concat(individual.values(), axis=1)
raw.index = pd.to_datetime(raw.index)
raw = raw.fillna(method='ffill', limit=3).dropna()
print(f"  {N} assets, {len(raw)} days ({raw.index[0].date()} – {raw.index[-1].date()})")

# ── Risk-free rate ────────────────────────────────────────────────────────────
print("Fetching risk-free rate (^IRX)...")
irx = yf.download('^IRX', start=FROM, end=TO, auto_adjust=True, progress=False)['Close'].squeeze()
irx.index = pd.to_datetime(irx.index)
rf_daily = (irx / 100) / 252
rf_daily = rf_daily.reindex(raw.index, method='ffill').fillna(method='bfill')

# ── Align prices ──────────────────────────────────────────────────────────────
# Use raw prices directly; factors computed inline during backtest
prices = raw.copy()

# ── Dataset ───────────────────────────────────────────────────────────────────
class QuantDataset(Dataset):
    def __init__(self, prices_df, seq_len=SEQ_LEN, pred_horizon=PRED_HORIZON):
        self.data = []
        vals = prices_df.values.astype(np.float32)
        for i in range(len(vals) - seq_len - pred_horizon):
            feat      = vals[i:i+seq_len]
            future    = vals[i+seq_len:i+seq_len+pred_horizon]
            feat_norm = feat / feat[0]
            target    = (future[-1] / feat[-1]) - 1
            self.data.append((feat_norm, target))
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        x, y = self.data[idx]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

# ── Model ─────────────────────────────────────────────────────────────────────
class TransformerForecaster(nn.Module):
    def __init__(self, n_assets=N, d_model=64, nhead=8, num_layers=2):
        super().__init__()
        self.input_proj = nn.Linear(n_assets, d_model)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, batch_first=True,
            dim_feedforward=128, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(enc, num_layers=num_layers)
        self.fc = nn.Linear(d_model, n_assets)
    def forward(self, x):
        x = self.input_proj(x)
        x = self.transformer(x)
        return self.fc(x[:, -1, :])

def train_model(model, prices_df, epochs=20, batch_size=64, lr=1e-3):
    ds = QuantDataset(prices_df)
    if len(ds) < 20:
        return
    ldr  = DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt  = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    crit = nn.MSELoss()
    model.train()
    for _ in range(epochs):
        for bx, by in ldr:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            crit(model(bx), by).backward()
            opt.step()

# ── Portfolio optimisers (scipy-based, fast on CPU) ──────────────────────────
def _solve_qp(objective_fn, n, max_weight=MAX_WEIGHT):
    """Shared QP solver: long-only, sum-to-one, per-asset cap."""
    w0 = np.ones(n) / n
    bounds = [(0.0, max_weight)] * n
    constraints = {'type': 'eq', 'fun': lambda w: w.sum() - 1.0}
    res = minimize(objective_fn, w0, method='SLSQP',
                   bounds=bounds, constraints=constraints,
                   options={'ftol': 1e-9, 'maxiter': 500})
    if res.success:
        w = np.maximum(res.x, 0)
        s = w.sum()
        return w / s if s > 1e-8 else np.ones(n) / n
    return np.ones(n) / n


def qp_minvar(cov: np.ndarray, max_weight: float = MAX_WEIGHT) -> np.ndarray:
    """
    Minimum-variance portfolio (long-only, max_weight cap).
    MVO-Flat baseline: isolates the optimiser's covariance contribution
    with no return-forecast information.
    """
    return _solve_qp(lambda w: float(w @ cov @ w), cov.shape[0], max_weight)


def qp_optimize(mu: np.ndarray, cov: np.ndarray,
                rf_period: float = 0.0,
                max_weight: float = MAX_WEIGHT,
                risk_aversion: float = 3.0) -> np.ndarray:
    """
    Mean-variance utility maximisation:
      max  mu^T w - (risk_aversion/2) * w^T Sigma w
      s.t. sum(w) = 1,  0 <= w <= max_weight

    Uses the Transformer's predicted returns as mu. The risk_aversion
    parameter (default = 3.0) is typical for a moderately risk-averse
    institutional investor. cvxpy is used in the blog post code snippets
    for clarity; scipy SLSQP is used here for CPU speed.
    """
    n = len(mu)
    return _solve_qp(lambda w: -(mu @ w) + (risk_aversion / 2) * float(w @ cov @ w),
                     n, max_weight)

def estimate_cov(prices_df: pd.DataFrame, end_idx: int) -> np.ndarray:
    """Expanding-window covariance with light Ledoit-Wolf-style shrinkage."""
    hist = prices_df.iloc[:end_idx].pct_change().dropna().values
    if len(hist) < 30:
        return np.eye(N) * (0.01 ** 2)
    cov = np.cov(hist.T)
    shrink = 0.1
    cov = (1 - shrink) * cov + shrink * np.diag(np.diag(cov))
    eigv = np.linalg.eigvalsh(cov)
    if eigv.min() < 0:
        cov += (-eigv.min() + 1e-8) * np.eye(N)
    return cov

# ── Train/OOS split ───────────────────────────────────────────────────────────
train_end_date = pd.Timestamp("2019-12-31")
train_prices   = prices.loc[:train_end_date]
oos_start_idx  = prices.index.searchsorted(pd.Timestamp("2020-01-01"))
oos_prices     = prices.iloc[oos_start_idx:]
oos_index      = oos_prices.index

rf_oos_ann    = float(rf_daily.iloc[oos_start_idx:].mean() * 252)
rf_oos_period = float(rf_daily.iloc[oos_start_idx:].mean() * REBAL_EVERY)

print(f"  Train: {train_prices.index[0].date()} – {train_prices.index[-1].date()} ({len(train_prices)} days)")
print(f"  OOS:   {oos_prices.index[0].date()} – {oos_prices.index[-1].date()} ({len(oos_prices)} days)")
print(f"  Mean OOS rf (annualised): {rf_oos_ann*100:.2f}%")

model = TransformerForecaster(n_assets=N).to(DEVICE)
print(f"\nInitial training (2015–2019, 10 epochs)...")
train_model(model, train_prices, epochs=10)

# ── Walk-forward backtest ─────────────────────────────────────────────────────
print("Running walk-forward backtest (monthly steps, OOS 2020–2026)...")

RETRAIN_EVERY = 126  # semi-annual (~6 months in trading days)
BURN_IN       = 252  # minimum history before first step

# Three equity curves
eq_ew    = [100_000.0]; dates_ew    = []
eq_flat  = [100_000.0]; dates_flat  = []
eq_model = [100_000.0]; dates_model = []

# Weight histories for analysis
wh_flat  = []
wh_model = []
pred_spreads = []

step = 0
for t in range(BURN_IN, len(oos_prices) - PRED_HORIZON, REBAL_EVERY):
    date_t = oos_index[t]

    # Semi-annual model retraining (expanding window)
    if step % (RETRAIN_EVERY // REBAL_EVERY) == 0 and step > 0:
        retrain_prices = prices.iloc[:oos_start_idx + t]
        if len(retrain_prices) > SEQ_LEN + PRED_HORIZON + 100:
            print(f"  Retraining at {date_t.date()} ({len(retrain_prices)} days total)...")
            train_model(model, retrain_prices, epochs=3, lr=5e-4)

    # Expanding-window covariance (re-estimated every month)
    cov_mat = estimate_cov(prices, oos_start_idx + t)

    # Transformer predicted returns
    window      = oos_prices.iloc[t-SEQ_LEN:t].values.astype(np.float32)
    window_norm = window / window[0]
    window_t    = torch.tensor(window_norm, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    model.eval()
    with torch.no_grad():
        pred_returns = model(window_t).cpu().numpy()[0]
    pred_spreads.append(pred_returns.std())

    # Compute weights for all three strategies:
    # 1. Equal-weight: naive baseline
    # 2. MVO-Flat: minimum-variance QP with no return forecasts
    #    (isolates the optimiser's covariance contribution)
    # 3. MVO-Transformer: mean-variance utility QP with model return forecasts
    #    (model's marginal contribution on top of the optimiser)
    w_ew    = np.ones(N) / N
    w_flat  = qp_minvar(cov_mat)
    w_model = qp_optimize(pred_returns, cov_mat)

    wh_flat.append(w_flat)
    wh_model.append(w_model)

    # Realised returns over next REBAL_EVERY days
    t_end = min(t + REBAL_EVERY, len(oos_prices) - 1)
    actual = oos_prices.iloc[t_end].values / oos_prices.iloc[t].values - 1

    eq_ew.append(eq_ew[-1]       * (1 + actual.mean()            - COST))
    eq_flat.append(eq_flat[-1]   * (1 + np.dot(w_flat,  actual)  - COST))
    eq_model.append(eq_model[-1] * (1 + np.dot(w_model, actual)  - COST))

    d = oos_index[min(t_end, len(oos_index) - 1)]
    dates_ew.append(d); dates_flat.append(d); dates_model.append(d)
    step += 1

eq_ew    = np.array(eq_ew);    dates_ew    = pd.DatetimeIndex([oos_index[BURN_IN]] + dates_ew)
eq_flat  = np.array(eq_flat);  dates_flat  = pd.DatetimeIndex([oos_index[BURN_IN]] + dates_flat)
eq_model = np.array(eq_model); dates_model = pd.DatetimeIndex([oos_index[BURN_IN]] + dates_model)

spy_oos   = prices['SPY'].iloc[oos_start_idx:]
spy_curve = (spy_oos / spy_oos.iloc[0]) * eq_ew[0]

print(f"  {step} monthly rebalances completed.")

# ── Metrics ───────────────────────────────────────────────────────────────────
def full_metrics(equity, dates, label="", rebal_days=REBAL_EVERY, rf_ann=0.0):
    rets    = pd.Series(equity, index=dates).pct_change().dropna()
    n_years = (dates[-1] - dates[0]).days / 365.25
    total   = equity[-1] / equity[0] - 1
    cagr    = (1 + total) ** (1 / n_years) - 1
    vol     = rets.std() * np.sqrt(252 / rebal_days)
    sharpe  = (cagr - rf_ann) / vol if vol > 0 else np.nan
    rm      = np.maximum.accumulate(equity)
    max_dd  = (equity / rm - 1).min()
    calmar  = cagr / abs(max_dd) if max_dd != 0 else np.nan
    return dict(label=label, total=total, cagr=cagr, vol=vol,
                sharpe=sharpe, max_dd=max_dd, calmar=calmar,
                n_obs=len(rets), n_years=n_years, rets=rets)

m_ew    = full_metrics(eq_ew,    dates_ew,    "Equal-Weight",               rebal_days=REBAL_EVERY, rf_ann=rf_oos_ann)
m_flat  = full_metrics(eq_flat,  dates_flat,  "MVO — Flat Forecasts",       rebal_days=REBAL_EVERY, rf_ann=rf_oos_ann)
m_model = full_metrics(eq_model, dates_model, "MVO — Transformer Forecasts",rebal_days=REBAL_EVERY, rf_ann=rf_oos_ann)
m_spy   = full_metrics(spy_curve.values, pd.DatetimeIndex(spy_curve.index),
                       "SPY Buy-and-Hold", rebal_days=1, rf_ann=rf_oos_ann)

print("\n=== PERFORMANCE METRICS ===")
for m in [m_model, m_flat, m_ew, m_spy]:
    print(f"\n{m['label']}:")
    print(f"  Total Return : {m['total']*100:.1f}%")
    print(f"  CAGR         : {m['cagr']*100:.2f}%")
    print(f"  Ann. Vol     : {m['vol']*100:.2f}%")
    print(f"  Sharpe       : {m['sharpe']:.3f}")
    print(f"  Max DD       : {m['max_dd']*100:.2f}%")
    print(f"  Calmar       : {m['calmar']:.3f}")
    print(f"  N obs        : {m['n_obs']}")

# ── Jobson-Korkie + Bootstrap ─────────────────────────────────────────────────
def jk_memmel(ra_s, rb_s):
    df = pd.concat([ra_s.rename('a'), rb_s.rename('b')], axis=1).dropna()
    ra, rb = df['a'].values, df['b'].values
    T = len(ra)
    mu_a, mu_b = ra.mean(), rb.mean()
    s_a, s_b   = ra.std(ddof=1), rb.std(ddof=1)
    sr_a, sr_b = mu_a/s_a, mu_b/s_b
    rho = np.cov(ra, rb, ddof=1)[0,1] / (s_a*s_b)
    sk_a = scipy_stats.skew(ra, bias=False)
    sk_b = scipy_stats.skew(rb, bias=False)
    ku_a = scipy_stats.kurtosis(ra, bias=False)
    ku_b = scipy_stats.kurtosis(rb, bias=False)
    var  = (1/T)*(2 - 2*rho + 0.5*sr_a**2 + 0.5*sr_b**2
                  - rho*sr_a*sr_b - (sr_a*sk_a - sr_b*sk_b)/2 + (ku_a+ku_b)/4)
    se   = np.sqrt(max(var, 1e-12))
    z    = (sr_a - sr_b) / se
    p    = 2*(1 - scipy_stats.norm.cdf(abs(z)))
    return z, p, T

def boot_ci(ra_s, rb_s, n_boot=5000):
    df = pd.concat([ra_s.rename('a'), rb_s.rename('b')], axis=1).dropna()
    ra, rb = df['a'].values, df['b'].values
    T = len(ra)
    diffs = []
    for _ in range(n_boot):
        idx = np.random.randint(0, T, T)
        diffs.append(ra[idx].mean()/ra[idx].std(ddof=1) - rb[idx].mean()/rb[idx].std(ddof=1))
    return np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)

spy_monthly = prices['SPY'].iloc[oos_start_idx:].resample('ME').last().pct_change().dropna()

jk_results = {}
for label, rets in [("model_vs_spy", (m_model['rets'], spy_monthly)),
                    ("model_vs_flat", (m_model['rets'], m_flat['rets'])),
                    ("model_vs_ew",   (m_model['rets'], m_ew['rets'])),
                    ("flat_vs_ew",    (m_flat['rets'],  m_ew['rets']))]:
    z, p, n = jk_memmel(rets[0], rets[1])
    lo, hi  = boot_ci(rets[0], rets[1])
    jk_results[label] = dict(z=z, p=p, n=n, ci95=[lo, hi])
    print(f"\nJK ({label}): z={z:.3f}, p={p:.4f}, n={n}, 95% CI=[{lo:.3f},{hi:.3f}]")

# ── Predicted-return spread ───────────────────────────────────────────────────
pred_spreads = np.array(pred_spreads)
print(f"\n=== PREDICTED-RETURN SPREAD ===")
print(f"  Mean  : {pred_spreads.mean()*100:.4f}%")
print(f"  Median: {np.median(pred_spreads)*100:.4f}%")
print(f"  P5–P95: {np.percentile(pred_spreads,5)*100:.4f}% – {np.percentile(pred_spreads,95)*100:.4f}%")

# ── Average weights ───────────────────────────────────────────────────────────
wh_flat_arr  = np.array(wh_flat)
wh_model_arr = np.array(wh_model)
avg_w_flat   = wh_flat_arr.mean(axis=0)
avg_w_model  = wh_model_arr.mean(axis=0)
print(f"\n=== AVERAGE WEIGHTS (MVO-Transformer) ===")
for t, w in sorted(zip(TICKERS, avg_w_model), key=lambda x: -x[1]):
    print(f"  {t:<10}: {w*100:.1f}%")

# ── Cost sensitivity ──────────────────────────────────────────────────────────
print(f"\n=== COST SENSITIVITY ===")
cost_levels = [0.001, 0.002, 0.005, 0.010]
cost_labels = ['10 bps', '20 bps', '50 bps', '100 bps']
cost_table = []
print(f"{'Cost':>10} | {'Model CAGR':>11} | {'Model SR':>9} | {'Flat CAGR':>10} | {'Flat SR':>8} | {'EW CAGR':>8} | {'EW SR':>7}")
print("-" * 80)
for cost, clabel in zip(cost_levels, cost_labels):
    em=[100_000.]; ef=[100_000.]; ee=[100_000.]
    step2=0
    for t in range(BURN_IN, len(oos_prices) - PRED_HORIZON, REBAL_EVERY):
        t_end = min(t + REBAL_EVERY, len(oos_prices)-1)
        ar    = oos_prices.iloc[t_end].values / oos_prices.iloc[t].values - 1
        wm    = wh_model[step2] if step2 < len(wh_model) else np.ones(N)/N
        wf    = wh_flat[step2]  if step2 < len(wh_flat)  else np.ones(N)/N
        em.append(em[-1]*(1+np.dot(wm,ar)-cost))
        ef.append(ef[-1]*(1+np.dot(wf,ar)-cost))
        ee.append(ee[-1]*(1+ar.mean()-cost))
        step2+=1
    em=np.array(em); ef=np.array(ef); ee=np.array(ee)
    ny = (dates_model[-1]-dates_model[0]).days/365.25
    def s(eq):
        c=(eq[-1]/eq[0])**(1/ny)-1
        v=pd.Series(eq).pct_change().dropna().std()*np.sqrt(252/REBAL_EVERY)
        return c,(c-rf_oos_ann)/v
    mc,ms=s(em); fc,fs=s(ef); ec,es=s(ee)
    print(f"{clabel:>10} | {mc*100:>10.2f}% | {ms:>9.3f} | {fc*100:>9.2f}% | {fs:>8.3f} | {ec*100:>7.2f}% | {es:>7.3f}")
    cost_table.append(dict(cost=clabel,model_cagr=mc,model_sharpe=ms,flat_cagr=fc,flat_sharpe=fs,ew_cagr=ec,ew_sharpe=es))

# ── FIGURES ───────────────────────────────────────────────────────────────────
COLORS = {'model':'#1565C0', 'flat':'#7B1FA2', 'ew':'#2E7D32', 'spy':'#C62828'}

# Figure 1: Equity Curve
fig1, ax1 = plt.subplots(figsize=(13, 5))
ax1.plot(dates_model, eq_model/1000, label='MVO — Transformer Forecasts', color=COLORS['model'], lw=2)
ax1.plot(dates_flat,  eq_flat/1000,  label='MVO — Flat Forecasts',        color=COLORS['flat'],  lw=1.8, ls='--')
ax1.plot(dates_ew,    eq_ew/1000,    label='Equal-Weight (25 assets)',     color=COLORS['ew'],    lw=1.6, ls='-.')
spy_al = spy_curve.reindex(dates_model, method='ffill')
ax1.plot(dates_model, spy_al/1000,   label='SPY Buy-and-Hold',            color=COLORS['spy'],   lw=1.4, ls=':')
ax1.set_title('Walk-Forward Backtest — OOS 2020–2026\n'
              '(25-asset universe, 10 bps round-trip, monthly rebalancing)',
              fontsize=12, fontweight='bold')
ax1.set_ylabel('Portfolio Value ($000s)')
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
plt.xticks(rotation=30)
ax1.legend(fontsize=10); ax1.grid(True, alpha=0.25)
plt.tight_layout()
plt.savefig('/home/ubuntu/equity_curve.png', dpi=150)
print("\nFigure 1 saved.")

# Figure 2: Drawdown
def dd(eq): rm=np.maximum.accumulate(eq); return (eq/rm-1)*100
fig2, ax2 = plt.subplots(figsize=(13, 4))
ax2.fill_between(dates_model, dd(eq_model), 0, color=COLORS['model'], alpha=0.5, label='MVO — Transformer')
ax2.fill_between(dates_flat,  dd(eq_flat),  0, color=COLORS['flat'],  alpha=0.35, label='MVO — Flat')
ax2.fill_between(dates_ew,    dd(eq_ew),    0, color=COLORS['ew'],    alpha=0.25, label='Equal-Weight')
ax2.fill_between(pd.DatetimeIndex(spy_curve.index), dd(spy_curve.values), 0,
                 color=COLORS['spy'], alpha=0.2, label='SPY')
ax2.set_title('Drawdown — OOS 2020–2026', fontsize=12, fontweight='bold')
ax2.set_ylabel('Drawdown (%)')
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
plt.xticks(rotation=30)
ax2.legend(fontsize=10); ax2.grid(True, alpha=0.25)
plt.tight_layout()
plt.savefig('/home/ubuntu/drawdown_chart.png', dpi=150)
print("Figure 2 saved.")

# Figure 3: Average weights (MVO-Transformer vs MVO-Flat)
sorted_idx = np.argsort(-avg_w_model)
s_tickers  = [TICKERS[i] for i in sorted_idx]
s_model    = [avg_w_model[i] for i in sorted_idx]
s_flat     = [avg_w_flat[i]  for i in sorted_idx]
x = np.arange(len(s_tickers)); width = 0.35
fig3, ax3 = plt.subplots(figsize=(15, 5))
ax3.bar(x - width/2, [w*100 for w in s_model], width, label='MVO — Transformer', color=COLORS['model'], alpha=0.85)
ax3.bar(x + width/2, [w*100 for w in s_flat],  width, label='MVO — Flat',        color=COLORS['flat'],  alpha=0.85)
ax3.axhline(100/N, color='grey', ls='--', lw=1, label=f'Equal-weight ({100/N:.1f}%)')
ax3.set_xticks(x); ax3.set_xticklabels(s_tickers, rotation=45, ha='right', fontsize=9)
ax3.set_title('Average Portfolio Weights — Walk-Forward OOS Period\n'
              'MVO-Transformer vs MVO-Flat (cvxpy Sharpe-maximising QP)',
              fontsize=11, fontweight='bold')
ax3.set_ylabel('Average Weight (%)')
ax3.legend(fontsize=10); ax3.grid(True, axis='y', alpha=0.25)
plt.tight_layout()
plt.savefig('/home/ubuntu/weights_chart.png', dpi=150)
print("Figure 3 saved.")

# Figure 4: Annotated bar chart
metrics_labels = ['CAGR (%)', 'Ann. Vol (%)', 'Sharpe\n(rf-adjusted)', 'Max DD (%)', 'Calmar']
vals = {
    'model': [m_model['cagr']*100, m_model['vol']*100, m_model['sharpe'], m_model['max_dd']*100, m_model['calmar']],
    'flat':  [m_flat['cagr']*100,  m_flat['vol']*100,  m_flat['sharpe'],  m_flat['max_dd']*100,  m_flat['calmar']],
    'ew':    [m_ew['cagr']*100,    m_ew['vol']*100,    m_ew['sharpe'],    m_ew['max_dd']*100,    m_ew['calmar']],
    'spy':   [m_spy['cagr']*100,   m_spy['vol']*100,   m_spy['sharpe'],   m_spy['max_dd']*100,   m_spy['calmar']],
}
x = np.arange(len(metrics_labels)); width = 0.2
fig4, ax4 = plt.subplots(figsize=(14, 5.5))
for i, (key, label, offset) in enumerate([
    ('model', 'MVO — Transformer', -1.5*width),
    ('flat',  'MVO — Flat',        -0.5*width),
    ('ew',    'Equal-Weight',       0.5*width),
    ('spy',   'SPY',                1.5*width),
]):
    bars = ax4.bar(x + offset, vals[key], width, label=label, color=COLORS[key], alpha=0.85)
    for rect in bars:
        h = rect.get_height()
        ax4.annotate(f'{h:.2f}', xy=(rect.get_x()+rect.get_width()/2, h),
                     xytext=(0,3), textcoords='offset points',
                     ha='center', va='bottom', fontsize=7)
ax4.set_xticks(x); ax4.set_xticklabels(metrics_labels, fontsize=10)
ax4.set_title(f'Performance Comparison — OOS 2020–2026\n'
              f'Sharpe uses rf = {rf_oos_ann*100:.1f}% (mean 3-month T-bill)',
              fontsize=11, fontweight='bold')
ax4.legend(fontsize=9); ax4.grid(True, axis='y', alpha=0.25)
# JK annotation
jm = jk_results['model_vs_flat']
jf = jk_results['flat_vs_ew']
sharpe_x = x[2]
y_top = max(vals['model'][2], vals['flat'][2], vals['ew'][2]) + 0.08
ax4.text(sharpe_x, y_top,
         f'Model vs Flat: JK z={jm["z"]:.2f}, p={jm["p"]:.2f}\n'
         f'Flat vs EW:    JK z={jf["z"]:.2f}, p={jf["p"]:.2f}',
         ha='center', va='bottom', fontsize=8, color='#444',
         bbox=dict(boxstyle='round,pad=0.3', fc='#f9f9f9', ec='#ccc'))
plt.tight_layout()
plt.savefig('/home/ubuntu/bar_chart.png', dpi=150)
print("Figure 4 saved.")

# Figure 5: Predicted-return spread
fig5, ax5 = plt.subplots(figsize=(8, 4))
ax5.hist(pred_spreads*100, bins=35, color=COLORS['model'], edgecolor='white', alpha=0.8)
ax5.axvline(pred_spreads.mean()*100, color=COLORS['spy'], ls='--', lw=1.5,
            label=f'Mean = {pred_spreads.mean()*100:.3f}%')
ax5.set_title("Distribution of Model's Cross-Sectional Predicted-Return Spread\n"
              "(Std dev of 25-asset predictions per monthly rebalance)",
              fontsize=11, fontweight='bold')
ax5.set_xlabel('Predicted-Return Std Dev (%)'); ax5.set_ylabel('Frequency')
ax5.legend(fontsize=10); ax5.grid(True, alpha=0.25)
plt.tight_layout()
plt.savefig('/home/ubuntu/spread_chart.png', dpi=150)
print("Figure 5 saved.")

# Figure 6: Cost sensitivity
fig6, (ax6a, ax6b) = plt.subplots(1, 2, figsize=(12, 4))
cl = [d['cost'] for d in cost_table]
ax6a.plot(cl, [d['model_sharpe'] for d in cost_table], 'o-', color=COLORS['model'], label='MVO — Transformer')
ax6a.plot(cl, [d['flat_sharpe']  for d in cost_table], 's--',color=COLORS['flat'],  label='MVO — Flat')
ax6a.plot(cl, [d['ew_sharpe']    for d in cost_table], '^:',  color=COLORS['ew'],   label='Equal-Weight')
ax6a.set_title('Sharpe vs Transaction Cost', fontsize=11, fontweight='bold')
ax6a.set_ylabel('Sharpe (rf-adjusted)'); ax6a.legend(fontsize=9); ax6a.grid(True, alpha=0.25)
ax6b.plot(cl, [d['model_cagr']*100 for d in cost_table], 'o-', color=COLORS['model'], label='MVO — Transformer')
ax6b.plot(cl, [d['flat_cagr']*100  for d in cost_table], 's--',color=COLORS['flat'],  label='MVO — Flat')
ax6b.plot(cl, [d['ew_cagr']*100    for d in cost_table], '^:',  color=COLORS['ew'],   label='Equal-Weight')
ax6b.set_title('CAGR vs Transaction Cost', fontsize=11, fontweight='bold')
ax6b.set_ylabel('CAGR (%)'); ax6b.legend(fontsize=9); ax6b.grid(True, alpha=0.25)
plt.suptitle('Transaction Cost Sensitivity — OOS 2020–2026', fontsize=12, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('/home/ubuntu/cost_sensitivity.png', dpi=150, bbox_inches='tight')
print("Figure 6 saved.")

# ── Save JSON ─────────────────────────────────────────────────────────────────
results = {
    'rf_rate_ann': rf_oos_ann,
    'metrics': {k: {kk: vv for kk, vv in m.items() if kk != 'rets'}
                for k, m in [('model',m_model),('flat',m_flat),('ew',m_ew),('spy',m_spy)]},
    'jk_memmel': jk_results,
    'pred_spread': {'mean_pct': float(pred_spreads.mean()*100),
                    'median_pct': float(np.median(pred_spreads)*100),
                    'p5_pct': float(np.percentile(pred_spreads,5)*100),
                    'p95_pct': float(np.percentile(pred_spreads,95)*100)},
    'avg_weights_model': dict(zip(TICKERS, avg_w_model.tolist())),
    'avg_weights_flat':  dict(zip(TICKERS, avg_w_flat.tolist())),
    'cost_sensitivity': cost_table,
    'oos_start': str(oos_prices.index[0].date()),
    'oos_end':   str(dates_model[-1].date()),
    'n_rebalances': step,
    'n_assets': N,
    'universe': UNIVERSE,
    'rebal_every_days': REBAL_EVERY,
    'cost_bps': int(COST*10000),
}
with open('/home/ubuntu/results4.json', 'w') as f:
    json.dump(results, f, indent=2)
print("Results saved to results4.json\nDone.")
