# %% Required libraries
from datetime import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels as sm
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
import pmdarima as pm
from scipy import stats
import warnings
from Tests import run_chow_test, _qlr_on_segment, detect_multiple_breaks, adf_dummies, kpss_dummies


# %% Data set 
"""
In this cell after cleaning the data in a previous script, I properly import the datatset. 
Since the conception of this project i had plans of incorporating more variables. However, I decided
to only work with the ratio. Therefore the EPR_clean. I filled the gap in October 2025 as well in 
this part. I calculated the basic statistic as well. 
"""
from pathlib import Path
try:
    ROOT = Path(__file__).resolve().parent      # running as a script
except NameError:
    ROOT = Path.cwd()                           # running cell by cell (# %%)
Main = pd.read_csv(ROOT / "MainDataSet.csv", index_col="Date", parse_dates=True)
Main["EPR_clean"] = Main["EPR"].ffill(limit=1)
EPR_clean = Main["EPR_clean"]
print(EPR_clean.describe())
# %% Plot data. Simple overview of the series.
fig, ax = plt.subplots(figsize=(10, 4))

ax.plot(Main["EPR_clean"], label="Employment-Population Ratio")

ax.set_xlabel("Date")
ax.set_ylabel("Employment-Population Ratio")
ax.set_title("Monthly Employment to Population Ratio in the US 2006-2026")
ax.legend()
fig.tight_layout()
plt.show()
# %% Bai-Perron -- Multiple Break Detection
"""
In this section, even though I haven't tested for stationarity yet, I decided to see how many 
breaks the series had. This was decided solely on the previous visual inspection. For the test 
I decided to use a window of 36 months because it represents three years and constitutes around 15%
of the dataset. The multiple breaks test is in another script with the function given in class. 
Additionally, I decided to plot it to have a better understanding of the breaks which helped me out 
to determine how to assess each break. 
"""
detected_breaks = detect_multiple_breaks(EPR_clean.values, min_size=36) # Set to 3 years 

print(f"\n{'-'*50}")
print(f"Bai-Perron (recursive QLR segmentation)")
print(f"{'-'*50}")
print(f"{'Breaks detected:':<20}{len(detected_breaks):>10}")
for bp in detected_breaks:
    print(f"  index {bp:>4} -> {EPR_clean.index[bp].date()}")
print(f"{'-'*50}")

segment_bounds = [0] + detected_breaks + [len(EPR_clean)]

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(EPR_clean.index, EPR_clean.values, color="tab:blue", linewidth=1.2,
         label="Employment to Population Ratio", zorder=3)

for bp in detected_breaks:
    ax.axvline(EPR_clean.index[bp], color="firebrick", linestyle="--",
               linewidth=1, zorder=2)

for i in range(len(segment_bounds) - 1):
    start, end = segment_bounds[i], segment_bounds[i + 1]
    seg_dates = EPR_clean.index[start:end]
    seg_values = EPR_clean.values[start:end]
    seg_mean = seg_values.mean()
    seg_sd = seg_values.std()

    ax.hlines(seg_mean, seg_dates[0], seg_dates[-1],
              color="black", linewidth=1.5, zorder=4,
              label="Segment mean" if i == 0 else None)
    ax.fill_between(seg_dates, seg_mean - 2 * seg_sd, seg_mean + 2 * seg_sd,
                     color="gray", alpha=0.15, zorder=1,
                     label="Segment mean +/- 2 SD" if i == 0 else None)

ax.set_title("Employment-to-Population Ratio with Bai-Perron Breakpoints")
ax.set_xlabel("Date")
ax.set_ylabel("Employment-to-Population Ratio")
ax.set_xlim(EPR_clean.index.min(), EPR_clean.index.max())
ax.legend()
plt.tight_layout()
plt.show()
# %% ADF with dummies
"""
Once I defined what to do for each break, I continue with the stationarity tests. Because the standard
ADF and KPSS tests in python doesn't have a configuration for dummies, I decided to crate my own 
critical values. One of the decisions I made was trimming the entire sample to only account since the
break of 2009 all the way to the end of the second quiarter in 2026. 
"""
# Trimmed sample. Cut until the last quarter. 
y_trim = EPR_clean.loc["2009-01-01":"2026-06-01"]
print(y_trim.isna().sum())            # Check to see if there were any missing values.

t = np.arange(len(y_trim))

def pos(date):
    """Row number of a date in the series."""
    return y_trim.index.get_loc(pd.Timestamp(date))

# Covid pulses to add to every specification. They're indiviual pulses. 
covid_pulses = pd.DataFrame({
    "COVID_2020_03": (y_trim.index.to_period("M") == "2020-03").astype(int),
    "COVID_2020_04": (y_trim.index.to_period("M") == "2020-04").astype(int),
    "COVID_2020_05": (y_trim.index.to_period("M") == "2020-05").astype(int),
}, index=y_trim.index)

det_trim = np.column_stack([np.ones(len(y_trim)), t, covid_pulses.values])

print(det_trim.shape)                      # (number of months, 5): constant, trend, 3 dummies
print(det_trim.shape[0] == len(y_trim))    # Check to see if the determinant of the series is the same.
# %% ADF test
"""
For this section, both the ADF and the KPSS tests are stored in the tests script. 
"""
adf_stat, lag = adf_dummies(y_trim.values, det_trim)
print(adf_stat, lag)
# %% Generated 5% value for testing.
rng = np.random.default_rng(123)       # fixed seed so results repeat
reps = 1000                            
adf_sim = []

for _ in range(reps):                  
    e = rng.standard_normal(len(y_trim))    
    fake = np.cumsum(e)                
    stat, _ = adf_dummies(fake, det_trim)   # series against the fake
    adf_sim.append(stat)               

adf_sim = np.array(adf_sim)

print("5% critical value:", np.percentile(adf_sim, 5))
print("Your statistic   :", adf_stat)
print("Simulated p-value:", (adf_sim <= adf_stat).mean())
# %% KPSS test 
kpss_stat = kpss_dummies(y_trim.values, det_trim)
print(kpss_stat)
# %% KPSS generated value for testing. 
rng = np.random.default_rng(123)
reps = 1000
kpss_sim = []

for _ in range(reps):
    e = rng.standard_normal(len(y_trim))      
    kpss_sim.append(kpss_dummies(e, det_trim))

kpss_sim = np.array(kpss_sim)

print("5% critical value:", np.percentile(kpss_sim, 95))   
print("Your statistic   :", kpss_stat)
print("Simulated p-value:", (kpss_sim >= kpss_stat).mean())
# %% KPSS bandwidth check
""" 
Because at the recommended lags (which is 4) the test failed to account stationarity, for robustness
I individually checked the lags instead of using the recommended one to determine whether the situation
was still present. 
"""
for L in [5, 10, 15, 20]:
    stat = kpss_dummies(y_trim.values, det_trim, nlags=L)
    rng = np.random.default_rng(123)
    sim = np.array([kpss_dummies(rng.standard_normal(len(y_trim)), det_trim, nlags=L)
                    for _ in range(500)])
    print(f"nlags={L}: statistic {stat:.3f}, 5% cv {np.percentile(sim, 95):.3f}")
# %% ACF and PACF after removing the dummies. Basic assessment in an ARIMA project. 
beta = np.linalg.lstsq(det_trim, y_trim.values, rcond=None)[0]
resid_det = pd.Series(y_trim.values - det_trim @ beta, index=y_trim.index)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
plot_acf(resid_det, lags=24, ax=axes[0])
plot_pacf(resid_det, lags=24, ax=axes[1])
plt.tight_layout()
plt.show()
# %% ARMA specifications accounting for the trend and dummies. 
exog = pd.DataFrame(det_trim[:, 1:], index=y_trim.index,
                    columns=["t", "March_2020", "April_2020", "May_2020"])

orders = [(4, 0, 0), (3, 0, 1), (4, 0, 1), (5, 0, 1)]
fits = {}

for order in orders:                                   
    fit = ARIMA(y_trim, exog=exog, order=order, trend="c").fit()
    fits[order] = fit                                  
    print(f"\nARMA{order}")
    print(fits[order].summary())
# %% Residual plots for every candidate. Visual assessment needed.
for order in orders:
    resid = fits[order].resid.iloc[12:]          # drop the first 12 

    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(resid.index, resid, linewidth=1.2)
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_title(f"ARMA{order} Residuals (post burn-in)")
    ax.set_xlim(resid.index.min(), resid.index.max())
    fig.tight_layout()
    plt.show()

    fig, ax = plt.subplots(figsize=(6, 3.5))
    plot_acf(resid, lags=24, ax=ax)
    ax.set_title(f"ACF of ARMA{order} Residuals")
    fig.tight_layout()
    plt.show()
# %%Ljungbox. Test to see whether the residuals have autocorrelation. 
lags = [12, 24]
burn = 12        # same as the previous check

print(f"\n{'-'*60}")
print("Ljung-Box test on residuals, by specification")
print("H0: residuals are not autocorrelated (i.e., they look like white noise)")
print(f"{'-'*60}")

for order, f in fits.items():
    resid = f.resid.iloc[burn:]
    lb = acorr_ljungbox(resid, lags=lags, model_df=order[0] + order[2], return_df=True)
    p_values = lb["lb_pvalue"].values
    verdict = "OK" if min(p_values) > 0.05 else "CHECK -- possible leftover autocorrelation"
    p_str = ", ".join(f"p(lag {lag})={p:.4f}" for lag, p in zip(lags, p_values))
    print(f"{'ARMA' + str(order):<18} {p_str}   ({verdict})")

print(f"{'-'*60}")
# %% Quick check
"""
This was made just to see whether the coefficients of the specification presented a unit root process.
This was only made to specification I feel will be the best. 
"""
fit = ARIMA(y_trim, exog=exog, order=(4, 0, 0), trend="c").fit()

print("AR root (abs):", np.abs(fit.arroots))        # the roots need to be greater than one
# %% Accuracy of all specifications and the benchmark: in-sample and out-of-sample

"""
In this section I add the in-sample fit and the out-of-sample with the benchmark being the random walk.
"""

orders = [(4, 0, 0), (3, 0, 1), (4, 0, 1), (5, 0, 1)]
h = 18
burn = 12

exog = pd.DataFrame(det_trim[:, 1:], index=y_trim.index,
                    columns=["t", "March_2020", "April_2020", "May_2020"])

def metrics(actual, pred):
    actual, pred = np.asarray(actual), np.asarray(pred)
    e = actual - pred
    return {"RMSE": np.sqrt(np.mean(e ** 2)),
            "MAE": np.mean(np.abs(e)),
            "MAPE (%)": 100 * np.mean(np.abs(e / actual))}

y_tr, y_te = y_trim.iloc[:-h], y_trim.iloc[-h:]
ex_tr, ex_te = exog.iloc[:-h], exog.iloc[-h:]

# None = no model to fit due to the nature of the benchmark
models = {f"ARMA{o[0], o[2]}": o for o in orders}
models["Random walk"] = None

rows = []
for name, order in models.items():
    if order is None:
        fitted = y_trim.shift(1)                                  # in-sample: last month's value
        fc = pd.Series(y_tr.iloc[-1], index=y_te.index)           # out-of-sample: last training value
    else:
        fitted = ARIMA(y_trim, exog=exog, order=order, trend="c").fit().fittedvalues
        fit_tr = ARIMA(y_tr, exog=ex_tr, order=order, trend="c").fit()
        fc = fit_tr.get_forecast(steps=h, exog=ex_te).predicted_mean

    rows.append({"Model": name, "Sample": "In-sample",
                 **metrics(y_trim.iloc[burn:], fitted.iloc[burn:])})
    rows.append({"Model": name, "Sample": "Out-of-sample",
                 **metrics(y_te, fc)})

results = pd.DataFrame(rows).set_index(["Model", "Sample"]).round(3)
print(f"Held out: {y_te.index[0].date()} to {y_te.index[-1].date()}\n")
print(results)
# %% Rolling-origin (expanding window) forecast errors

"""
To decide for a better forecasting specification, I used a rolling-origin forecast errors using an 
expanding window. For this, comparison I used the benchmark and the AR(4) and ARMA(5,1) 
specifications. The maximum horizon was set to 12 months with the last date being May 2020, while 
the testing sample is from June and onwards. 
"""

warnings.filterwarnings("ignore")

models = {"AR(4)": (4, 0, 0), "ARMA(5,1)": (5, 0, 1)}
H = 12                                                   
n = len(y_trim)
first = y_trim.index.get_loc(pd.Timestamp("2020-06-01"))  

records = []
for T in range(first, n - 1):                            # T = number of observations used for training
    y_train, ex_train = y_trim.iloc[:T], exog.iloc[:T]
    steps = min(H, n - T)                                # fewer steps near the end of the sample
    ex_future = exog.iloc[T:T + steps]
    actual = y_trim.iloc[T:T + steps]

    forecasts = {"Random walk": np.repeat(y_train.iloc[-1], steps)}
    for name, order in models.items():
        fit = ARIMA(y_train, exog=ex_train, order=order, trend="c").fit()
        forecasts[name] = fit.get_forecast(steps=steps, exog=ex_future).predicted_mean.values

    for name, fc in forecasts.items():
        for h in range(1, steps + 1):
            records.append({"model": name, "origin": y_train.index[-1], "h": h,
                            "actual": actual.iloc[h - 1], "forecast": fc[h - 1]})

errs = pd.DataFrame(records)
errs["error"] = errs["actual"] - errs["forecast"]
errs["abs_pct"] = 100 * np.abs(errs["error"] / errs["actual"])

summary = (errs[errs["h"].isin([1, 3, 6, 12])]
           .groupby(["model", "h"])
           .agg(RMSE=("error", lambda e: np.sqrt(np.mean(e ** 2))),
                MAE=("error", lambda e: np.mean(np.abs(e))),
                MAPE=("abs_pct", "mean"),
                n_errors=("error", "count"))
           .round(3))
print(summary)
# %% Quick check 

"""
This section complements the previous findings to determine how the errors are distributed. 
"""
errs["year"] = pd.to_datetime(errs["origin"]).dt.year
print(errs[errs["h"].isin([1, 12])]
      .groupby(["model", "h", "year"])["error"]
      .apply(lambda e: np.sqrt(np.mean(e ** 2)))
      .unstack("year").round(2))
# %% Diebold-Mariano tests on the rolling-origin errors

def dm_test(e1, e2, h):
    """H0: equal predictive accuracy (squared-error loss).
    Negative statistic = model 1 has the smaller loss (better)."""
    d = e1 ** 2 - e2 ** 2                         # loss differential at each origin
    n = len(d)
    lrv = np.var(d, ddof=0)                       # variance of d
    for k in range(1, h):                         # add autocovariances up to lag h-1
        lrv += 2 * np.cov(d[k:], d[:-k], ddof=0)[0, 1]
    if lrv <= 0:
        return np.nan, np.nan
    dm = d.mean() / np.sqrt(lrv / n)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)   # small-sample correction
    dm_adj = hln * dm
    p = 2 * (1 - stats.t.cdf(abs(dm_adj), df=n - 1))
    return dm_adj, p

pairs = [("ARMA(5,1)", "AR(4)"),
         ("ARMA(5,1)", "Random walk"),
         ("AR(4)", "Random walk")]

rows = []
for h in [1, 3, 6, 12]:
    sub = (errs[errs["h"] == h]
           .pivot(index="origin", columns="model", values="error")
           .dropna())
    # sub = sub[sub.index >= "2022-01-01"]        # optional: exclude the post-COVID recovery
    for a, b in pairs:
        stat, p = dm_test(sub[a].values, sub[b].values, h)
        rows.append({"h": h, "Model 1": a, "Model 2": b,
                     "DM stat": stat, "p-value": p, "n": len(sub)})

print(pd.DataFrame(rows).round(3).to_string(index=False))
# %% Forecast: selected model on the trimmed sample

order = (4, 0, 0)            
h = 24

exog_trim = pd.DataFrame(det_trim[:, 1:], index=y_trim.index,
                         columns=["t", "March_2020", "April_2020", "May_2020"])
fit_trim = ARIMA(y_trim, exog=exog_trim, order=order, trend="c").fit()

future_idx = pd.date_range(y_trim.index[-1] + pd.offsets.MonthBegin(1), periods=h, freq="MS")
exog_future = pd.DataFrame({
    "t": np.arange(len(y_trim), len(y_trim) + h),
    "March_2020": 0, "April_2020": 0, "May_2020": 0,       # the dummies are off in the future
}, index=future_idx)

fc = fit_trim.get_forecast(steps=h, exog=exog_future)
forecast_mean = fc.predicted_mean
conf_int = fc.conf_int()
forecast_mean.index = future_idx          
conf_int.index = future_idx

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(y_trim.loc["2022-01-01":], label="Observed")
ax.plot(forecast_mean.index, forecast_mean.values, label="Forecast", color="firebrick")
ax.fill_between(conf_int.index, conf_int.iloc[:, 0], conf_int.iloc[:, 1],
                color="firebrick", alpha=0.15, label="95% CI")
ax.set_title(f"Employment-Population Ratio -- {h}-Month Forecast (ARMA{order}, trimmed sample)")
ax.legend()
plt.tight_layout()
plt.show()

print(pd.concat([forecast_mean.rename("forecast"), conf_int], axis=1).round(3))