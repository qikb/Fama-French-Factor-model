"""Compare daily US equity factor models on common dates and held-out months."""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path
from typing import Iterable

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "output"

# Keep direct launches from the macOS system interpreter working.
try:
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import statsmodels.api as sm
    import yfinance as yf
    from matplotlib.ticker import PercentFormatter
    from pandas_datareader.famafrench import FamaFrenchReader
    from statsmodels.regression.linear_model import RegressionResultsWrapper
except ModuleNotFoundError as exc:
    if __name__ != "__main__":
        raise
    venv = PROJECT_DIR / ".venv"
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if python.is_file() and Path(sys.prefix).resolve() != venv.resolve():
        os.execv(str(python), [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])
    raise SystemExit(
        f"Missing {exc.name}. From the project folder, run:\n"
        "python3 -m venv .venv\n"
        ".venv/bin/python -m pip install -r requirements.txt"
    ) from exc

TICKERS = ["AAPL", "MSFT", "JPM", "GS", "BAC", "XOM", "CVX", "JNJ", "UNH", "AMZN"]
START_DATE = "2019-01-01"
END_DATE = "2024-12-31"
TEST_START = "2021-01-01"
ROLLING_WINDOW = 60
TRAIN_WINDOW = 252
HAC_LAGS = 5
BPS = 10_000
THREE_FACTOR_DATASET = "F-F_Research_Data_Factors_daily"
FIVE_FACTOR_DATASET = "F-F_Research_Data_5_Factors_2x3_daily"
FF3 = ["Mkt-RF", "SMB", "HML"]
FF5 = FF3 + ["RMW", "CMA"]


# Data Collection
class DailyFactorReader(FamaFrenchReader):
    """Use the library's HTTPS endpoint even with older pandas-datareader releases."""

    @property
    def url(self) -> str:
        """Return the HTTPS archive URL for this reader's dataset."""
        return super().url.replace("http://", "https://", 1)


def download_fama_french_factors(dataset_name: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Return French's daily percentage data as decimals for the given inclusive dates."""
    reader = DailyFactorReader(dataset_name, start=start_date, end=end_date, timeout=30)
    with warnings.catch_warnings():
        # pandas-datareader 0.10 still passes this argument to pandas 2.
        warnings.filterwarnings("ignore", "The argument 'date_parser' is deprecated", FutureWarning)
        raw = reader.read()[0]
    raw.index = pd.to_datetime(raw.index)
    raw.columns = raw.columns.str.strip()
    raw = raw.sort_index().loc[start_date:end_date]
    if raw.empty or raw.index.has_duplicates or not np.isfinite(raw).all().all():
        raise ValueError(f"Invalid or missing daily observations in {dataset_name}.")
    if raw.isin([-99.99, -999]).any().any():
        raise ValueError(f"Missing factor values in {dataset_name}.")
    return raw / 100


def download_portfolio_prices(
    tickers: Iterable[str], start_date: str, end_date: str
) -> pd.DataFrame:
    """Return adjusted closes for each ticker, including both requested boundaries."""
    symbols = list(tickers)
    if not symbols or len(set(symbols)) != len(symbols):
        raise ValueError("Choose at least one ticker and remove duplicate symbols.")
    # Yahoo excludes its end date. The caller includes one earlier close for day one.
    prices = yf.download(
        tickers=symbols,
        start=start_date,
        end=(pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if prices is None or prices.empty or "Close" not in prices:
        raise ValueError("Yahoo returned no adjusted closes. Check the download and retry.")
    closes = prices["Close"]
    if isinstance(closes, pd.Series):
        if len(symbols) != 1:
            raise ValueError("Expected one closing price series per ticker.")
        closes = closes.to_frame(symbols[0])
    closes.index = pd.to_datetime(closes.index).tz_localize(None).normalize()
    if closes.index.has_duplicates:
        raise ValueError("Duplicate price dates from Yahoo.")
    return closes.sort_index().reindex(columns=symbols)


# Data Cleaning & Alignment
def calculate_equal_weighted_returns(price_data: pd.DataFrame) -> pd.DataFrame:
    """Convert complete trading-day closes to simple returns and a daily equal-weight mean."""
    invalid = ~np.isfinite(price_data) | (price_data <= 0)
    if invalid.any().any():
        day = invalid.index[invalid.any(axis=1)][0]
        names = ", ".join(invalid.columns[invalid.loc[day]])
        raise ValueError(
            f"Missing or invalid close on {day:%Y-%m-%d} for {names}. Retry the download."
        )
    returns = price_data.pct_change(fill_method=None).iloc[1:].copy()
    returns["Portfolio"] = returns.mean(axis=1, skipna=False)
    return returns


def align_portfolio_and_factors(
    prices: pd.DataFrame, three: pd.DataFrame, five: pd.DataFrame
) -> pd.DataFrame:
    """Return aligned stock and factor returns using the last pre-sample close as a base.

    Prices and both daily factor tables include the prior session. The two official
    size series stay separate so each model uses its own definition of SMB.
    """
    if not three.index.equals(five.index) or not three[["Mkt-RF", "RF", "HML"]].equals(
        five[["Mkt-RF", "RF", "HML"]]
    ):
        raise ValueError("The factor files disagree on dates or common factors.")
    if not prices.index.equals(three.index):
        missing = three.index.difference(prices.index)
        extra = prices.index.difference(three.index)
        raise ValueError(
            f"Trading calendars differ. Missing prices {missing[:3]}, extra {extra[:3]}."
        )
    returns = calculate_equal_weighted_returns(prices)
    data = returns.join(three).join(five[["SMB", "RMW", "CMA"]].rename(columns={"SMB": "SMB5"}))
    data["Excess_Portfolio"] = data["Portfolio"] - data["RF"]
    data["Market_Return"] = data["Mkt-RF"] + data["RF"]
    return data


def collect_sample(tickers: Iterable[str], start: str, end: str) -> pd.DataFrame:
    """Fetch a complete return panel for the supplied stocks and inclusive sample dates."""
    lookback = (pd.Timestamp(start) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    print("Downloading daily three-factor data...", flush=True)
    three = download_fama_french_factors(THREE_FACTOR_DATASET, lookback, end)
    prior = three.index[three.index < pd.Timestamp(start)]
    if prior.empty or three.index[-1] < pd.Timestamp(end) - pd.Timedelta(days=5):
        raise ValueError("Factor history does not cover the requested period.")
    base = prior[-1].strftime("%Y-%m-%d")
    print("Downloading daily five-factor data and adjusted closes...", flush=True)
    five = download_fama_french_factors(FIVE_FACTOR_DATASET, base, end)
    prices = download_portfolio_prices(tickers, base, end)
    data = align_portfolio_and_factors(prices, three.loc[base:], five)
    if data.empty:
        raise ValueError("No trading days in the sample.")
    return data


# Model Estimation
HAC_OPTIONS = {"maxlags": HAC_LAGS, "use_correction": True}
SPECIFICATIONS = {
    "Market": ["Mkt-RF"],
    "FF3": FF3,
    "FF5": ["Mkt-RF", "SMB5", "HML", "RMW", "CMA"],
}


def design_matrix(data: pd.DataFrame, factors: list[str]) -> pd.DataFrame:
    """Return the named factor columns with an intercept, even for a one-day test set."""
    return sm.add_constant(data[factors], has_constant="add")


def fit_factor_model(data: pd.DataFrame, factor_columns: list[str]) -> RegressionResultsWrapper:
    """Fit daily excess returns by OLS and return Newey-West inference for the given factors."""
    x = design_matrix(data, factor_columns)
    y = data["Excess_Portfolio"]
    return sm.OLS(y, x, missing="raise").fit(cov_type="HAC", cov_kwds=HAC_OPTIONS, use_t=True)


def build_coefficient_summary(model: RegressionResultsWrapper) -> pd.DataFrame:
    """Return all OLS estimates, robust standard errors, tests and 95% intervals for one fit."""
    intervals = model.conf_int()
    summary = pd.DataFrame(
        {
            "Coefficient": model.params,
            "HAC SE": model.bse,
            "t": model.tvalues,
            "p": model.pvalues,
            "Lower 95%": intervals[0],
            "Upper 95%": intervals[1],
        }
    )
    return summary.rename(index={"const": "Daily alpha", "SMB5": "SMB"})


def walk_forward(data: pd.DataFrame, test_start: str, window: int) -> pd.DataFrame:
    """Return daily held-out residuals for expanding and trailing monthly fits.

    Train on dates strictly before each test month. Only contemporaneous factors
    enter the test design matrix, so this evaluates attribution, not a trading signal.
    """
    test = data.loc[test_start:]
    if test.empty or not data.index.is_monotonic_increasing or not data.index.is_unique:
        raise ValueError("Use an ordered daily sample with unique dates and a test period.")
    if (data.index < test.index[0].to_period("M").start_time).sum() < window or window <= len(
        FF5
    ) + 1:
        raise ValueError("Supply a full training window before the first test month.")
    errors = []
    for month, held_out in test.groupby(test.index.to_period("M")):
        history = data.loc[data.index < month.start_time]
        residuals = {}
        for label, training in [("Expanding", history), (f"{window} days", history.tail(window))]:
            for name, factors in SPECIFICATIONS.items():
                fit = fit_factor_model(training, factors)
                fitted = fit.predict(design_matrix(held_out, factors))
                residuals[(label, name)] = held_out["Excess_Portfolio"] - fitted
        errors.append(pd.DataFrame(residuals))
    return pd.concat(errors).rename_axis(columns=["History", "Model"])


def score_errors(errors: pd.DataFrame) -> pd.DataFrame:
    """Return daily RMSE and MAE in basis points for each column of decimal residuals."""
    return pd.DataFrame(
        {
            "RMSE (bp)": np.sqrt(errors.pow(2).mean()) * BPS,
            "MAE (bp)": errors.abs().mean() * BPS,
        }
    )


def rolling_beta(data: pd.DataFrame, window: int = ROLLING_WINDOW) -> pd.Series:
    """Return the single-factor market slope in each complete trailing window."""
    market = data["Mkt-RF"]
    variance = market.rolling(window).var()
    return data["Excess_Portfolio"].rolling(window).cov(market) / variance.where(variance > 0)


def classify_portfolio_style(model: RegressionResultsWrapper) -> str:
    """Describe FF3 market sensitivity and the signs and uncertainty of both style tilts."""
    labels = []
    for factor, positive, negative in [
        ("SMB", "small-cap", "large-cap"),
        ("HML", "value", "growth"),
    ]:
        tilt = positive if model.params[factor] > 0 else negative
        labels.append(tilt if model.pvalues[factor] < 0.05 else f"no clear {factor}")
    return (
        f"Holding size and value fixed, a one percentage point rise in market excess return "
        f"was associated with a {model.params['Mkt-RF']:.3f} percentage point change in portfolio excess return.\n"
        f"Estimated tilts: {labels[0]} and {labels[1]}."
    )


# 5-Factor Extension
def compare_models(data: pd.DataFrame) -> tuple[dict, pd.DataFrame, float]:
    """Return full-sample fits, comparison metrics and the FF5 joint RMW/CMA test p-value."""
    fits = {name: fit_factor_model(data, columns) for name, columns in SPECIFICATIONS.items()}
    # FF3 and FF5 construct size differently. This restricted fit keeps FF5 size fixed.
    restricted = fit_factor_model(data, SPECIFICATIONS["FF5"][:3])
    comparison = pd.DataFrame(
        {
            name: {
                "Days": int(fit.nobs),
                "Daily alpha (bp)": fit.params["const"] * BPS,
                "Alpha p": fit.pvalues["const"],
                "R-squared": fit.rsquared,
                "Adjusted R-squared": fit.rsquared_adj,
            }
            for name, fit in {**fits, "FF5 without RMW and CMA": restricted}.items()
        }
    )
    joint = fits["FF5"].f_test("RMW = 0, CMA = 0")
    return fits, comparison, float(joint.pvalue)


def interpret_results(
    data: pd.DataFrame, fits: dict, comparison: pd.DataFrame, joint_p: float, scores: pd.DataFrame
) -> str:
    """Return a plain-English assessment of alpha, exposures, fit and held-out errors."""
    lines = ["Daily alpha is the intercept after accounting for the model's factor exposures."]
    for name in ("FF3", "FF5"):
        model = fits[name]
        p = model.pvalues["const"]
        significance = "significant" if p < 0.05 else "not significant"
        lines.append(
            f"{name} alpha was {model.params['const'] * BPS:+.2f} bp/day "
            f"(p = {p:.4g}), {significance} at 5%."
        )
    scaled = (data[FF3].std() * fits["FF3"].params[FF3]).abs().sort_values(ascending=False)
    lines.append(classify_portfolio_style(fits["FF3"]))
    lines.append(
        "Absolute fitted changes for a one-standard-deviation factor move, other factors fixed:"
    )
    lines.append(", ".join(f"{key} {value * BPS:.1f} bp" for key, value in scaled.items()))
    r2 = comparison.loc["R-squared"]
    lines.append(
        f"FF5 minus FF3: {100 * (r2['FF5'] - r2['FF3']):+.3f} percentage points of in-sample R-squared. "
        "The two specifications also differ in their size factor."
    )
    lines.append(
        f"Holding FF5 size fixed, adding RMW and CMA improved R-squared by "
        f"{100 * (r2['FF5'] - r2['FF5 without RMW and CMA']):.3f} points "
        f"(joint HAC test p = {joint_p:.4g})."
    )
    rmse = scores["RMSE (bp)"]
    history, name = rmse.idxmin()
    lines.append(
        f"{name} ({history}) had the lowest held-out daily RMSE at {rmse.min():.2f} bp. "
        "This comparison uses realized same-day factors and does not forecast future returns."
    )
    return "\n".join(lines)


# Visualization
INK, STEEL, GRID = "#102D42", "#486477", "#DAE4E7"
TEAL, RUST, BLUE = "#007A70", "#B45028", "#275782"


def chart(title: str, subtitle: str, height: float = 5.3):
    """Return a figure and axes with shared typography, grid and space for two headings."""
    fig, ax = plt.subplots(figsize=(10.6, height))
    fig.subplots_adjust(left=0.09, right=0.965, bottom=0.13, top=1 - 1.03 / height)
    fig.text(0.04, 1 - 0.40 / height, title, fontsize=19, color=INK, weight="bold")
    fig.text(0.04, 1 - 0.73 / height, subtitle, fontsize=11.5, color=STEEL)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=8, colors=STEEL, labelsize=11)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.8)
    return fig, ax


def save_chart(fig, path: Path) -> None:
    """Save the supplied figure as a white-background PNG and release its memory."""
    fig.savefig(path, dpi=175, facecolor="white")
    plt.close(fig)


def year_axis(ax, dates: pd.DatetimeIndex) -> None:
    """Format a daily chart with a tick at the start of each sample year."""
    ax.set_xlim(dates[0].replace(month=1, day=1), dates[-1])
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def create_cumulative_return_chart(data: pd.DataFrame, output_path: Path) -> None:
    """Plot compounded total returns from aligned daily returns and save a labeled PNG."""
    growth = (1 + data[["Portfolio", "Market_Return"]]).cumprod() - 1
    fig, ax = chart(
        "Cumulative return",
        f"{data.index[0]:%b %Y} to {data.index[-1]:%b %Y}    /    Daily rebalancing, before trading costs",
    )
    fig.subplots_adjust(right=0.81)
    ax.axhline(0, color=STEEL, lw=0.9)
    for column, label, color in [
        ("Portfolio", "Portfolio", TEAL),
        ("Market_Return", "US market", BLUE),
    ]:
        series = growth[column]
        end = series.iloc[-1]
        ax.plot(series.index, series, lw=1.8, color=color)
        ax.scatter(series.index[-1], end, color=color, s=28, clip_on=False, zorder=3)
        ax.annotate(
            f"{label}\n{end:+.1%}",
            (series.index[-1], end),
            xytext=(10, 0),
            textcoords="offset points",
            color=color,
            weight="bold",
            va="center",
            size=12,
        )
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    year_axis(ax, data.index)
    save_chart(fig, output_path)


def create_rolling_beta_chart(data: pd.DataFrame, output_path: Path) -> None:
    """Save the rolling market beta of the supplied excess returns with a unit reference."""
    beta = rolling_beta(data).dropna()
    fig, ax = chart(
        f"Market beta over {ROLLING_WINDOW} trading days",
        f"Market-only regression    /    Range {beta.min():.2f} to {beta.max():.2f}"
        f"    /    Last estimate {beta.iloc[-1]:.2f}",
    )
    ax.axhline(1, lw=1.2, color=RUST, linestyle="--")
    ax.plot(beta.index, beta, color=BLUE, lw=1.8)
    ax.fill_between(beta.index, beta.to_numpy(), 1, color=BLUE, alpha=0.07)
    year_axis(ax, data.index)
    save_chart(fig, output_path)


def create_factor_bar_chart(summary: pd.DataFrame, output_path: Path) -> None:
    """Save FF3 slope estimates with robust 95% intervals using the coefficient table."""
    table = summary.loc[FF3]
    fig, ax = chart(
        "Three-factor exposures",
        f"OLS coefficients    /    Whiskers show 95% Newey-West intervals ({HAC_LAGS} lags)",
        height=4.9,
    )
    fig.subplots_adjust(left=0.17, right=0.95, bottom=0.16)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID)
    ax.axvline(0, color=STEEL, lw=1)
    for y, (_, row) in enumerate(table.iterrows()):
        value = row["Coefficient"]
        ax.barh(
            y,
            value,
            height=0.47,
            color=TEAL if value >= 0 else RUST,
            xerr=row["Upper 95%"] - value,
            capsize=6,
            ecolor=INK,
        )
        positive = value >= 0
        edge = row["Upper 95%"] if positive else row["Lower 95%"]
        ax.annotate(
            f"{value:+.3f}",
            (edge, y),
            xytext=(9 if positive else -9, 0),
            textcoords="offset points",
            color=INK,
            fontsize=12,
            weight="bold",
            va="center",
            ha="left" if positive else "right",
        )
    ax.set_yticks(range(3), ["Market   Mkt-RF", "Size   SMB", "Value   HML"])
    ax.margins(x=0.16, y=0.14)
    ax.invert_yaxis()
    save_chart(fig, output_path)


def create_actual_vs_fitted_chart(model: RegressionResultsWrapper, path: Path) -> None:
    """Save a scatter of observed and fitted FF3 excess returns on equal scales."""
    fitted = model.fittedvalues
    actual = fitted + model.resid
    fig, ax = chart(
        "Daily excess returns",
        f"Three-factor fit    /    {len(fitted):,} days    /    R-squared {model.rsquared:.2%}",
        height=6.1,
    )
    fig.subplots_adjust(bottom=0.18, left=0.12, right=0.95)
    ax.grid(axis="x", color=GRID)
    ax.scatter(fitted, actual, s=17, alpha=0.48, color=TEAL, edgecolors="none")
    # In-sample OLS with an intercept implies a slope of one and intercept of zero.
    extent = max(fitted.abs().max(), actual.abs().max()) * 1.08
    ax.plot(
        [-extent, extent], [-extent, extent], color=RUST, lw=1.4, label="OLS line (actual = fitted)"
    )
    ax.set(xlim=(-extent, extent), ylim=(-extent, extent))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Fitted excess return", color=INK, labelpad=8, fontsize=11)
    ax.set_ylabel("Actual excess return", color=INK, labelpad=8, fontsize=11)
    ax.legend(loc="upper left", frameon=False, fontsize=11, labelcolor=INK)
    save_chart(fig, path)


def create_validation_chart(annual: pd.DataFrame, path: Path) -> None:
    """Save yearly rolling-window RMSE and pooled results as a dot plot with a numeric key."""
    fig, ax = chart(
        "How well did prior exposures hold up?",
        f"Daily error in basis points (RMSE)    /    Prior {TRAIN_WINDOW} days, refit monthly    /    Lower is better",
        height=4.9,
    )
    fig.subplots_adjust(left=0.10, right=0.62, bottom=0.13, top=0.71)
    ax.grid(axis="x", color=GRID)
    y = np.arange(len(annual))
    ax.set_yticks(y, annual.index)
    ax.set_ylim(len(y) - 0.5, -0.5)
    ax.set_xlim(0, annual.max().max() * 1.08)
    ax.get_yticklabels()[-1].set_weight("bold")
    ax.axhline(len(y) - 1.5, color=STEEL, lw=0.9)
    for i, (name, color, marker) in enumerate(
        [("Market", STEEL, "s"), ("FF3", TEAL, "o"), ("FF5", RUST, "D")]
    ):
        ax.scatter(annual[name], y + (i - 1) * 0.24, c=color, marker=marker, s=47, zorder=3)
        x = 1.17 + 0.216 * i
        transform = ax.get_yaxis_transform()
        ax.scatter(
            x - 0.088, -0.78, c=color, marker=marker, transform=transform, clip_on=False, s=55
        )
        ax.text(
            x,
            -0.78,
            name,
            ha="center",
            va="center",
            transform=transform,
            weight="bold",
            size=11,
            color=color,
        )
        for j, value in enumerate(annual[name]):
            ax.text(
                x,
                j,
                f"{value:.2f}",
                ha="center",
                va="center",
                transform=transform,
                color=INK,
                size=12,
                weight="bold" if j == len(y) - 1 else "normal",
            )
    save_chart(fig, path)


def annual_scores(errors: pd.DataFrame) -> pd.DataFrame:
    """Return rolling-model RMSE by calendar year and pooled across all test days."""
    rolling = errors[f"{TRAIN_WINDOW} days"]
    annual = np.sqrt(rolling.pow(2).groupby(rolling.index.year).mean()) * BPS
    annual.loc["Pooled"] = score_errors(rolling)["RMSE (bp)"]
    return annual


def compare_rolling_errors(errors: pd.DataFrame) -> float:
    """Return a paired HAC p-value for equal mean squared FF3 and FF5 daily errors."""
    rolling = errors[f"{TRAIN_WINDOW} days"] * BPS
    loss_difference = rolling["FF5"].pow(2) - rolling["FF3"].pow(2)
    test = sm.OLS(loss_difference, np.ones(len(rolling))).fit(
        cov_type="HAC", cov_kwds=HAC_OPTIONS, use_t=True
    )
    return float(test.pvalues.iloc[0])


def report(data: pd.DataFrame, output: Path) -> None:
    """Estimate the models from a complete panel, print results and save tables and plots."""
    print(
        f"\n{len(data):,} daily returns from {data.index[0]:%Y-%m-%d} to {data.index[-1]:%Y-%m-%d}"
    )
    fits, comparison, joint_p = compare_models(data)
    summary = pd.concat(
        {key: build_coefficient_summary(model) for key, model in fits.items()},
        names=["Model", "Term"],
    )
    print("\nModel estimation and 5-factor extension")
    print(comparison.to_string(float_format="{:.6g}".format))
    print("\nDaily alpha in decimals, slopes in return per unit factor return")
    display = summary.copy()
    display["p"] = display["p"].map(lambda p: "<0.0001" if p < 0.0001 else f"{p:.4f}")
    print(display.to_string(float_format="{:.6g}".format))

    errors = walk_forward(data, TEST_START, TRAIN_WINDOW)
    scores = score_errors(errors)
    annual = annual_scores(errors)
    paired_p = compare_rolling_errors(errors)
    print(
        f"\nValidation on {len(errors):,} days from {errors.index[0]:%Y-%m-%d} to {errors.index[-1]:%Y-%m-%d}"
    )
    print(scores.to_string(float_format="{:.3f}".format))
    print(f"\nTrailing {TRAIN_WINDOW}-day fits, daily RMSE in basis points")
    print(annual.to_string(float_format="{:.2f}".format))
    print(f"Paired test of equal FF3 and FF5 mean squared errors (HAC p = {paired_p:.4g})")

    growth = (1 + data[["Portfolio", "Market_Return"]]).prod() - 1
    print(
        f"\nCumulative returns: portfolio {growth['Portfolio']:.2%}, market {growth['Market_Return']:.2%}"
    )
    output.mkdir(parents=True, exist_ok=True)
    tests = pd.DataFrame(
        {
            "Null hypothesis": [
                "FF5 RMW and CMA both zero",
                "Equal rolling FF3 and FF5 mean squared errors",
            ],
            "Start": [data.index[0], errors.index[0]],
            "End": [data.index[-1], errors.index[-1]],
            "Days": [len(data), len(errors)],
            "HAC lags": [HAC_LAGS, HAC_LAGS],
            "p": [joint_p, paired_p],
        }
    )
    tests.to_csv(output / "tests.csv", index=False, float_format="%.9g")
    comparison.to_csv(output / "model_comparison.csv", index_label="Metric", float_format="%.9g")
    summary.to_csv(output / "coefficients.csv", float_format="%.9g")
    scores.to_csv(output / "validation.csv", float_format="%.6f")
    annual.to_csv(output / "annual_rmse_bp.csv", index_label="Year", float_format="%.6f")
    create_cumulative_return_chart(data, output / "cumulative_portfolio_vs_market.png")
    create_rolling_beta_chart(data, output / "rolling_60_day_market_beta.png")
    create_factor_bar_chart(summary.loc["FF3"], output / "three_factor_coefficients.png")
    create_actual_vs_fitted_chart(fits["FF3"], output / "actual_vs_fitted_excess_returns.png")
    create_validation_chart(annual, output / "validation_rmse.png")
    print(f"Saved charts and tables to {output}")

    print("\nInterpretation")
    print(interpret_results(data, fits, comparison, joint_p, scores))
    if paired_p >= 0.05:
        print(
            "The paired test could not distinguish the two rolling models' mean squared errors at 5%."
        )


def main() -> None:
    """Fetch the configured portfolio and generate all results in the project output folder."""
    plt.switch_backend("Agg")
    data = collect_sample(TICKERS, START_DATE, END_DATE)
    report(data, OUTPUT_DIR)


if __name__ == "__main__":
    main()
