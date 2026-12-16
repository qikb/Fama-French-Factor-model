# Fama-French factor models for a ten-stock portfolio

How much do size, value, profitability and investment help explain the daily returns of ten large US stocks?

**Size and value made the biggest difference.** On 1,005 trading days from 2021 through 2024, the rolling three-factor model (FF3) cut daily root mean squared error by **28%** compared with a market-only regression. The five-factor model (FF5) finished within one basis point of FF3. I would use FF3 as the simpler baseline for this portfolio.

![Annual and pooled daily errors for the three rolling models. FF3 had the lowest pooled RMSE at 36.29 basis points.](output/validation_rmse.png)

## How I tested the models

I assigned **10% each** to AAPL, MSFT, JPM, GS, BAC, XOM, CVX, JNJ, UNH and AMZN at the start of every trading day. The sample covers **January 2, 2019 through December 31, 2024**, with 1,510 daily returns. The December 31, 2018 close supplies the starting price for the first return.

I used 2019 and 2020 as the initial history. Before each of the next 48 months, I estimated each model twice, using either all prior observations or the latest 252 trading days. I kept those coefficients fixed through the month and applied them to each day's **realized** factor returns. The residual is the day's actual excess return minus the fitted excess return.

This tests how well past exposures explain subsequent returns once the factors are known. It cannot tell us tomorrow's return.

| Model | All prior days, RMSE | Last 252 days, RMSE | Last 252 days, MAE |
|:--|--:|--:|--:|
| Market only | 54.61 | 50.72 | 38.82 |
| FF3 | 37.75 | **36.29** | **28.12** |
| FF5 | 38.07 | 36.94 | 28.41 |

Errors are in basis points per day. One basis point is 0.01 percentage points. Root mean squared error (RMSE) gives more weight to large misses than mean absolute error (MAE).

FF5 had lower rolling RMSE in 2021 and 2022. FF3 had lower error in 2023 and 2024. Across all four years, a paired test of the daily squared error differences gave **p = 0.170**. The evidence is too weak to conclude that either rolling model consistently fits better.

[Validation scores](output/validation.csv) · [Yearly errors](output/annual_rmse_bp.csv) · [Statistical tests](output/tests.csv)

## What the full sample shows

I regressed the portfolio's daily return minus the risk-free rate on each set of factors using ordinary least squares with an intercept. The table uses the same 1,510 days for every model.

| Model | Daily alpha (bp) | Alpha p-value | R² | Adjusted R² |
|:--|--:|--:|--:|--:|
| Market only | +1.59 | 0.208 | 84.27% | 84.26% |
| FF3 | +1.44 | 0.129 | 91.87% | 91.85% |
| FF5 | +1.64 | 0.089 | 91.80% | 91.78% |

Alpha is the estimated daily excess return when all factor returns are zero. The FF3 estimate has a 95% confidence interval of **−0.42 to +3.30 bp per day**. Neither FF3 nor FF5 provides enough evidence to distinguish alpha from zero at the 5% level. The estimates use [Newey-West standard errors](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.get_robustcov_results.html) with five trading-day lags to allow for changing volatility and short-term serial correlation.

### Why can five factors explain slightly less?

Kenneth French's [three-factor series](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/f-f_factors.html) builds the size factor (SMB) from portfolios sorted by size and book-to-market. The [five-factor series](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/f-f_5_factors_2x3.html) also uses profitability and investment sorts to construct SMB. Switching between the official files changes an existing input.

To isolate the two additional factors, I ran FF5 again without profitability (RMW) and investment (CMA), keeping its SMB series fixed. Adding the two factors raised R² from **91.720% to 91.803%**. Their coefficients were jointly significant (p = 0.014), but they explained only **0.083 percentage points** more variation in this sample.

[Full model comparison](output/model_comparison.csv) · [Coefficients, standard errors and confidence intervals](output/coefficients.csv)

## Portfolio exposures

![Three-factor coefficients with 95% confidence intervals for market, size and value.](output/three_factor_coefficients.png)

| FF3 factor | Loading | Interpretation with the other factors held fixed |
|:--|--:|:--|
| Market excess return (Mkt-RF) | +1.010 | A one percentage point rise in the market's excess return corresponded to about a one percentage point rise in the portfolio's excess return. |
| Small minus big (SMB) | −0.182 | The portfolio tended to lag when smaller companies outperformed larger ones. |
| High minus low book-to-market (HML) | +0.337 | The portfolio tended to gain when value stocks outperformed growth stocks. |

The market had the largest exposure after accounting for each factor's volatility. A one-standard-deviation move in the market factor corresponded to a fitted change of **131 bp** in absolute terms, compared with **36 bp** for value and **13 bp** for size.

### Market sensitivity changed over time

![Sixty-day market beta ranged from 0.43 to 1.29 and ended at 0.85.](output/rolling_60_day_market_beta.png)

The short-window beta fell as low as 0.43 in July 2024. Each point divides the trailing 60-day covariance of portfolio and market excess returns by the variance of market excess returns. This estimate uses the market alone. The full-sample FF3 beta also controls for size and value.

### Return and risk-adjusted performance

![The daily equal-weight portfolio gained 212.4% and the US market gained 156.5% over six years.](output/cumulative_portfolio_vs_market.png)

The portfolio gained **212.4%** before trading costs, compared with **156.5%** for the broad US market. The market series adds the risk-free rate back to Mkt-RF. The gap in compounded returns includes the portfolio's factor exposures, which helps explain why a large return gap can coexist with an uncertain alpha estimate.

### Where the model missed

![Daily observed and fitted FF3 excess returns, including the large moves in March 2020.](output/actual_vs_fitted_excess_returns.png)

Each point represents one day. Its vertical distance from the line is the size of the residual. The largest daily moves occurred in March 2020. With an intercept, the in-sample regression of actual on fitted returns has slope one by construction. The monthly test above is the better check on whether the exposures carry forward.

## Run locally

From the repository root on macOS or Linux, use a virtual environment with Python 3.9 through 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fama_french_model.py
```

Run the offline checks with `python -m unittest -v`. On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell.

The [script](fama_french_model.py) downloads adjusted closing prices through [yfinance](https://github.com/ranaroussi/yfinance) and daily US factors from the [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) through pandas-datareader. It checks every stock and both trading calendars before computing returns. It writes five charts and five CSVs to [output](output/) beside the script. The saved results use the December 2026 download. Provider revisions can change later runs.

To try another portfolio, edit `TICKERS`, `START_DATE`, `END_DATE` and `TEST_START` near the top of the script. Leave at least 252 trading days before the first test month.

**Limitations.** The ten stocks were selected retrospectively, so survivorship and selection bias are possible. The analysis assumes daily rebalancing without fees, spreads or taxes. The overlapping training windows share much of their history, and the test covers only four years.
