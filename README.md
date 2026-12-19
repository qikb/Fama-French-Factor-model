# Fama-French models for a ten-stock portfolio

If my portfolio went up on a day when the whole market went up, how much did the stocks I picked matter? I started with the market alone, then tested whether it helped to know which types of companies had a good day.

**Adding company size and value cut the daily error by 28%.** Adding profitability and investment barely changed the result. For these ten stocks, I'd start with the three-factor model.

![Across the four test years, daily error was 50.72 basis points for the market, 36.29 for three factors and 36.94 for five.](output/test-errors.png)

## What I compared

I put 10% each in AAPL, MSFT, JPM, GS, BAC, XOM, CVX, JNJ, UNH and AMZN and reset those weights daily. The sample covers 1,510 trading days from January 2, 2019 through December 31, 2024. I used the December 31, 2018 closing prices to calculate the first day's return.

A factor is a way to measure a pattern across stocks. For example, the size factor is positive on a day when small companies beat large ones, on average.

| Model | What it uses | Daily error using all prior days | Daily error using the last 252 days |
|:--|:--|--:|--:|
| Market | Market return above the risk-free rate | 54.61 | 50.72 |
| Three factors (FF3) | Market, size and value | 37.75 | **36.29** |
| Five factors (FF5) | Market, size, value, profitability and investment | 38.07 | 36.94 |

I measured errors in basis points. One basis point is 0.01 percentage points, so 36.29 is about 0.36 percentage points. The measure I used, root mean squared error, gives extra weight to big misses.

I used 2019 and 2020 as starting history. At the start of each month from 2021 through 2024, I estimated how closely the portfolio moved with each factor using only earlier days. I kept those estimates fixed for the month and plugged in each day's actual factor returns. **This explains a day after it happens. It doesn't predict tomorrow's return.**

Five factors did better in 2021 and 2022. Three did better in 2023 and 2024. Over all 1,005 test days the difference was too small to call a clear winner (p = 0.170).

[Scores](output/validation.csv) · [Year-by-year results](output/annual_rmse_bp.csv) · [Statistical tests](output/tests.csv)

## What the portfolio behaved like

![Three-factor estimates and 95% confidence intervals. Market was 1.010, size was negative 0.182 and value was positive 0.337.](output/factor-exposures.png)

Holding the other factors fixed, a one percentage point increase in the market's return above the risk-free rate lined up with about a one-point increase for the portfolio. That's the **market beta** of 1.01.

The negative size number makes sense given the companies I chose. The portfolio tended to lag when small stocks beat large ones. The positive value number means it tended to do better when value stocks beat growth stocks.

![The 60-day market beta ranged from 0.43 to 1.29 and ended at 0.85.](output/market-sensitivity.png)

The six-year average hides some big changes. In July 2024, the estimate based on the previous 60 trading days fell to 0.43. This shorter calculation uses the market alone, so it answers a slightly different question from the three-factor model.

## Did the portfolio beat the market?

![The portfolio gained 212.4% over six years before costs, compared with 156.5% for the market.](output/portfolio-growth.png)

Yes, before costs. But a higher ending balance doesn't tell me whether there was a consistent extra return after accounting for the risks I took.

I fit each model again using all six years. **Alpha** is the daily return above the risk-free rate that the model estimates when all its factors are zero. **R²** is the share of daily variation the model explains.

| Model | Daily alpha (basis points) | Alpha p-value | R² | Adjusted R² |
|:--|--:|--:|--:|--:|
| Market | +1.59 | 0.208 | 84.27% | 84.26% |
| FF3 | +1.44 | 0.129 | 91.87% | 91.85% |
| FF5 | +1.64 | 0.089 | 91.80% | 91.78% |

The three-factor estimate has a 95% confidence interval from −0.42 to +3.30 basis points a day. That includes zero. Neither factor model clears the 5% significance threshold for alpha.

![Each dot compares the return the model explained with the actual return that day. The largest moves came in March 2020.](output/daily-fit.png)

A dot on the line is an exact match. The chart uses the same days I used to fit the model, so I put more weight on the separate monthly test above.

<details>
<summary>Why did five factors explain slightly less?</summary>

Kenneth French calculates size differently in the [three-factor file](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/f-f_factors.html) and the [five-factor file](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/f-f_5_factors_2x3.html). I tried keeping the five-factor version of size in both models. Adding profitability and investment then raised R² from 91.720% to 91.803%. The joint test gave p = 0.014, but the improvement was only 0.083 percentage points.

The regressions use ordinary least squares with an intercept. I used Newey-West standard errors with five trading-day lags to allow for changes in volatility and links between nearby days.

[Model comparison](output/model_comparison.csv) · [Coefficients and confidence intervals](output/coefficients.csv)

</details>

## Run it

Use Python 3.9 to 3.12. From the project folder on macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fama_french_model.py
python -m unittest -v
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1`. The [script](fama_french_model.py) downloads adjusted prices through [yfinance](https://github.com/ranaroussi/yfinance) and daily US factors from the [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). It writes its own charts and CSVs to [output](output/). The figures here use the saved December 2026 sample. Data providers may revise their series.

To try a different sample, change `TICKERS`, `START_DATE`, `END_DATE` and `TEST_START`. Leave at least 252 trading days before the first test month.

I picked the stocks after the fact and left out trading costs and taxes. The four test years share much of the same training history. I'd want to try other portfolios and periods before generalizing.
