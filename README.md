# Fama-French Factor Model Analysis

## The Objective
I used Python to compare the Fama–French three-factor and five-factor models on the same ten stocks. The script averages the individual stocks' daily returns, subtracts the risk-free rate, and fits both models using ordinary least squares. My question was how much the two extra factors help explain day-to-day changes in the portfolio's excess return.

## The Factors (Plain English)
* **Market (Mkt-RF)** measures the market return above the risk-free rate. The estimated coefficient on this factor is the portfolio's market beta.
* **Size (SMB)** measures the return difference between small and large companies.
* **Value (HML)** measures the return difference between stocks with high and low book-to-market ratios.
* **Profitability (RMW)** compares firms with robust and weak operating profitability.
* **Investment (CMA)** compares firms that invest conservatively with firms that invest aggressively.

## Visual Analytics

### 1. Factor Exposure (Loadings)
The bars show the estimated three-factor loadings. The intervals show the uncertainty around each estimate.
![3-Factor Coefficients](output/three_factor_coefficients.png)

### 2. In-sample fit (actual vs. fitted)
Each point compares a day's observed excess return with the fitted return for the same day. The difference between the two is the residual.
![Actual vs Fitted](output/actual_vs_fitted_excess_returns.png)

### 3. Historical Performance
The cumulative return of the analyzed portfolio compared against the broader market over the observation period. 
![Cumulative Return](output/cumulative_portfolio_vs_market.png)

## Reading the sample results
In the saved example, the three-factor model explained about 87% of the variation in daily excess returns (R² = 0.8698). That measures how closely the model fit this sample. Forecasting accuracy would require a separate test on new data.

* **Market beta (0.965)** — Holding size and value constant, a one-percentage-point increase in the market's excess return was associated with a 0.965-percentage-point increase in the portfolio's excess return.
* **Size loading (−0.155)** — The negative estimate suggests that the portfolio behaved more like large-cap stocks in this sample.
* **Value loading (0.339)** — The positive estimate suggests that the portfolio tended to do better when value stocks outperformed growth stocks, holding the other factors constant.
* **Daily alpha (0.000089)** — The estimated intercept is about 0.89 basis points per day. With a p-value of 0.467, the sample provides insufficient evidence to distinguish alpha from zero at the 5% level. The estimate still leaves uncertainty about the true alpha.

**What did the extra factors add?** Adding profitability and investment increased R² by 0.002, or 0.2 percentage points. The simpler model captured almost as much variation for these stocks over this period. I would repeat the comparison on a different portfolio or time period before generalizing.

## Limitations and Dynamic Risk

* **Changing market exposure.** The chart estimates beta in rolling 60-trading-day windows using the covariance of portfolio and market excess returns divided by the variance of market excess returns. This calculation uses only the market factor, while the full-sample regression also controls for size and value. Short windows also produce noisier estimates.
![Rolling 60-Day Beta](output/rolling_60_day_market_beta.png)

* **Stock selection.** Choosing today's companies for a historical comparison can introduce survivorship bias.
* **Omitted factors.** Neither specification includes momentum. Other risks and company-specific events can also affect returns.

## Usage
1. Clone the repository and open its root directory.
2. Install the dependencies with `python -m pip install -r requirements.txt`.
3. Run `python fama_french_model.py` to print the regression results and save the charts in `output/`.
