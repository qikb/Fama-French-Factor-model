"""Offline checks for the daily factor analysis. Run with python -m unittest."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import fama_french_model as ff


def sample_data() -> pd.DataFrame:
    """Return a reproducible panel with separate FF3 and FF5 size series for offline tests."""
    rng = np.random.default_rng(2024)
    dates = pd.bdate_range("2019-01-01", "2020-04-30")
    data = pd.DataFrame(
        rng.normal(0, 0.01, (len(dates), 6)), index=dates, columns=ff.FF5 + ["SMB5"]
    )
    data["Excess_Portfolio"] = (
        0.0001 + data[ff.FF3] @ [1.1, -0.2, 0.35] + rng.normal(0, 0.001, len(dates))
    )
    return data


class DataTests(unittest.TestCase):
    """Check inclusive boundaries and equal weighting using mocked provider responses."""

    def test_first_and_last_returns(self):
        """Use simulated provider data to check the prior close, factor units and both boundaries."""
        dates = pd.to_datetime(["2018-12-31", "2019-01-02", "2019-01-03"])
        three = pd.DataFrame({"Mkt-RF": 1, "SMB": 2, "HML": 3, "RF": 0.01}, index=dates)
        five = three.assign(SMB=4, RMW=5, CMA=6)
        close = pd.DataFrame({"A": [100, 110, 99], "B": [200, 200, 220]}, index=dates)
        prices = pd.concat({"Close": close, "Volume": close * 10}, axis=1)
        with (
            patch.object(ff, "DailyFactorReader") as reader,
            patch.object(ff.yf, "download", return_value=prices) as yahoo,
        ):
            reader.return_value.read.side_effect = [{0: three}, {0: five}]
            result = ff.collect_sample(["A", "B"], "2019-01-01", "2019-01-03")
        self.assertEqual(yahoo.call_args.kwargs["start"], "2018-12-31")
        self.assertEqual(yahoo.call_args.kwargs["end"], "2019-01-04")
        self.assertTrue(yahoo.call_args.kwargs["auto_adjust"])
        self.assertEqual(reader.call_args_list[0].kwargs["start"], "2018-12-22")
        self.assertEqual(reader.call_args_list[1].kwargs["start"], "2018-12-31")
        for call in reader.call_args_list:
            self.assertEqual(call.kwargs["end"], "2019-01-03")
        self.assertTrue(result.index.equals(dates[1:]))
        np.testing.assert_allclose(result["Portfolio"], [0.05, 0], atol=1e-14)
        np.testing.assert_allclose(result["Excess_Portfolio"], [0.0499, -0.0001])
        np.testing.assert_allclose(result["Market_Return"], 0.0101)
        np.testing.assert_allclose(result["SMB"], 0.02)
        np.testing.assert_allclose(result["SMB5"], 0.04)

    def test_incomplete_portfolio(self):
        """Verify that a bad price fails explicitly instead of shifting weight to another stock."""
        prices = pd.DataFrame(
            {"A": [100, 99], "B": [100, np.nan]}, index=pd.date_range("2020-01-01", periods=2)
        )
        with self.assertRaisesRegex(ValueError, "2020-01-02 for B"):
            ff.calculate_equal_weighted_returns(prices)

    def test_missing_session(self):
        """Reject missing trading sessions that would otherwise create a multi-day return."""
        daily = sample_data().iloc[:4].assign(RF=0.0001)
        with self.assertRaisesRegex(ValueError, "Trading calendars"):
            ff.align_portfolio_and_factors(daily.drop(daily.index[1]), daily, daily)
        with self.assertRaisesRegex(ValueError, "factor files"):
            ff.align_portfolio_and_factors(daily, daily, daily.iloc[1:])


class EstimationTests(unittest.TestCase):
    """Check regression coefficients, robust inference, rolling slopes and forward validation."""

    def test_ols_and_factor_choice(self):
        """Compare both fits to independent least squares with each model's own size factor."""
        data = sample_data()
        fits, comparison, p = ff.compare_models(data)
        for name, size in (("FF3", "SMB"), ("FF5", "SMB5")):
            columns = ["Mkt-RF", size, "HML"] + (["RMW", "CMA"] if name == "FF5" else [])
            x = np.column_stack((np.ones(len(data)), data[columns]))
            expected = np.linalg.lstsq(x, data["Excess_Portfolio"], rcond=None)[0]
            np.testing.assert_allclose(fits[name].params, expected)
            self.assertEqual(fits[name].cov_type, "HAC")
        self.assertTrue(0 <= p <= 1)
        self.assertGreaterEqual(
            comparison.loc["R-squared", "FF5"],
            comparison.loc["R-squared", "FF5 without RMW and CMA"],
        )

    def test_rolling_beta(self):
        """Verify the first complete 60-day slope against a single-factor regression."""
        data = sample_data()
        beta = ff.rolling_beta(data, 60)
        self.assertTrue(beta.iloc[:59].isna().all())
        expected = np.polyfit(data["Mkt-RF"].iloc[:60], data["Excess_Portfolio"].iloc[:60], 1)[0]
        self.assertAlmostEqual(beta.iloc[59], expected)

    def test_monthly_freeze(self):
        """Shock one test day and verify all six models keep their coefficients through month end."""
        data = sample_data()
        start = "2020-02-01"
        errors = ff.walk_forward(data, start, ff.TRAIN_WINDOW)
        self.assertEqual(errors.shape, (len(data.loc[start:]), 6))
        shocked = data.copy()
        shocked.loc[errors.index[0], "Excess_Portfolio"] += 0.1
        change = ff.walk_forward(shocked, start, ff.TRAIN_WINDOW) - errors
        np.testing.assert_allclose(change.iloc[0], 0.1)
        np.testing.assert_allclose(change.loc["2020-02"].iloc[1:], 0, atol=1e-12)
        self.assertGreater(change.loc["2020-03"].abs().to_numpy().max(), 0)
        training = data.loc[:"2020-01"].tail(252)
        model = ff.fit_factor_model(training, ff.FF3)
        first = data.loc[errors.index[0]]
        fitted = model.params["const"] + first[ff.FF3] @ model.params[ff.FF3]
        self.assertAlmostEqual(
            errors[("252 days", "FF3")].iloc[0], first["Excess_Portfolio"] - fitted
        )

    def test_error_units(self):
        """Check return-to-basis-point conversion and separate squared and absolute errors."""
        errors = pd.DataFrame({"model": [-0.0003, 0.0004]})
        scores = ff.score_errors(errors)
        self.assertAlmostEqual(scores.loc["model", "RMSE (bp)"], np.sqrt(12.5))
        self.assertAlmostEqual(scores.loc["model", "MAE (bp)"], 3.5)


if __name__ == "__main__":
    unittest.main()
