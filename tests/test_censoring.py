import unittest

import numpy as np
from scipy.stats import poisson

import lightgbm as lgb

from abcml.training import censoring


class ExpectedDemandTests(unittest.TestCase):
    def test_matches_monte_carlo_and_basic_properties(self):
        rng = np.random.default_rng(0)
        for mu, y in ((0.7, 1), (2.0, 3), (5.0, 2), (5.0, 8), (0.3, 2)):
            draws = rng.poisson(mu, 2_000_000)
            truth = draws[draws >= y].mean()
            self.assertAlmostEqual(float(censoring.expected_demand(y, mu, cap=1e9)), truth, delta=0.02 * truth + 0.01)
        self.assertEqual(float(censoring.expected_demand(0, 1.7)), 1.7)
        mu = np.array([0.5, 3.0, 10.0, 0.01])
        y = np.array([0, 4, 12, 3])
        value = censoring.expected_demand(y, mu)
        self.assertTrue((value >= y).all())
        self.assertTrue((value <= np.maximum(censoring.CAP * mu, y)).all())

    def test_nll_matches_hand_computation(self):
        y, mu = np.array([2.0, 1.0, 0.0]), np.array([1.5, 0.8, 2.0])
        censored = np.array([False, True, False])
        expected = -np.mean([poisson.logpmf(2, 1.5), np.log(poisson.sf(0, 0.8)), poisson.logpmf(0, 2.0)])
        self.assertAlmostEqual(censoring.censored_poisson_nll(y, mu, censored), float(expected))
        self.assertTrue(np.isfinite(censoring.censored_poisson_nll(y, np.array([0.0, 0.0, 0.0]), censored)))

    def test_em_recovers_the_rate_that_dropping_censored_days_misses(self):
        rng = np.random.default_rng(1)
        rate, stock = 3.0, 3
        demand = rng.poisson(rate, 300_000)
        sold = np.minimum(demand, stock)
        censored = demand >= stock  # ended out of stock
        dropped = sold[~censored].mean()
        mu = dropped
        for _ in range(60):
            labels = censoring.imputed_labels(sold, np.full(len(sold), mu), censored, cap=1e9)
            mu = labels.mean()
        self.assertLess(abs(mu - rate), 0.05)
        self.assertGreater(abs(dropped - rate), 0.5)


class FitCensoredTests(unittest.TestCase):
    def test_custom_metric_equals_the_likelihood_of_the_predictions(self):
        rng = np.random.default_rng(2)
        n, f = 6000, 6
        x = rng.normal(size=(n, f)).astype(np.float32)
        mu = np.exp(0.3 * x[:, 0])
        baseline = np.full(n, 1.0)
        y = rng.poisson(mu).astype(float)
        censored = rng.random(n) < 0.1
        # Metric plumbing is checked with a plain Dataset; fit_censored itself is tied to the real feature schema.
        data = lgb.Dataset(x, label=y, init_score=np.log(baseline))
        seen = {}

        def feval(predictions, dataset):
            seen["value"] = censoring.censored_poisson_nll(dataset.get_label(), predictions, censored)
            return "m", seen["value"], False

        booster = lgb.train({"objective": "poisson", "metric": "None", "verbose": -1, "num_leaves": 7, "min_data_in_leaf": 20},
                            data, 5, valid_sets=[data], valid_names=["valid"], feval=feval)
        direct = censoring.censored_poisson_nll(y, np.exp(booster.predict(x, raw_score=True) + np.log(baseline)), censored)
        self.assertAlmostEqual(seen["value"], direct, places=6)


if __name__ == "__main__":
    unittest.main()
