"""Right-censored Poisson demand: a day that ended out of stock only shows that demand D >= sales y."""

import numpy as np
from scipy.special import gammaln
from scipy.stats import poisson

CAP = 5.0  # an imputed label never exceeds this multiple of the model rate (but never goes below the sales)
MIN_RATE = 1e-9


def expected_demand(y: np.ndarray, mu: np.ndarray, cap: float = CAP) -> np.ndarray:
    """E[D | D >= y] for D ~ Poisson(mu), equal to mu * P(D >= y - 1) / P(D >= y)."""
    y = np.asarray(y, dtype=float)
    mu = np.maximum(np.asarray(mu, dtype=float), MIN_RATE)
    with np.errstate(over="ignore", invalid="ignore"):
        ratio = np.exp(poisson.logsf(y - 2, mu) - poisson.logsf(y - 1, mu))
    value = np.where(y <= 0, mu, mu * ratio)
    value = np.where(np.isfinite(value), value, y)
    return np.maximum(np.minimum(value, cap * mu), y)


def censored_poisson_nll(y: np.ndarray, mu: np.ndarray, censored: np.ndarray) -> float:
    """Mean negative log-likelihood; censored rows contribute -log P(D >= y)."""
    y = np.asarray(y, dtype=float)
    mu = np.maximum(np.asarray(mu, dtype=float), MIN_RATE)
    observed = y * np.log(mu) - mu - gammaln(y + 1)
    censored_ll = poisson.logsf(y - 1, mu)
    return float(-np.mean(np.where(censored, censored_ll, observed)))


def imputed_labels(y: np.ndarray, mu: np.ndarray, censored: np.ndarray, cap: float = CAP) -> np.ndarray:
    """Observed sales, with the expected demand replacing the sales of out-of-stock days."""
    return np.where(censored, expected_demand(y, mu, cap), y)
