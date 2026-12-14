"""Statistical testing for repeated k-fold CV results."""
from __future__ import annotations
import numpy as np
from scipy import stats as sps
from statsmodels.stats.multitest import multipletests


def nadeau_bengio_t(diff: np.ndarray, n_train: int, n_test: int):
    """Corrected resampled paired t-test (Nadeau & Bengio, 2003) for repeated CV.
    Plain paired t-tests over CV folds are anti-conservative because training sets overlap."""
    diff = np.asarray(diff, float)
    k = len(diff)
    var = diff.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = diff.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    p = 2 * sps.t.sf(abs(t), df=k - 1)
    return float(t), float(p)


def holm(pvals):
    return multipletests(pvals, method="holm")[1] if len(pvals) else np.array([])


def friedman(matrix: np.ndarray):
    """matrix: blocks x treatments. Returns (statistic, p) and mean ranks (higher metric = better)."""
    if matrix.shape[1] < 3:
        return np.nan, np.nan, None
    stat, p = sps.friedmanchisquare(*[matrix[:, j] for j in range(matrix.shape[1])])
    ranks = sps.rankdata(-matrix, axis=1).mean(axis=0)
    return float(stat), float(p), ranks
