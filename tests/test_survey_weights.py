"""robustness.survey_weights estimators on synthetic input (Task 4)."""
import numpy as np
import pandas as pd

from analysis.dimension.dimensions import pairwise_cov
from robustness.survey_weights import load_main, pr_erank, to_sparse, weighted_pairwise_cov, weighted_pearson


def _data(n=300, k=4, seed=0, missing=0.2):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, k)) @ rng.normal(size=(k, k)) + 3.0
    X[rng.random((n, k)) < missing] = np.nan
    X[0, 0] = 0.0                       # an observed zero stays an observation
    return X, rng.integers(1, 4, n)


def test_weighted_pearson_unit_and_integer_weights():
    X, w = _data()
    x, y = X[:, 0], X[:, 1]
    ok = np.isfinite(x) & np.isfinite(y)
    assert np.isclose(weighted_pearson(x, y), np.corrcoef(x[ok], y[ok])[0, 1], atol=1e-12)
    assert np.isclose(weighted_pearson(x, y, np.ones_like(x)), np.corrcoef(x[ok], y[ok])[0, 1], atol=1e-12)
    rep = np.repeat(np.arange(len(x)), w)
    xr, yr = x[rep], y[rep]
    okr = np.isfinite(xr) & np.isfinite(yr)
    assert np.isclose(weighted_pearson(x, y, w), np.corrcoef(xr[okr], yr[okr])[0, 1], atol=1e-12)
    # scale of the weights does not matter
    assert np.isclose(weighted_pearson(x, y, 7.3 * w), weighted_pearson(x, y, w), atol=1e-12)


def test_weighted_cov_unit_weights_equal_pairwise_cov():
    X, _ = _data()
    M, B = to_sparse(X)
    assert M.nnz == np.isfinite(X).sum()
    ref = pairwise_cov(M, B)
    assert np.allclose(weighted_pairwise_cov(X), ref, atol=1e-12)
    assert np.allclose(weighted_pairwise_cov(X, np.ones(len(X))), ref, atol=1e-12)


def test_weighted_cov_integer_weights_equal_duplicated_rows():
    X, w = _data(seed=1)
    rep = np.repeat(np.arange(len(X)), w)
    M, B = to_sparse(X[rep])
    assert np.allclose(weighted_pairwise_cov(X, w, normalize=False), pairwise_cov(M, B), atol=1e-10)
    # survey weights are rescaled to mean 1 first, so their scale does not matter
    assert np.allclose(pr_erank(X, w), pr_erank(X, 5.0 * w), atol=1e-12)


def test_weighted_cov_direction_free():
    X, w = _data(seed=2)
    Y = X.copy()
    Y[:, 1] = 6.0 - Y[:, 1]
    a = np.linalg.eigvalsh(weighted_pairwise_cov(X, w))
    b = np.linalg.eigvalsh(weighted_pairwise_cov(Y, w))
    assert np.allclose(a, b, atol=1e-10)


def test_load_main_requires_weight(tmp_path):
    df = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [2.0, 1.0, np.nan]})
    df.to_stata(tmp_path / "x.dta", write_index=False)
    try:
        load_main(str(tmp_path / "x.dta"), ["A", "B"], "W")
    except SystemExit as e:
        assert "no weight column 'W'" in str(e)
    else:
        raise AssertionError("missing weight column not caught")
    df.assign(W=[1.0, 0.0, 2.0]).to_stata(tmp_path / "y.dta", write_index=False)
    X, w, dropped = load_main(str(tmp_path / "y.dta"), ["A", "B"], "W")
    assert dropped == 1 and len(X) == 2 and list(w) == [1.0, 2.0]
