"""Pairwise-available covariance (SI S2.3; SPEC Task 0)."""
import numpy as np
import pytest
from scipy import sparse

from analysis.dimension import spectral_bootstrap as sb
from analysis.dimension.dimensions import pairwise_cov, pairwise_cov_eigendecomp


def _dense(n=300, L=6, seed=0, loc=3.0):
    rng = np.random.default_rng(seed)
    return loc + rng.normal(size=(n, L)) @ rng.normal(size=(L, L))


def _sparse(X, missing=0.4, seed=1):
    rng = np.random.default_rng(seed)
    X = X.copy()
    X[rng.random(X.shape) < missing] = np.nan
    r, c = np.where(np.isfinite(X))
    return sparse.csr_matrix((X[r, c], (r, c)), shape=X.shape), X


def test_complete_data_equals_np_cov():
    X = _dense()
    S = sparse.csr_matrix(X)
    np.testing.assert_allclose(pairwise_cov(S), np.cov(X, rowvar=False), rtol=1e-10, atol=1e-12)


def test_matches_definition_with_missing_data():
    S, Xn = _sparse(_dense(seed=2))
    mu = np.nanmean(Xn, axis=0)
    L = Xn.shape[1]
    ref = np.zeros((L, L))
    for i in range(L):
        for j in range(L):
            o = np.isfinite(Xn[:, i]) & np.isfinite(Xn[:, j])
            ref[i, j] = np.sum((Xn[o, i] - mu[i]) * (Xn[o, j] - mu[j])) / (o.sum() - 1)
    np.testing.assert_allclose(pairwise_cov(S), ref, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("transform", ["reverse", "shift"])
def test_eigenvalues_invariant_to_reversal_and_shift(transform):
    S, Xn = _sparse(_dense(seed=3))
    lam0, _ = pairwise_cov_eigendecomp(S)
    Y = Xn.copy()
    for k in (0, 3):
        Y[:, k] = (6.0 - Y[:, k]) if transform == "reverse" else (Y[:, k] + 7.5)
    S2, _ = _sparse(Y, missing=0.0)
    lam1, _ = pairwise_cov_eigendecomp(S2)
    np.testing.assert_allclose(lam1, lam0, atol=1e-10)


def test_legacy_formula_depends_on_direction():
    """The pre-2026-12-13 formula is not invariant (documents why it was replaced)."""
    S, Xn = _sparse(_dense(seed=4))
    Y = Xn.copy()
    Y[:, 0] = 6.0 - Y[:, 0]
    S2, _ = _sparse(Y, missing=0.0)
    lam0, _ = pairwise_cov_eigendecomp(S, legacy=True)
    lam1, _ = pairwise_cov_eigendecomp(S2, legacy=True)
    assert np.max(np.abs(lam1 - lam0)) > 1e-6


def test_weighted_equals_duplicated_rows_both_formulas():
    S, _ = _sparse(_dense(seed=5))
    B = S.copy()
    B.data = np.ones_like(B.data)
    rng = np.random.default_rng(6)
    idx = rng.integers(0, S.shape[0], S.shape[0])
    w = np.bincount(idx, minlength=S.shape[0]).astype(float)
    for legacy in (False, True):
        np.testing.assert_allclose(sb.weighted_pairwise_cov(S, B, w, legacy=legacy),
                                   pairwise_cov(S[idx], legacy=legacy), rtol=1e-10, atol=1e-12)
