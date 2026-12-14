"""robustness.covariance_estimator.run_stem on synthetic matrices (Task 0)."""
import json

import numpy as np
from scipy import sparse

from analysis.dimension import spectral_bootstrap as sb
from robustness import covariance_estimator as ce


def _mat(seed, n=300, L=5):
    rng = np.random.default_rng(seed)
    X = 3 + rng.normal(size=(n, L)) @ rng.normal(size=(L, L))
    X[rng.random(X.shape) < 0.3] = np.nan
    r, c = np.where(np.isfinite(X))
    return sparse.csr_matrix((X[r, c], (r, c)), shape=X.shape)


def test_run_stem_writes_both_formulas(tmp_path, monkeypatch):
    csr = tmp_path / "csr" / "toy"
    csr.mkdir(parents=True)
    for y, s in ((2020, 0), (2021, 1)):
        sparse.save_npz(csr / f"{y}.csr.npz", _mat(s))
    monkeypatch.setattr(ce, "out_dir", lambda prefix=None: tmp_path / "out")
    (tmp_path / "out").mkdir()
    path = ce.run_stem("toy", csr_root=str(tmp_path / "csr"), n_boot=30, per_year=[2021])
    res = json.loads(path.read_text())
    assert set(res["variants"]) == set(ce.VARIANTS) and "2021" in res["years"]
    # the corrected estimator's bootstrap equals spectral_bootstrap (same seed, same draws)
    ref = json.loads(sb.run("toy", npz_dir=str(csr), out_dir=str(tmp_path / "ref"), n_boot=30, seed=ce.SEED).read_text())
    for m in ("PR", "eRank"):
        assert np.isclose(res["variants"]["new_cov"][m], ref[m])
        np.testing.assert_allclose(res["variants"]["new_cov"][f"{m}_reps"], ref[f"{m}_reps"])
    assert (tmp_path / "out" / "results" / "corr" / "toy-none-2021-bootstrap.json").exists()
