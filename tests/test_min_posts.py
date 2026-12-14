"""robustness.min_posts.pair_correlations on synthetic score tables (Task 2)."""
import numpy as np
import pandas as pd

from robustness.min_posts import pair_correlations


def test_threshold_applies_to_both_topics():
    rng = np.random.default_rng(0)
    idx = np.arange(1000)
    a = pd.DataFrame({"score": rng.normal(size=1000), "count": rng.integers(1, 6, 1000)}, index=idx)
    b = pd.DataFrame({"score": a["score"] + rng.normal(size=1000), "count": rng.integers(1, 6, 1000)}, index=idx)
    for m in (1, 2, 3, 5):
        out = pair_correlations({"x": a, "y": b}, m).iloc[0]
        keep = (a["count"] >= m) & (b["count"] >= m)
        assert out["Intersection"] == keep.sum()
        assert np.isclose(out["Correlation (Pearson)"], np.corrcoef(a.loc[keep, "score"], b.loc[keep, "score"])[0, 1])
        assert out["year"] == "average" and out["min_posts"] == m
