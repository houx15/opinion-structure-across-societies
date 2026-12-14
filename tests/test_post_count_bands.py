"""robustness.post_count_bands.band_correlations on synthetic score tables."""
import numpy as np
import pandas as pd

from robustness.post_count_bands import BANDS, band_composition, band_correlations, band_label


def test_band_applies_to_both_topics():
    rng = np.random.default_rng(0)
    idx = np.arange(2000)
    a = pd.DataFrame({"score": rng.normal(size=2000), "count": rng.integers(1, 9, 2000)}, index=idx)
    b = pd.DataFrame({"score": a["score"] + rng.normal(size=2000), "count": rng.integers(1, 9, 2000)}, index=idx)
    total = 0
    for lo, hi in BANDS:
        out = band_correlations({"x": a, "y": b}, (lo, hi)).iloc[0]
        top = hi if hi is not None else np.inf
        keep = a["count"].between(lo, top) & b["count"].between(lo, top)
        total += keep.sum()
        assert out["Intersection"] == keep.sum() and out["band"] == band_label((lo, hi))
        assert np.isclose(out["Correlation (Pearson)"], np.corrcoef(a.loc[keep, "score"], b.loc[keep, "score"])[0, 1])
    assert total < len(idx)                                    # accounts in different bands on the two topics drop out
    comp = band_composition({"x": a})
    assert np.isclose(comp["share"].sum(), 1.0) and list(comp["band"]) == ["1", "2", "3-4", "5plus"]
