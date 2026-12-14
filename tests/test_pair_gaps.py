"""robustness.pair_gaps.gap_stats on synthetic |r| (shared by the review checks)."""
import numpy as np

from robustness.pair_gaps import ORDER, gap_stats


def test_gaps_ratios_and_intervals():
    rng = np.random.default_rng(1)
    absr = {k: rng.uniform(lo, lo + 0.1, 36) for k, lo in zip(ORDER, (0.3, 0.12, 0.05, 0.1))}
    s = gap_stats(absr, n_boot=500)
    for m in ("Survey", "Social media"):
        g, lo, hi = s["gap"][m]
        assert np.isclose(g, absr[("US", m)].mean() - absr[("CN", m)].mean()) and lo < g < hi
        assert np.isclose(s["ratio"][m][0], absr[("US", m)].mean() / absr[("CN", m)].mean())
    assert np.isclose(s["gap_difference"][0], s["gap"]["Survey"][0] - s["gap"]["Social media"][0])
    # same input, same draws
    assert gap_stats(absr, n_boot=500)["gap"]["Survey"] == s["gap"]["Survey"]
