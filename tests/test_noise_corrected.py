"""robustness.noise_corrected on simulated posts with known account opinions."""
import numpy as np
import pandas as pd

from robustness.noise_corrected import band_s2, corrected_pairs, group_moments, pooled_s2, year_spectra


def test_recovers_true_correlation_and_variance():
    rng = np.random.default_rng(1)
    k, rho, sd_true, sd_post = 40000, 0.6, 0.5, 0.8
    z = rng.multivariate_normal([0, 0], sd_true ** 2 * np.array([[1, rho], [rho, 1]]), size=k)
    tables, s2, s2b, s2y = {}, {}, {}, {}
    for j, t in enumerate(("a", "b")):
        n = rng.geometric(0.4, size=k)                        # 1, 2, 3, ... posts
        user = np.repeat(np.arange(k), n)
        posts = pd.DataFrame({"user": user, "opinion": z[user, j] + rng.normal(0, sd_post, len(user)), "year": 2021})
        g = group_moments(posts, ["user"])
        s2[t], s2b[t] = pooled_s2(g), band_s2(g)
        s2y[t] = pooled_s2(group_moments(posts, ["user", "year"]))
        mean = posts.groupby("user")["opinion"].mean()
        tables[t] = pd.DataFrame({"score": mean, "count": n, "2021": mean, "2021_count": n}, index=np.arange(k))
        assert abs(s2[t] - sd_post ** 2) < 0.02 and abs(s2y[t] - s2[t]) < 1e-12
    out = corrected_pairs(tables, s2, s2b).iloc[0]
    assert out["r"] < rho - 0.15                               # attenuated
    assert abs(out["r_corr"] - rho) < 0.03
    # band variant: s2 of one-post accounts comes from the 2-post accounts alone (noisier at reliability ~0.4)
    assert abs(out["r_corr_band"] - rho) < 0.05

    vals = pd.concat({t: d["2021"] for t, d in tables.items()}, axis=1)
    cnts = pd.concat({t: d["2021_count"] for t, d in tables.items()}, axis=1)
    ys = year_spectra(vals, cnts, s2y)
    cov = np.asarray(ys["cov_corrected"])
    assert np.allclose(np.diag(cov), sd_true ** 2, atol=0.015)
    assert abs(cov[0, 1] / sd_true ** 2 - rho) < 0.04
    assert np.allclose(np.asarray(ys["cov_new"])[0, 1], cov[0, 1]) and ys["bad_counts"] == 0
