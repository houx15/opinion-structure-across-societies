"""robustness.platform_reliability and robustness.platform_scores on synthetic posts (Task 1)."""
import numpy as np
import pandas as pd

from robustness.platform_reliability import corrected, split_half_r, topic_reliability
from robustness.platform_scores import tidy_scores, verify_posts


def _posts(n_acc=4000, k=6, noise=1.0, seed=0):
    rng = np.random.default_rng(seed)
    true = rng.normal(0, 0.6, n_acc)
    user = np.repeat(np.arange(n_acc), k)
    return user, true[user] + rng.normal(0, noise, len(user))


def test_reliability_matches_classical_value():
    # k posts, true var 0.36, error var 1: rel of the mean of k posts = 0.36 / (0.36 + 1/k)
    user, op = _posts(k=6)
    res = topic_reliability(user, op, seeds=range(5))
    assert abs(res["reliability"] - 0.36 / (0.36 + 1 / 6)) < 0.03
    assert res["accounts"] == 4000 and res["share_one_post"] == 0 and res["median_posts"] == 6
    assert res["reliability_min"] <= res["reliability"] <= res["reliability_max"]


def test_single_post_accounts_are_counted_not_split():
    user, op = _posts(n_acc=2000, k=4, seed=1)
    user = np.r_[user, np.arange(5000, 5500)]
    op = np.r_[op, np.zeros(500)]
    res = topic_reliability(user, op, seeds=[0])
    assert res["accounts_one_post"] == 500 and res["accounts_2plus"] == 2000
    assert np.isclose(split_half_r(user, op, 0), split_half_r(user[:8000], op[:8000], 0), atol=0.05)


def test_verify_posts_and_attenuation():
    posts = pd.DataFrame({"user": [1, 1, 2, 3, 3, 3], "opinion": [1.0, 3.0, -1.0, 0.0, 0.5, 1.0]})
    stored = pd.DataFrame({"2020": [2.0, -1.0, 0.5], "2020_count": [2, 1, 3], "average": [2.0, -1.0, 0.5]},
                          index=pd.Index([1, 2, 3], name="author_id"))
    s = tidy_scores(stored)
    assert list(s["count"]) == [2, 1, 3] and list(s["score"]) == [2.0, -1.0, 0.5]
    assert verify_posts(posts, s)["share_matched"] == 1.0
    df = pd.DataFrame({"tid1": ["a", "a"], "tid2": ["b", "c"], "correlation": [0.2, 0.7]})
    np.testing.assert_allclose(corrected(df, {"a": 0.5, "b": 0.5, "c": 0.25}), [0.4, 1.0])
