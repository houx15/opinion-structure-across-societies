"""Task 1 (SPEC_review_checks_20261213): split-half reliability of platform account scores.

ROBUSTNESS ONLY. Restored from d55844e (removed in 7c912c1) and brought to the
spec. Two steps.

1. ``reliability`` (cluster: Twitter/X on Adroit, Weibo on PKU). For each of
   the nine analysed topics, the relevant posts of every account pooled over
   2016-2023 (Twitter/X: accounts in us_user_ids.json), read as the cleaning
   step read them (robustness.platform_scores.topic_posts). First, the posts
   must reproduce each account's stored pooled count and mean
   (``verify_posts``; reported). Accounts with at least two posts: shuffle
   their posts, split them into two halves (alternate posts after the
   shuffle), average the stance in each half and clip it to [-2, 2] as the
   score is clipped, correlate the half-scores across accounts and apply
   Spearman-Brown, rel = 2r / (1 + r). Twenty splits, seeds 0-19: mean and
   range of rel. Per topic also: accounts, accounts with one post (share),
   accounts with two or more posts, median posts per account.
       -> outputs/reports/<date>_platform_reliability/<platform>_reliability.csv

   This is the reliability of a score built from all of an account's posts,
   for accounts with two or more posts; accounts with one post cannot be
   split. Inconsistency across an account's posts is captured; a systematic
   bias of the classifier is not.

2. ``correct`` (here). Each of the 36 platform correlations of the main
   analysis divided by sqrt(rel_i rel_j) (mean rel over the 20 splits; |r|
   capped at 1); each platform's mean |r|, the gap and the ratio with the
   topic-pair bootstrap (robustness.pair_gaps); stats file and the SI S3.10
   table (topic, accounts, share with one post, median posts, reliability).

    python -m robustness.platform_reliability reliability --platform twitter   # Adroit
    python -m robustness.platform_reliability reliability --platform weibo     # PKU
    python -m robustness.platform_reliability correct --dir outputs/reports/<date>_platform_reliability
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

SEEDS = range(20)


def split_half_r(user: np.ndarray, opinion: np.ndarray, seed: int) -> float:
    """Correlation of the two half-scores across accounts with >= 2 posts (one random split)."""
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(user)), user))          # by account, random within account
    u, o = user[order], opinion[order]
    start = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1]
    n = np.diff(np.r_[start, len(u)])
    rank = np.arange(len(u)) - np.repeat(start, n)
    half = rank % 2
    acc = np.repeat(np.arange(len(start)), n)
    multi = np.repeat(n >= 2, n)
    acc, half, o = acc[multi], half[multi], o[multi]
    k = len(start)
    s = np.bincount(acc * 2 + half, weights=o, minlength=2 * k).reshape(k, 2)
    c = np.bincount(acc * 2 + half, minlength=2 * k).reshape(k, 2)
    ok = n >= 2
    h = np.clip(s[ok] / c[ok], -2, 2)
    return float(np.corrcoef(h[:, 0], h[:, 1])[0, 1])


def topic_reliability(user: np.ndarray, opinion: np.ndarray, seeds: Sequence[int] = SEEDS) -> Dict[str, float]:
    counts = np.unique(user, return_counts=True)[1]
    rs = np.array([split_half_r(user, opinion, s) for s in seeds])
    rel = 2 * rs / (1 + rs)
    return {"accounts": int(len(counts)), "accounts_one_post": int((counts == 1).sum()),
            "share_one_post": float((counts == 1).mean()), "accounts_2plus": int((counts >= 2).sum()),
            "posts": int(len(user)), "median_posts": float(np.median(counts)), "mean_posts": float(counts.mean()),
            "split_half_r": float(rs.mean()), "reliability": float(rel.mean()),
            "reliability_min": float(rel.min()), "reliability_max": float(rel.max()), "n_splits": len(rs)}


def reliability(platform: str, topics: Optional[Sequence[str]] = None, prefix: Optional[str] = None) -> Path:
    from common.paths import report_dir
    from robustness.platform_scores import TOPICS, score_tables, topic_posts, us_user_ids, verify_posts

    if isinstance(topics, str):
        topics = [t for t in topics.split(",") if t]
    topics = [str(t) for t in (topics or TOPICS[platform])]
    keep = us_user_ids() if platform == "twitter" else None
    scores = score_tables(platform, topics)
    out = report_dir("platform_reliability", prefix)
    rows = []
    for t in topics:
        posts = topic_posts(platform, t, keep)
        check = verify_posts(posts, scores[t])
        print(f"[{platform}] {t}: {len(posts):,} posts; verification {check}", flush=True)
        res = topic_reliability(posts["user"].to_numpy(), posts["opinion"].to_numpy(float))
        rows.append({"topic": t, **res, **{f"verify_{k}": v for k, v in check.items()}})
        print(f"[{platform}] {t}: {rows[-1]}", flush=True)
        pd.DataFrame(rows).to_csv(out / f"{platform}_reliability.csv", index=False)   # partial results survive a timeout
    path = out / f"{platform}_reliability.csv"
    print(path)
    return path


# -- 2. attenuation correction (here) ------------------------------------------------

def corrected(df: pd.DataFrame, rel: Dict[str, float]) -> np.ndarray:
    denom = np.sqrt([rel[str(a)] * rel[str(b)] for a, b in zip(df["tid1"], df["tid2"])])
    return np.minimum(df["correlation"].to_numpy(float) / denom, 1.0)


def correct(dir: str, prefix: Optional[str] = None) -> Path:
    from common.paths import STATS_DIR, date_prefix, display
    from robustness import pair_gaps as pg

    d = Path(dir)
    names = {"twitter": "U.S. Twitter/X", "weibo": "Weibo"}
    rel_tab = {p: pd.read_csv(d / f"{p}_reliability.csv") for p in ("twitter", "weibo")}
    absr, capped, L_rel, tex_rows = {}, {}, [], []
    for p, code in (("twitter", "US"), ("weibo", "CN")):
        t = rel_tab[p]
        rel = dict(zip(t["topic"].astype(str), t["reliability"]))
        df = pg.main_pairs(p)
        raw = df["correlation"].to_numpy(float)
        denom = np.sqrt([rel[str(a)] * rel[str(b)] for a, b in zip(df["tid1"], df["tid2"])])
        capped[p] = int((raw / denom >= 1).sum())
        absr[(code, "Social media")] = corrected(df, rel)
        bad = t[t["verify_share_matched"] < 0.999]
        L_rel.append(f"  {names[p]}: reliability per topic " + ", ".join(
            f"{a} {b:.3f} [{lo:.3f}, {hi:.3f}]" for a, b, lo, hi in t[["topic", "reliability", "reliability_min", "reliability_max"]].itertuples(index=False)))
        L_rel.append(f"    range {t['reliability'].min():.3f} to {t['reliability'].max():.3f}, median {t['reliability'].median():.3f}; "
                     f"share of accounts with one post {t['share_one_post'].min():.1%} to {t['share_one_post'].max():.1%}; "
                     f"posts reproduce stored scores: " + ("all topics" if bad.empty else "NOT for " + ", ".join(bad["topic"].astype(str))))
        for r in t.itertuples(index=False):
            tex_rows.append([names[p], str(r.topic), f"{r.accounts:,}", f"{100 * r.share_one_post:.1f}\\%",
                             f"{r.median_posts:g}", f"{r.reliability:.3f}"])
    st0 = pg.gap_stats({})
    st = pg.gap_stats(absr)
    L = ["Paper statistics report  (task: platform_reliability_2c)",
         "Generated by robustness/platform_reliability.py (SPEC_review_checks_20261213, Task 1).", "",
         f"SOURCE: {display(d)}/<platform>_reliability.csv (cluster step); data/correlation/network_analysis_<src>.csv.",
         "CALCULATION: split-half reliability per topic: accounts with >= 2 relevant posts (2016-2023), posts shuffled and",
         "  alternated into two halves, half means clipped to [-2, 2], Pearson r across accounts, Spearman-Brown 2r/(1+r);",
         "  mean [min, max] over 20 splits (seeds 0-19). Corrected |r| = |r| / sqrt(rel_i rel_j), capped at 1; bootstrap over",
         "  topic pairs (2,000 draws, numpy seed 0, each source independently; robustness.pair_gaps). Surveys unchanged.", "",
         "RESULT reliability"] + L_rel + ["",
         f"RESULT capped pairs: U.S. {capped['twitter']}, China {capped['weibo']}", "",
         "RESULT main analysis (uncorrected)"] + ["  " + s for s in pg.lines(st0)] + ["",
         "RESULT corrected for attenuation"] + ["  " + s for s in pg.lines(st)]
    path = STATS_DIR / f"{prefix or date_prefix()}_platform_reliability_2c_results_stats.txt"
    path.write_text("\n".join(L) + "\n")
    tex = pg.tex_table(["Platform", "Topic", "Accounts", "One post", "Median posts", "Reliability"], tex_rows,
                       "Split-half reliability of account scores (Spearman-Brown; mean of 20 random splits).",
                       "tab:si-platform-reliability")
    (d / "platform_reliability_table.tex").write_text(tex)
    print(path)
    return path


if __name__ == "__main__":
    import fire

    fire.Fire({"reliability": reliability, "correct": correct})
