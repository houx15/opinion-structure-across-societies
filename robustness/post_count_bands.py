"""Platform correlations within post-count bands (follow-up to Tasks 1-2 of SPEC_review_checks_20261213).

ROBUSTNESS ONLY. Task 2 keeps accounts with at least m posts per topic, which
mixes two things: less noise per account score, and a different, more active
(and possibly more opinionated) set of accounts, kept in different shares on
the two platforms. Here the U.S.-China comparison is made between accounts
with the same number of posts: an account enters a topic pair only if its
number of relevant posts (2016-2023) on both topics lies in the same band,

    exactly 1, exactly 2, 3-4, 5 or more.

Within a band every score is built from a similar number of posts on both
platforms, so the noise per score is comparable, and like accounts are
compared with like. Accounts whose two topics fall in different bands enter
no band. Scores as in the main analysis (pooled mean stance, clipped to [-2, 2]).

Step 1, ``correlations`` (cluster; robustness.platform_scores for the inputs):

    python -m robustness.post_count_bands correlations --platform twitter    # Adroit
    python -m robustness.post_count_bands correlations --platform weibo      # PKU

writes ``outputs/reports/<date>_post_count_bands/network_analysis_<platform>_band<b>.csv``
(network_analysis format, rows year == "average") and ``<platform>_band_composition.csv``
(per topic, the number and share of accounts in each band).

Step 2, ``report`` (here): per band, mean and median |r| on each platform,
overlaps, the platform gap and ratio and the survey gap minus the platform gap
(topic-pair bootstrap of robustness.pair_gaps; surveys unchanged); pairs with
fewer than 1,000 accounts flagged; the band composition of each platform.
Stats file ``outputs/stats/<date>_post_count_bands_2c_results_stats.txt``.

    python -m robustness.post_count_bands report --dir outputs/reports/<date>_post_count_bands
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

BANDS: Tuple[Tuple[int, Optional[int]], ...] = ((1, 1), (2, 2), (3, 4), (5, None))
SMALL_OVERLAP = 1000
PLATFORMS = (("twitter", "US", "U.S. Twitter/X"), ("weibo", "CN", "Weibo"))


def band_label(band: Tuple[int, Optional[int]]) -> str:
    lo, hi = band
    if hi is None:
        return f"{lo}plus"
    return str(lo) if lo == hi else f"{lo}-{hi}"


def in_band(count: pd.Series, band: Tuple[int, Optional[int]]) -> pd.Series:
    lo, hi = band
    return (count >= lo) & (count <= hi) if hi is not None else count >= lo


def band_correlations(tables: Dict[str, pd.DataFrame], band: Tuple[int, Optional[int]],
                      names: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """Pearson r of pooled scores for every topic pair, accounts whose counts on both topics are in ``band``."""
    from scipy.stats import pearsonr

    kept = {t: d.loc[in_band(d["count"], band), "score"] for t, d in tables.items()}
    rows = []
    for a, b in itertools.combinations(list(tables), 2):
        j = pd.concat([kept[a], kept[b]], axis=1, join="inner")
        ok = len(j) > 2 and j.iloc[:, 0].std() > 0 and j.iloc[:, 1].std() > 0
        r, p = pearsonr(j.iloc[:, 0], j.iloc[:, 1]) if ok else (np.nan, np.nan)
        rows.append({"year": "average", "tid1": a, "tid2": b,
                     "Topic1": (names or {}).get(a, a), "Topic2": (names or {}).get(b, b),
                     "Intersection": len(j), "Correlation (Pearson)": r, "P-Value (Pearson)": p,
                     "band": band_label(band)})
    return pd.DataFrame(rows)


def band_composition(tables: Dict[str, pd.DataFrame], bands=BANDS) -> pd.DataFrame:
    rows = []
    for t, d in tables.items():
        for band in bands:
            n = int(in_band(d["count"], band).sum())
            rows.append({"topic": t, "band": band_label(band), "accounts": n, "share": n / max(len(d), 1)})
    return pd.DataFrame(rows)


def correlations(platform: str, prefix: Optional[str] = None) -> List[Path]:
    from common.paths import report_dir
    from robustness.platform_scores import score_tables

    tables = score_tables(platform)
    names = None
    if platform == "weibo":
        from common.paths import REFERENCE_DIR
        ref = pd.read_csv(REFERENCE_DIR / "weibo_topics.csv")
        if "topic_id" in ref:
            names = dict(zip(ref["topic_id"].astype(str), ref["topic"]))
    out = report_dir("post_count_bands", prefix)
    paths = []
    comp = band_composition(tables)
    comp.to_csv(out / f"{platform}_band_composition.csv", index=False)
    for band in BANDS:
        df = band_correlations(tables, band, names)
        path = out / f"network_analysis_{platform}_band{band_label(band)}.csv"
        df.to_csv(path, index=False)
        print(f"[{platform}] band {band_label(band)}: mean |r| {df['Correlation (Pearson)'].abs().mean():.3f}, "
              f"median overlap {df['Intersection'].median():,.0f} -> {path}", flush=True)
        paths.append(path)
    return paths


# -- report (here) --------------------------------------------------------------------

def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"tid1": str, "tid2": str})
    df["r"] = df["Correlation (Pearson)"].astype(float)
    df["n"] = df["Intersection"].astype(int)
    return df


def report(dir: str, prefix: Optional[str] = None) -> Path:
    from common.paths import STATS_DIR, date_prefix, display
    from robustness import pair_gaps as pg

    d = Path(dir)
    L = ["Paper statistics report  (task: post_count_bands_2c)",
         "Generated by robustness/post_count_bands.py (follow-up to SPEC_review_checks_20261213, Tasks 1-2).", "",
         f"SOURCE: {display(d)}/network_analysis_<platform>_band<b>.csv and <platform>_band_composition.csv (cluster step);",
         "  surveys: data/correlation/network_analysis_<src>.csv (unchanged).",
         "CALCULATION: pooled account score per topic (mean stance of the relevant posts 2016-2023, clipped to [-2, 2]);",
         "  an account enters a topic pair only if its number of relevant posts on both topics is in the same band",
         "  (1, 2, 3-4, 5+); Pearson r per pair (36 pairs); mean / median |r|; gap and ratio: percentile bootstrap over",
         "  topic pairs, 2,000 draws, numpy seed 0, each source independently (robustness.pair_gaps). Pairs with fewer",
         f"  than {SMALL_OVERLAP:,} accounts flagged; pairs without a correlation (no variance) left out of the means.", ""]

    L.append("RESULT band composition (share of each topic's accounts in the band; min-max over the nine topics)")
    for p, _, label in PLATFORMS:
        comp = pd.read_csv(d / f"{p}_band_composition.csv")
        parts = []
        for band in BANDS:
            c = comp[comp["band"] == band_label(band)]
            parts.append(f"{band_label(band)}: {c['share'].min():.1%}-{c['share'].max():.1%}")
        L.append(f"  {label}: " + "; ".join(parts))
    L.append("")

    for band in BANDS:
        b = band_label(band)
        tab = {p: _read(d / f"network_analysis_{p}_band{b}.csv") for p, _, _ in PLATFORMS}
        absr = {(code, "Social media"): tab[p]["r"].abs().dropna().to_numpy() for p, code, _ in PLATFORMS}
        st = pg.gap_stats(absr)
        L.append(f"RESULT band {b} posts on both topics")
        for p, _, label in PLATFORMS:
            a = tab[p]
            small = a["n"] < SMALL_OVERLAP
            L.append(f"  {label}: overlap min {a['n'].min():,}, median {a['n'].median():,.0f}, max {a['n'].max():,}; "
                     f"mean |r| {a['r'].abs().mean():.3f}, median |r| {a['r'].abs().median():.3f}; "
                     f"pairs < {SMALL_OVERLAP:,}: {int(small.sum())}"
                     + (f" (mean |r| without them {a.loc[~small, 'r'].abs().mean():.3f})" if small.any() else "")
                     + (f"; pairs without r: {int(a['r'].isna().sum())}" if a["r"].isna().any() else ""))
        L += ["  " + s for s in pg.lines(st)] + [""]
    path = STATS_DIR / f"{prefix or date_prefix()}_post_count_bands_2c_results_stats.txt"
    path.write_text("\n".join(L) + "\n")
    print(path)
    return path


if __name__ == "__main__":
    import fire

    fire.Fire({"correlations": correlations, "report": report})
