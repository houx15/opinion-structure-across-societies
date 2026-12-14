"""Correlations and PR / eRank corrected for each account's own posting noise (follow-up to Tasks 0-2).

ROBUSTNESS ONLY. An account's score on a topic is the mean stance of its n
relevant posts. If the posts are independent draws around the account's
opinion with within-account variance s2 (per topic), the mean carries noise
of variance s2 / n. Across accounts this noise

  * adds E[s2 / n] to the variance of the scores on each topic, and
  * adds nothing to the covariance between two topics (independent errors),

so it weakens correlations and flattens the spectrum. Here no account is
dropped and no split-half reliability is used: each topic's variance is
reduced by the mean of s2 / n over the accounts that enter it, with every
account's own n.

    s2 (pooled)   sum over accounts with n >= 2 of the within-account sum of squares,
                  divided by sum of (n - 1); one value per topic
    s2 (by band)  the same within accounts with 2, 3-4 and 5+ posts; accounts with
                  one post take the 2-post value (variant: heavy posters may be more
                  consistent than light ones)

Pooled scores (2016-2023, the correlations of the main analysis): for a pair
(i, j) and the accounts A with scores on both,

    rel_i|A = 1 - s2_i mean_A(1 / n_i) / var_A(score_i),   r* = r / sqrt(rel_i|A rel_j|A).

Yearly matrices (PR / eRank): rebuilt from the same score files as
analysis.dimension.dimension_pipeline (yearly mean stance, years with every
topic), pairwise-available covariance (SI S2.3; old formula alongside as a
check against the stored results), then the diagonal reduced by
s2_t,year mean(1 / n_t,year) over the accounts observed on t, with s2 from the
posts of the same account and year. Point estimates; nine topics and the
eight-topic subset (common.topics.TOPICS_8).

Assumptions to keep in view: posts of an account are independent draws of one
opinion (real change or ambivalence counts as noise), noise is independent
across topics, and s2 is common to the accounts of a topic (or of a band).
Surveys are not corrected.

Step 1, ``run`` (cluster; reads every relevant post, robustness.platform_scores):

    python -m robustness.noise_corrected run --platform twitter     # Adroit
    python -m robustness.noise_corrected run --platform weibo       # PKU

writes to ``outputs/reports/<date>_noise_corrected/``: ``<platform>_noise.csv``
(per topic s2, by band and year, duplicate posts, the post/score check),
``<platform>_pairs.csv`` (36 pairs: r, rel, r*), ``<platform>_spectral.json``.

Step 2, ``report`` (here):

    python -m robustness.noise_corrected report --dir outputs/reports/<date>_noise_corrected

Stats file ``outputs/stats/<date>_noise_corrected_2c_results_stats.txt``.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

S2_BANDS: Tuple[Tuple[int, Optional[int]], ...] = ((2, 2), (3, 4), (5, None))
PLATFORMS = (("twitter", "US", "U.S. Twitter/X"), ("weibo", "CN", "Weibo"))
STEMS = {"twitter": ("twitter-us", "twitter-us_8"), "weibo": ("weibo", "weibo_8")}
EIGHT = {"twitter": "twitter_8", "weibo": "weibo_8"}


# -- within-account variance ---------------------------------------------------------

def group_moments(df: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    """Per group: n, within sum of squares about the group mean."""
    g = df.assign(sq=df["opinion"] ** 2).groupby(list(keys), sort=False).agg(
        n=("opinion", "size"), s=("opinion", "sum"), ss=("sq", "sum"))
    g["wss"] = np.maximum(g["ss"] - g["s"] ** 2 / g["n"], 0.0)
    return g[["n", "wss"]]


def pooled_s2(g: pd.DataFrame, lo: int = 2, hi: Optional[int] = None) -> float:
    m = (g["n"] >= lo) & ((g["n"] <= hi) if hi is not None else True)
    dof = (g.loc[m, "n"] - 1).sum()
    return float(g.loc[m, "wss"].sum() / dof) if dof > 0 else np.nan


def band_s2(g: pd.DataFrame) -> Dict[str, float]:
    return {f"s2_{lo}{'plus' if hi is None else ('' if hi == lo else f'-{hi}')}": pooled_s2(g, lo, hi)
            for lo, hi in S2_BANDS}


def noise_term(n: np.ndarray, s2: float, s2_band: Optional[Dict[str, float]] = None) -> float:
    """Mean over accounts of s2 / n (pooled s2, or the band of each account's n)."""
    n = np.asarray(n, float)
    if s2_band is None:
        return float(s2 * np.mean(1.0 / n))
    s = np.where(n >= 5, s2_band["s2_5plus"], np.where(n >= 3, s2_band["s2_3-4"], s2_band["s2_2"]))
    return float(np.mean(s / n))


# -- pooled correlations ---------------------------------------------------------------

def corrected_pairs(tables: Dict[str, pd.DataFrame], s2: Dict[str, float],
                    s2_band: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    rows = []
    for a, b in itertools.combinations(list(tables), 2):
        j = tables[a][["score", "count"]].join(tables[b][["score", "count"]], how="inner", lsuffix="_a", rsuffix="_b")
        x, y = j["score_a"].to_numpy(float), j["score_b"].to_numpy(float)
        r = float(np.corrcoef(x, y)[0, 1]) if len(j) > 2 else np.nan
        va, vb = x.var(ddof=1), y.var(ddof=1)
        row = {"tid1": a, "tid2": b, "n": len(j), "r": r, "var1": va, "var2": vb}
        for tag, band in (("", None), ("_band", True)):
            na = noise_term(j["count_a"], s2[a], s2_band[a] if band else None)
            nb = noise_term(j["count_b"], s2[b], s2_band[b] if band else None)
            ra, rb = 1 - na / va, 1 - nb / vb
            row[f"rel1{tag}"], row[f"rel2{tag}"] = ra, rb
            row[f"r_corr{tag}"] = r / np.sqrt(ra * rb) if ra > 0 and rb > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# -- yearly matrices ---------------------------------------------------------------------

def yearly_frames(tables: Dict[str, pd.DataFrame], year: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Yearly mean stance (accounts x topics, NaN = absent) and the matching post counts."""
    vals = pd.concat({t: d[year].dropna() for t, d in tables.items()}, axis=1, join="outer")
    cnts = pd.concat({t: d.loc[d[year].notna(), f"{year}_count"] for t, d in tables.items()}, axis=1, join="outer")
    return vals, cnts.reindex(vals.index)


def spectrum(cov: np.ndarray) -> Dict[str, float]:
    from analysis.dimension.dimensions import cov_to_corr, regularize, spectral_effective_ranks_from_lam

    out = {}
    for m, c in (("cov", cov), ("corr", cov_to_corr(cov))):
        lam = np.linalg.eigvalsh(regularize(c))
        pr, er, _ = spectral_effective_ranks_from_lam(lam)
        out[m] = {"PR": float(pr), "eRank": float(er), "min_eig": float(lam.min())}
    return out


def year_spectra(vals: pd.DataFrame, cnts: pd.DataFrame, s2_year: Dict[str, float]) -> Dict[str, object]:
    from scipy import sparse
    from analysis.dimension.dimensions import pairwise_cov

    V = vals.to_numpy(float)
    r, c = np.where(np.isfinite(V))
    X = sparse.csr_matrix((V[r, c], (r, c)), shape=V.shape)
    cov_new, cov_old = pairwise_cov(X), pairwise_cov(X, legacy=True)
    N = cnts.to_numpy(float)
    noise = np.array([s2_year[t] * np.mean(1.0 / N[np.isfinite(V[:, k]), k]) for k, t in enumerate(vals.columns)])
    bad_counts = int((np.isfinite(V) & ~(N >= 1)).sum())
    cov_cor = cov_new - np.diag(noise)
    return {"rows": int(V.shape[0]), "topics": [str(t) for t in vals.columns], "noise": noise.tolist(),
            "var": np.diag(cov_new).tolist(), "bad_counts": bad_counts,
            "cov_old": cov_old.tolist(), "cov_new": cov_new.tolist(), "cov_corrected": cov_cor.tolist()}


def spectra_from_covs(y: Dict[str, object], keep: Optional[List[int]] = None) -> Dict[str, Dict[str, Dict[str, float]]]:
    out = {}
    for v in ("cov_old", "cov_new", "cov_corrected"):
        c = np.asarray(y[v])
        if keep is not None:
            c = c[np.ix_(keep, keep)]
        out[v.replace("cov_", "")] = spectrum(c)
    return out


# -- cluster step ------------------------------------------------------------------------

def run(platform: str, prefix: Optional[str] = None) -> Path:
    from common.paths import report_dir
    from common.topics import TOPICS_8
    from robustness.platform_scores import TOPICS, YEARS, score_tables, topic_posts, us_user_ids, verify_posts

    keep = us_user_ids() if platform == "twitter" else None
    topics = [str(t) for t in TOPICS[platform]]
    tables = score_tables(platform, topics)
    out = report_dir("noise_corrected", prefix)
    years = [y for y in YEARS if all(y in d.columns for d in tables.values())]
    rows, s2, s2b, s2y = [], {}, {}, {}
    for t in topics:
        posts = topic_posts(platform, t, keep)
        check = verify_posts(posts, tables[t])
        g = group_moments(posts, ["user"])
        gy = group_moments(posts, ["user", "year"])
        yc = gy["n"].unstack(fill_value=0)
        yc.columns = [str(c) for c in yc.columns]
        tab = tables[t][[f"{y}_count" for y in YEARS if f"{y}_count" in tables[t]]].rename(columns=lambda c: c[:4])
        idx = yc.index.union(tab.index)
        cols = sorted(set(yc.columns) | set(tab.columns))
        year_mismatch = int((yc.reindex(index=idx, columns=cols, fill_value=0)
                             != tab.reindex(index=idx, columns=cols, fill_value=0)).any(axis=1).sum())
        multi = posts["user"].map(g["n"]) >= 2
        dup = posts.loc[multi.to_numpy()].duplicated(["user", "opinion"]).sum()
        s2[t], s2b[t] = pooled_s2(g), band_s2(g)
        s2y[t] = {y: pooled_s2(gy.xs(int(y), level="year")) if int(y) in gy.index.get_level_values("year") else np.nan
                  for y in years}
        sc = tables[t]
        rel_all = 1 - noise_term(sc["count"], s2[t]) / sc["score"].var(ddof=1)
        rows.append({"topic": t, "posts": len(posts), "accounts": len(g), "s2": s2[t], **s2b[t],
                     **{f"s2_{y}": v for y, v in s2y[t].items()},
                     "score_var": float(sc["score"].var(ddof=1)), "mean_inv_n": float(np.mean(1.0 / sc["count"])),
                     "reliability_all": float(rel_all),
                     "share_posts_dup_within_account": float(dup / max(int(multi.sum()), 1)),
                     "share_scores_clipped": float((sc["raw_average"].abs() > 2).mean()),
                     "year_count_mismatch_accounts": year_mismatch, **{f"verify_{k}": v for k, v in check.items()}})
        print(f"[{platform}] {t}: {rows[-1]}", flush=True)
        pd.DataFrame(rows).to_csv(out / f"{platform}_noise.csv", index=False)
        del posts, g, gy, yc
    pairs = corrected_pairs(tables, s2, s2b)
    pairs.to_csv(out / f"{platform}_pairs.csv", index=False)
    print(f"[{platform}] mean |r| {pairs['r'].abs().mean():.3f}, corrected {pairs['r_corr'].abs().mean():.3f} "
          f"(band s2 {pairs['r_corr_band'].abs().mean():.3f})", flush=True)

    keep8 = [topics.index(str(t)) for t in TOPICS_8[EIGHT[platform]]]
    stem9, stem8 = STEMS[platform]
    res = {"platform": platform, "years": years, "topics": topics, "topics_8": [topics[k] for k in keep8], "by_year": {}}
    for y in years:
        vals, cnts = yearly_frames(tables, y)
        ys = year_spectra(vals, cnts, {t: s2y[t][y] for t in topics})
        ys["spectra"] = {stem9: spectra_from_covs(ys), stem8: spectra_from_covs(ys, keep8)}
        res["by_year"][y] = ys
        print(f"[{platform}] {y}: {ys['rows']:,} rows; " + "; ".join(
            f"{s} PR old {v['old']['cov']['PR']:.3f} new {v['new']['cov']['PR']:.3f} corrected {v['corrected']['cov']['PR']:.3f}"
            for s, v in ys["spectra"].items()), flush=True)
        (out / f"{platform}_spectral.json").write_text(json.dumps(res, indent=1))
    path = out / f"{platform}_spectral.json"
    print(path)
    return path


# -- report (here) -----------------------------------------------------------------------

def _mean_metric(res: Dict, stem: str, variant: str, matrix: str, metric: str, years: Optional[List[str]] = None) -> float:
    ys = years or res["years"]
    return float(np.mean([res["by_year"][y]["spectra"][stem][variant][matrix][metric] for y in ys]))


def _survey_new(stem: str) -> Dict[str, Dict[str, float]]:
    """Point PR / eRank of a survey source under the corrected formula (mean over its yearly matrices)."""
    from scipy import sparse
    from analysis.dimension.dimensions import pairwise_cov
    from common.paths import CSR_DIR

    files = sorted((CSR_DIR / stem).glob("*.csr.npz"))
    if not files:
        raise FileNotFoundError(CSR_DIR / stem)
    acc = {"cov": {"PR": [], "eRank": []}, "corr": {"PR": [], "eRank": []}}
    for f in files:
        s = spectrum(pairwise_cov(sparse.load_npz(f)))
        for m in acc:
            for k in acc[m]:
                acc[m][k].append(s[m][k])
    k = sparse.load_npz(files[0]).shape[1]
    return {m: {**{x: float(np.mean(v)) for x, v in acc[m].items()}, "K": k} for m in acc}


def report(dir: str, prefix: Optional[str] = None) -> Path:
    from common.paths import STATS_DIR, date_prefix, display
    from common.paths import dimension_results_dir
    from robustness import pair_gaps as pg

    d = Path(dir)
    L = ["Paper statistics report  (task: noise_corrected_2c)",
         "Generated by robustness/noise_corrected.py (follow-up to SPEC_review_checks_20261213, Tasks 0-2).", "",
         f"SOURCE: {display(d)}/<platform>_noise.csv, <platform>_pairs.csv, <platform>_spectral.json (cluster step);",
         "  surveys: data/correlation/network_analysis_<src>.csv and data/dimension/csr/<stem>/ (not corrected).",
         "CALCULATION: within-account variance s2 of post stances per topic (accounts with >= 2 posts, sum of within",
         "  sums of squares / sum of (n - 1)); pooled scores: rel_i = 1 - s2_i mean(1/n_i) / var(score_i) over the accounts",
         "  of the pair, r* = r / sqrt(rel_i rel_j) (pairs with rel <= 0 left out; |r*| > 1 counted and capped at 1);",
         "  variant: s2 by post-count band (2, 3-4, 5+; one-post accounts take the 2-post value). Yearly matrices:",
         "  pairwise-available covariance (SI S2.3), diagonal minus s2_t,year mean(1/n) over the accounts observed on t;",
         "  PR / eRank point estimates, mean over the years with every topic. Gaps: topic-pair bootstrap",
         "  (robustness.pair_gaps) for |r|; none for PR (point estimates).", ""]

    noise = {p: pd.read_csv(d / f"{p}_noise.csv", dtype={"topic": str}) for p, _, _ in PLATFORMS}
    pairs = {p: pd.read_csv(d / f"{p}_pairs.csv", dtype={"tid1": str, "tid2": str}) for p, _, _ in PLATFORMS}
    spec = {p: json.loads((d / f"{p}_spectral.json").read_text()) for p, _, _ in PLATFORMS}

    L.append("CHECK posts reproduce the stored scores (pooled count and mean; yearly counts)")
    for p, _, label in PLATFORMS:
        n = noise[p]
        bad = n[(n["verify_share_matched"] < 0.999) | (n["year_count_mismatch_accounts"] > 0)]
        L.append(f"  {label}: " + ("all topics OK" if bad.empty else "MISMATCH " + ", ".join(
            f"{r.topic} (share matched {r.verify_share_matched:.4f}, yearly mismatches {r.year_count_mismatch_accounts:,})"
            for r in bad.itertuples())))
    L.append("CHECK observed r reproduces the main correlations")
    for p, _, label in PLATFORMS:
        main = pg.main_pairs(p)
        key = lambda a, b: frozenset((str(a), str(b)))
        mine = {key(a, b): r for a, b, r in zip(pairs[p]["tid1"], pairs[p]["tid2"], pairs[p]["r"])}
        diff = max(abs(abs(mine[key(a, b)]) - abs(r0)) for a, b, r0 in zip(main["tid1"], main["tid2"], main["pearson"]))
        L.append(f"  {label}: max ||r| - |r_main|| {diff:.2e} " + ("OK" if diff < 1e-9 else "MISMATCH"))
    L.append("CHECK old formula on the rebuilt yearly matrices reproduces the stored PR (data/dimension/results/cov)")
    for p, _, label in PLATFORMS:
        for stem in STEMS[p]:
            f = dimension_results_dir("cov") / f"{stem}-none-summary.json"
            mine = _mean_metric(spec[p], stem, "old", "cov", "PR")
            if f.exists():
                stored = float(np.mean(json.loads(f.read_text())["PR"]))
                L.append(f"  {stem}: stored {stored:.4f}, here {mine:.4f} " + ("OK" if abs(stored - mine) < 1e-4 else "MISMATCH"))
            else:
                L.append(f"  {stem}: here {mine:.4f} (no stored summary)")
    L.append("")

    L.append("RESULT within-account variance and implied reliability per topic")
    for p, _, label in PLATFORMS:
        n = noise[p]
        L.append(f"  {label}:")
        for r in n.itertuples():
            L.append(f"    {r.topic}: s2 {r.s2:.3f} (by band " + ", ".join(
                f"{b} {n.loc[r.Index, c]:.3f}" for b, c in (("2", "s2_2"), ("3-4", "s2_3-4"), ("5+", "s2_5plus")))
                + f"); score variance {r.score_var:.3f}; mean 1/n {r.mean_inv_n:.3f}; reliability (all accounts) "
                  f"{r.reliability_all:.3f}; posts repeating an (account, stance) value {r.share_posts_dup_within_account:.1%}")
    rel_file = sorted(Path(d).parent.glob("*_platform_reliability"))
    if rel_file:
        L.append("  split-half reliability (Task 1) for comparison: " + "; ".join(
            f"{label} {pd.read_csv(rel_file[-1] / f'{p}_reliability.csv')['reliability'].median():.3f} (median)"
            for p, _, label in PLATFORMS if (rel_file[-1] / f"{p}_reliability.csv").exists()))
    L.append("")

    for tag, title in (("", "pooled s2"), ("_band", "s2 by post-count band")):
        absr, notes = {}, []
        for p, code, label in PLATFORMS:
            x = pairs[p]
            rc = x[f"r_corr{tag}"].abs()
            notes.append(f"{label}: pairs with rel <= 0 {int(rc.isna().sum())}, |r*| > 1 {int((rc > 1).sum())}; "
                         f"rel range {min(x[f'rel1{tag}'].min(), x[f'rel2{tag}'].min()):.3f} to "
                         f"{max(x[f'rel1{tag}'].max(), x[f'rel2{tag}'].max()):.3f}")
            absr[(code, "Social media")] = np.minimum(rc.dropna().to_numpy(), 1.0)
        st = pg.gap_stats(absr)
        L.append(f"RESULT correlations corrected for posting noise ({title})")
        L += ["  " + s for s in notes] + ["  " + s for s in pg.lines(st)] + [""]
    L.append("RESULT main analysis (uncorrected), for reference")
    L += ["  " + s for s in pg.lines(pg.gap_stats({}))] + [""]

    L.append("RESULT PR / eRank (point estimates; mean over the years with every topic; Weibo also 2021 alone)")
    surveys = {"anes": _survey_new("anes"), "wvs": _survey_new("wvs")}
    for m in ("cov", "corr"):
        L.append(f"  {m} matrix")
        L.append(f"    surveys, corrected formula (no noise correction): ANES PR {surveys['anes'][m]['PR']:.3f} "
                 f"eRank {surveys['anes'][m]['eRank']:.3f} (K {surveys['anes'][m]['K']}); WVS China PR "
                 f"{surveys['wvs'][m]['PR']:.3f} eRank {surveys['wvs'][m]['eRank']:.3f} (K {surveys['wvs'][m]['K']})")
        sg = {x: surveys["anes"][m][x] / surveys["anes"][m]["K"] - surveys["wvs"][m][x] / surveys["wvs"][m]["K"]
              for x in ("PR", "eRank")}
        L.append(f"    survey gap U.S. - China: PR/K {sg['PR']:+.3f}, eRank/K {sg['eRank']:+.3f}")
        for i in (0, 1):
            us, cn = STEMS["twitter"][i], STEMS["weibo"][i]
            k = len(spec["twitter"]["topics"]) if i == 0 else len(spec["twitter"]["topics_8"])
            for years_cn, ylab in ((None, "Weibo all years"), (["2021"], "Weibo 2021")):
                if years_cn and "2021" not in spec["weibo"]["years"]:
                    continue
                parts = []
                for v in ("old", "new", "corrected"):
                    u = {x: _mean_metric(spec["twitter"], us, v, m, x) for x in ("PR", "eRank")}
                    c = {x: _mean_metric(spec["weibo"], cn, v, m, x, years_cn) for x in ("PR", "eRank")}
                    parts.append(f"{v}: U.S. PR {u['PR']:.3f} eRank {u['eRank']:.3f}, China PR {c['PR']:.3f} eRank "
                                 f"{c['eRank']:.3f}, gap PR/K {(u['PR'] - c['PR']) / k:+.3f} eRank/K {(u['eRank'] - c['eRank']) / k:+.3f}")
                L.append(f"    {us} vs {cn} ({ylab}, K {k}):")
                L += ["      " + s for s in parts]
        neg = [f"{p} {y} {s} {v} min eig {spec[p]['by_year'][y]['spectra'][s][v][m]['min_eig']:.4f}"
               for p, _, _ in PLATFORMS for y in spec[p]["years"] for s in STEMS[p] for v in ("corrected",)
               if spec[p]["by_year"][y]["spectra"][s][v][m]["min_eig"] <= 0]
        L.append("    corrected matrices not positive definite: " + ("none" if not neg else "; ".join(neg)))
    path = STATS_DIR / f"{prefix or date_prefix()}_noise_corrected_2c_results_stats.txt"
    path.write_text("\n".join(L) + "\n")
    print(path)
    return path


if __name__ == "__main__":
    import fire

    fire.Fire({"run": run, "report": report})
