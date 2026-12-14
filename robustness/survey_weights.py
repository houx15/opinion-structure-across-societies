"""Task 4 (SPEC_review_checks_20261213): survey correlations with sampling weights.

ROBUSTNESS ONLY. The main analysis is unweighted and stays so; this module
recomputes the survey quantities with the surveys' sampling weights and sets
them next to the unweighted ones.

Estimators (the main analysis' estimators, with weights):

* ``weighted_pearson``: Pearson r on the respondents observed on both topics,
  weights normalized within the pair (sum 1); mean |r| over the topic pairs.
* ``weighted_pairwise_cov``: the pairwise-available covariance of
  ``analysis.dimension.dimensions.pairwise_cov`` with weights in the means
  (over every respondent observed on a topic) and in the cross-products (over
  the respondents observed on both); see its docstring for the normalisation.
  PR and eRank from it with ridge 1e-6 (``regularize``,
  ``spectral_effective_ranks_from_lam``), respondent bootstrap 2,000 draws,
  seed 20261008, the same resamples for the unweighted and weighted versions.
* Mean |r|, the U.S.-China gap in each medium, the difference of the gaps and
  the ratio, with the topic-pair bootstrap of the main analysis
  (``robustness.pair_gaps.gap_stats``).

Checks:

1. Main analysis, ANES 2020 (weight ``V200010b``) vs WVS-7 China (``W_WEIGHT``).
   ``data/survey/anes.dta`` and ``wvs.dta`` hold topic scores only (no
   respondent id, no weight), so the input is the files written by the
   original preparation scripts with the weight column kept:

       python -m robustness.survey_weights run --anes <anes.dta> --wvs <wvs.dta>

   Each file must hold the nine topic columns and the weight column
   (``--anes_weight``, ``--wvs_weight``); the module stops if the weight
   column is absent. No link to the raw files is reconstructed here.
2. Same instrument (``wvs_us8``): WVS-7 United States, eight topics, built from
   the raw WVS file with ``robustness.wvs_us``'s coding and its ``W_WEIGHT``
   kept in the same data frame; against WVS China on eight topics (``wvs_8``,
   unweighted until check 1's WVS file with weights is supplied).
3. Identical items: U.S. and Chinese WVS-7 respondents scored with
   ``robustness.identical_items``' code, both with ``W_WEIGHT``. PROVISIONAL:
   the Chinese gender-equality coding of that module is under review (Task 6).

``python -m robustness.survey_weights wvs`` runs checks 2 and 3 (the rows of
check 1 are written as pending); ``run --anes ... --wvs ...`` runs all three.
Output: ``outputs/stats/<date>_survey_weights_2c_results_stats.txt`` and
``outputs/reports/<date>_survey_weights/survey_weights_table.tex``.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse

from analysis.dimension.dimensions import pairwise_cov, regularize, spectral_effective_ranks_from_lam

RAW = "/Users/houyuxin/03SchoolLearning/05database/World Value Survey/WVS_Cross-National_Wave_7_csv_v6_0.csv"
WEIGHT = "W_WEIGHT"
N_BOOT = 2000
SEED_RESP = 20261008
PENDING = "pending (needs anes/wvs files with weights from the original preparation scripts)"


# -- estimators -------------------------------------------------------------------------

def weighted_pearson(x, y, w=None) -> float:
    """Weighted Pearson r on the rows where x, y and w are all observed.

    Weights are normalized to sum 1 over those rows (the normalisation cancels
    in r). With unit weights this is np.corrcoef; with integer weights it
    equals the unweighted r on the data with each row repeated w times.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = np.ones_like(x) if w is None else np.asarray(w, float)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    x, y, w = x[ok], y[ok], w[ok]
    if len(x) < 2:
        return np.nan
    w = w / w.sum()
    dx, dy = x - w @ x, y - w @ y
    vx, vy = w @ (dx * dx), w @ (dy * dy)
    if vx <= 0 or vy <= 0:
        return np.nan
    return float((w @ (dx * dy)) / np.sqrt(vx * vy))


def to_sparse(X) -> Tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Respondent x topic array with NaN = missing -> (values, 0/1 indicator), observed zeros kept."""
    A = np.asarray(X, float)
    r, c = np.nonzero(np.isfinite(A))
    M = sparse.csr_matrix((A[r, c], (r, c)), shape=A.shape)
    B = sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=A.shape)
    return M, B


def weighted_pairwise_cov(X, w=None, normalize: bool = True) -> np.ndarray:
    """Weighted pairwise-available covariance (NaN = missing).

    With w_n the weight of respondent n (normalised to mean 1 over all rows of
    ``X`` when ``normalize``), O_i the respondents observed on topic i and O_ij
    those observed on topics i and j:

        mu_i   = sum_{O_i} w x_i / sum_{O_i} w
        cov_ij = sum_{O_ij} w (x_i - mu_i)(x_j - mu_j) / (W_ij - 1),  W_ij = sum_{O_ij} w

    i.e. ``dimensions.pairwise_cov`` with the weights as frequency weights. So
    with w = 1 it equals ``pairwise_cov`` exactly, and with integer weights
    (``normalize=False``) it equals ``pairwise_cov`` on the data with each row
    repeated w times. Survey weights are rescaled to mean 1 over the sample
    first, so W_ij is close to C_ij and the result does not depend on the scale
    of the weights. Bootstrap resamples enter as w * (resample counts).
    """
    M, B = to_sparse(X)
    w = np.ones(M.shape[0]) if w is None else np.asarray(w, float)
    if normalize:
        w = w / w.mean()
    return pairwise_cov(M, B, w)


def pr_erank(X, w=None) -> Tuple[float, float]:
    lam = np.linalg.eigvalsh(regularize(weighted_pairwise_cov(X, w)))
    pr, er, _ = spectral_effective_ranks_from_lam(lam)
    return float(pr), float(er)


def spectral_pair(X: pd.DataFrame, w: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> Dict[str, Dict]:
    """PR and eRank unweighted and weighted, with the same respondent resamples for both."""
    A = X.to_numpy(float)
    w = np.asarray(w, float) / np.mean(w)
    n = len(A)
    out = {v: {"point": np.array(pr_erank(A, ww)), "reps": np.zeros((n_boot, 2))}
           for v, ww in (("unweighted", None), ("weighted", w))}
    for b in range(n_boot):
        cnt = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        out["unweighted"]["reps"][b] = pr_erank(A, cnt)
        out["weighted"]["reps"][b] = pr_erank(A, w * cnt)
    for v in out.values():
        v["K"] = A.shape[1]
    return out


def pair_r(X: pd.DataFrame, pairs: Sequence[Tuple[str, str]], w=None) -> np.ndarray:
    """Signed (weighted) r of the given topic pairs, pairwise complete."""
    return np.array([weighted_pearson(X[a], X[b], w) for a, b in pairs])


# -- inputs -----------------------------------------------------------------------------

def load_main(path: str, topics: Sequence[str], weight: str) -> Tuple[pd.DataFrame, np.ndarray, int]:
    """Topic scores and weights from a prepared .dta that kept the weight column.

    Respondents without a positive weight are dropped (count returned)."""
    df = pd.read_stata(path, convert_categoricals=False)
    if weight not in df.columns:
        raise SystemExit(
            f"{path} has no weight column '{weight}'. The weighted analysis needs the file written by the original "
            f"preparation script with the weight kept (columns present: {', '.join(map(str, df.columns))}). "
            "Do not link the stored file to the raw survey by row order or answer patterns.")
    missing = [t for t in topics if t not in df.columns]
    if missing:
        raise SystemExit(f"{path} lacks topic columns {missing}")
    w = pd.to_numeric(df[weight], errors="coerce")
    ok = w > 0
    return df.loc[ok, list(topics)].astype(float).reset_index(drop=True), w[ok].to_numpy(float), int((~ok).sum())


def load_wvs_us(raw: str) -> Tuple[pd.DataFrame, np.ndarray]:
    """WVS-7 U.S. topic scores (robustness.wvs_us coding and selection) with W_WEIGHT in the same frame."""
    from common.topics import WVS_US_TOPICS
    from robustness import wvs_us

    df = wvs_us.read_raw(raw, "USA", [col for col, _ in wvs_us.ITEMS.values()] + [WEIGHT])
    df = df[df["Q262"] >= 18]
    topics = pd.DataFrame({t: wvs_us.recode(df[col], coding) for t, (col, coding) in wvs_us.ITEMS.items()})[WVS_US_TOPICS]
    topics[WEIGHT] = df[WEIGHT]
    topics = topics[topics[WVS_US_TOPICS].notna().any(axis=1)].reset_index(drop=True)
    return topics[WVS_US_TOPICS], topics[WEIGHT].to_numpy(float)


def load_identical(raw: str) -> Dict[str, Dict[str, Tuple[pd.DataFrame, np.ndarray]]]:
    """robustness.identical_items.load with each respondent's W_WEIGHT carried along."""
    from robustness import identical_items as ii
    from robustness.wvs_us import ITEMS as US_ITEMS

    cols = sorted(set(ii.CN_COLUMNS) | {c for c, _ in US_ITEMS.values()})
    df = pd.read_csv(raw, usecols=["B_COUNTRY_ALPHA", "Q262", WEIGHT, *cols], low_memory=False)
    out = {}
    for item_set, scorer in ii.SCORERS.items():
        scored = {}
        for code, alpha in ii.COUNTRIES.items():
            sub = df[(df["B_COUNTRY_ALPHA"] == alpha) & (df["Q262"] >= 18)].reset_index(drop=True)
            s = scorer(sub)
            s[WEIGHT] = sub[WEIGHT].to_numpy(float)
            scored[code] = s
        items = [c for c in scored["US"].columns if c != WEIGHT]
        keep = [t for t in items if all(X[t].notna().any() for X in scored.values())]
        out[item_set] = {}
        for c, X in scored.items():
            X = X[X[keep].notna().any(axis=1)].reset_index(drop=True)
            out[item_set][c] = (X[keep], X[WEIGHT].to_numpy(float))
    return out


def _same(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return a.shape == b.shape and list(a.columns) == list(b.columns) and bool(
        np.all(np.isclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True)))


# -- analyses ---------------------------------------------------------------------------

def _pairs(src: str) -> List[Tuple[str, str]]:
    from robustness.pair_gaps import main_pairs

    p = main_pairs(src)
    return [(str(a), str(b)) for a, b in zip(p["tid1"], p["tid2"])]


def compare(survey: Dict[str, Dict[str, np.ndarray]], social: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, Dict]:
    """gap_stats for the unweighted and weighted survey |r| (``survey[variant][country]``)."""
    from robustness.pair_gaps import gap_stats

    social = social or {}
    return {v: gap_stats({("US", "Survey"): np.abs(s["US"]), ("CN", "Survey"): np.abs(s["CN"]),
                          **{("US" if k == "US" else "CN", "Social media"): np.abs(a) for k, a in social.items()}})
            for v, s in survey.items()}


def flags(st: Dict[str, Dict]) -> List[str]:
    """Decision rule of the spec on the mean |r| survey gap."""
    u, w = st["unweighted"], st["weighted"]
    out = []
    g, lo, hi = u["gap"]["Survey"]
    gw = w["gap"]["Survey"][0]
    out.append(f"weighted survey gap {gw:.3f} {'OUTSIDE' if not lo <= gw <= hi else 'inside'} the unweighted interval "
               f"[{lo:.3f}, {hi:.3f}]")
    gs = w["gap"]["Social media"][0]
    out.append(f"weighted survey gap {gw:.3f} {'exceeds' if gw > gs else 'NO LONGER EXCEEDS'} the social-media gap {gs:.3f}")
    flagged = (not lo <= gw <= hi) or gw <= gs
    out.append("FLAG: report both in the Results" if flagged else "no flag")
    return out


def spectral_gap(sp: Dict[str, Dict], variant_us: str, variant_cn: str) -> Tuple[float, float, float]:
    """(PR_CN - PR_US) / K with the interval from the independent respondent resamples."""
    u, c = sp["US"][variant_us], sp["CN"][variant_cn]
    k = u["K"]
    d = (c["reps"][:, 0] - u["reps"][:, 0]) / k
    return ((c["point"][0] - u["point"][0]) / k, *np.percentile(d, [2.5, 97.5]))


def run_main(anes: str, wvs: str, anes_weight: str, wvs_weight: str, n_boot: int) -> Dict:
    from common.topics import CN_SURVEY_TOPICS, US_SURVEY_TOPICS
    from robustness.pair_gaps import main_pairs

    data = {"US": load_main(anes, [str(t) for t in US_SURVEY_TOPICS], anes_weight),
            "CN": load_main(wvs, [str(t) for t in CN_SURVEY_TOPICS], wvs_weight)}
    pairs = {"US": _pairs("anes"), "CN": _pairs("wvs")}
    r = {v: {c: pair_r(data[c][0], pairs[c], None if v == "unweighted" else data[c][1]) for c in data}
         for v in ("unweighted", "weighted")}
    checks = []
    for c, src in (("US", "anes"), ("CN", "wvs")):
        stored = main_pairs(src)["pearson"].to_numpy(float)
        d = np.max(np.abs(r["unweighted"][c] - stored))
        checks.append(f"CHECK unweighted r from {Path([anes, wvs][c == 'CN']).name} vs stored {src} correlations: "
                      f"max |dr| {d:.2e} ({'OK' if d < 1e-9 else 'MISMATCH'}); respondents dropped for missing / "
                      f"non-positive weight: {data[c][2]}")
    rng = np.random.default_rng(SEED_RESP)
    sp = {c: spectral_pair(data[c][0], data[c][1], rng, n_boot) for c in ("US", "CN")}
    return {"stats": compare(r), "spectral": sp, "n": {c: len(data[c][0]) for c in data}, "checks": checks,
            "weights": {"US": anes_weight, "CN": wvs_weight}}


def run_wvs_us(raw: str, n_boot: int) -> Dict:
    from common.paths import SURVEY_DIR
    from common.topics import TOPICS_8
    from robustness import wvs_us
    from robustness.pair_gaps import main_abs_r, main_pairs

    X9, w = load_wvs_us(raw)
    ref = wvs_us.build_topics(raw).drop(columns="year")
    checks = [f"CHECK U.S. scores with weights kept equal robustness.wvs_us.build_topics: "
              f"{'OK' if _same(X9, ref) else 'MISMATCH'} ({len(X9)} respondents)"]
    us8 = [str(t) for t in TOPICS_8["wvs_us8"]]
    pairs = _pairs("wvs_us8")
    r_u, r_w = pair_r(X9, pairs), pair_r(X9, pairs, w)
    stored = main_pairs("wvs_us8")["pearson"].to_numpy(float)
    d = np.max(np.abs(r_u - stored))
    checks.append(f"CHECK unweighted U.S. r vs stored wvs_us8 correlations: max |dr| {d:.2e} ({'OK' if d < 1e-9 else 'MISMATCH'})")
    cn = main_abs_r("wvs_8")
    social = {"US": main_abs_r("twitter_8"), "CN": main_abs_r("weibo_8")}
    stats = compare({"unweighted": {"US": r_u, "CN": cn}, "weighted": {"US": r_w, "CN": cn}}, social)
    cn8 = [str(t) for t in TOPICS_8["wvs_8"]]
    Xcn = pd.read_stata(SURVEY_DIR / "wvs.dta", convert_categoricals=False)[cn8].astype(float)
    Xcn = Xcn[Xcn.notna().any(axis=1)].reset_index(drop=True)
    rng = np.random.default_rng(SEED_RESP)
    sp = {"US": spectral_pair(X9[us8], w, rng, n_boot),
          "CN": spectral_pair(Xcn, np.ones(len(Xcn)), rng, n_boot)}   # China unweighted (no weights in wvs.dta)
    return {"stats": stats, "spectral": sp, "n": {"US": int(X9[us8].notna().any(axis=1).sum()), "CN": len(Xcn)},
            "checks": checks}


def run_identical(raw: str, n_boot: int) -> Dict[str, Dict]:
    from robustness import identical_items as ii

    data = load_identical(raw)
    ref = ii.load(raw)
    res = {}
    for item_set, by_c in data.items():
        same = all(_same(by_c[c][0], ref[item_set][c]) for c in by_c)
        pairs = list(itertools.combinations(by_c["US"][0].columns, 2))
        r = {v: {c: pair_r(X, pairs, None if v == "unweighted" else w) for c, (X, w) in by_c.items()}
             for v in ("unweighted", "weighted")}
        rng = np.random.default_rng(SEED_RESP)
        res[item_set] = {
            "stats": compare(r),
            "spectral": {c: spectral_pair(X, w, rng, n_boot) for c, (X, w) in by_c.items()},
            "n": {c: len(X) for c, (X, _) in by_c.items()},
            "K": len(by_c["US"][0].columns),
            "checks": [f"CHECK scores with weights kept equal robustness.identical_items.load ({item_set}): "
                       f"{'OK' if same else 'MISMATCH'}"],
        }
    return res


# -- report -----------------------------------------------------------------------------

def _ci(t, d=3) -> str:
    return f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"


def _spec_lines(sp: Dict, cn_variants=("unweighted", "weighted")) -> List[str]:
    L = []
    for c in ("US", "CN"):
        for v in sp[c]:
            if c == "CN" and v not in cn_variants:
                continue
            s = sp[c][v]
            lo, hi = np.percentile(s["reps"], [2.5, 97.5], axis=0)
            k = s["K"]
            L.append(f"  {c} {v:10s}: PR {s['point'][0]:.3f} [{lo[0]:.3f}, {hi[0]:.3f}] (PR/K {s['point'][0] / k:.3f}); "
                     f"eRank {s['point'][1]:.3f} [{lo[1]:.3f}, {hi[1]:.3f}] (eRank/K {s['point'][1] / k:.3f})")
    return L


def _row(label: str, variant: str, st: Dict, prk) -> List[str]:
    m = st["mean"]
    return [label, variant, f"{m[('US', 'Survey')]:.3f}", f"{m[('CN', 'Survey')]:.3f}", _ci(st["gap"]["Survey"]),
            _ci(st["ratio"]["Survey"], 2), _ci(prk) if prk is not None else "--"]


def report(main: Optional[Dict], wus: Dict, ident: Dict, raw: str, inputs: Dict[str, Optional[str]],
           n_boot: int, prefix: Optional[str] = None) -> Tuple[Path, Path]:
    from common.paths import STATS_DIR, date_prefix, display, report_dir
    from robustness import pair_gaps as pg

    L = ["Paper statistics report  (task: survey_weights_2c)",
         "Generated by robustness/survey_weights.py (SPEC_review_checks_20261213, Task 4).", "",
         "SOURCE: main analysis - " + (f"ANES {inputs['anes']} (weight {main['weights']['US']}), WVS China {inputs['wvs']} "
                                       f"(weight {main['weights']['CN']})" if main else PENDING) + ";",
         f"  WVS-7 raw file {raw} (v6.0): USA (2017) and CHN (2018), Q262 >= 18, weight {WEIGHT};",
         "  stored correlations data/correlation/network_analysis_<src>.csv (WVS China eight topics, social media);",
         "  data/survey/wvs.dta (WVS China eight topics, PR; no weight column, so unweighted).",
         "CALCULATION: weighted Pearson r on pairwise-complete respondents, weights normalized within the pair;",
         "  mean |r| over the topic pairs; gap (U.S. - China), difference of the gaps, ratio: percentile bootstrap over",
         "  topic pairs, 2,000 draws, numpy seed 0, each source independently (robustness.pair_gaps.gap_stats).",
         "  PR / eRank: weighted pairwise-available covariance (weights rescaled to mean 1 in the sample, used as",
         "  frequency weights in dimensions.pairwise_cov: weighted means over every respondent observed on a topic,",
         "  weighted cross-products over the pair's respondents, divided by the pair's weight sum - 1), ridge 1e-6;",
         f"  respondent bootstrap {n_boot:,} draws, numpy seed {SEED_RESP}, the same resamples for unweighted and",
         "  weighted. PR/K gap = (PR China - PR U.S.) / K, interval from the two countries' independent resamples.",
         "DECISION RULE: flag if the weighted survey gap in mean |r| falls outside the interval of the unweighted one,",
         "  or the weighted survey gap no longer exceeds the social-media gap.", ""]
    rows = []

    L.append("RESULT 1. Main analysis: ANES 2020 vs WVS-7 China (nine topics)")
    if main:
        L += ["  " + c for c in main["checks"]]
        L.append(f"  respondents: U.S. {main['n']['US']:,}, China {main['n']['CN']:,}")
        for v in ("unweighted", "weighted"):
            L += ["  " + s for s in pg.lines(main["stats"][v], v)]
        L += _spec_lines(main["spectral"])
        for v in ("unweighted", "weighted"):
            L.append(f"  PR/K gap (China - U.S.), {v}: {_ci(spectral_gap(main['spectral'], v, v))}")
        L += ["  " + f for f in flags(main["stats"])]
        for v in ("unweighted", "weighted"):
            rows.append(_row("ANES vs WVS China", v, main["stats"][v], spectral_gap(main["spectral"], v, v)))
        if main["weights"]["US"] == "V200010b":
            L.append("  NOTE: V200010b is the post-election weight; confirm from the ANES preparation script that every")
            L.append("  topic uses post-election items (V200010a for a topic built only from pre-election items).")
    else:
        L.append("  " + PENDING)
        rows += [["ANES vs WVS China", v] + ["pending"] * 5 for v in ("unweighted", "weighted")]
    L.append("")

    L.append("RESULT 2. Same instrument: WVS-7 United States (wvs_us8) vs WVS China (wvs_8), eight topics")
    L.append("  U.S. survey weighted vs unweighted; China survey UNWEIGHTED in both rows (data/survey/wvs.dta has no weight;")
    L.append("  " + PENDING + "); social media: twitter_8, weibo_8.")
    L += ["  " + c for c in wus["checks"]]
    L.append(f"  respondents: U.S. {wus['n']['US']:,}, China {wus['n']['CN']:,}")
    for v in ("unweighted", "weighted"):
        L += ["  " + s for s in pg.lines(wus["stats"][v], f"U.S. {v}")]
    L += _spec_lines(wus["spectral"], cn_variants=("unweighted",))
    for v in ("unweighted", "weighted"):
        L.append(f"  PR/K gap (China unweighted - U.S. {v}): {_ci(spectral_gap(wus['spectral'], v, 'unweighted'))}")
    L += ["  " + f for f in flags(wus["stats"])] + [""]
    for v in ("unweighted", "weighted"):
        rows.append(_row("WVS U.S. vs WVS China (8 topics)", f"U.S. {v}", wus["stats"][v],
                         spectral_gap(wus["spectral"], v, "unweighted")))

    from robustness.identical_items import DROPPED, LABEL
    for i, (item_set, r) in enumerate(ident.items(), start=3):
        L.append(f"RESULT {i}. Identical items, {LABEL[item_set]} (K = {r['K']}), both countries from the raw file"
                 + (f"; dropped (not fielded in both): {', '.join(DROPPED[item_set])}" if DROPPED.get(item_set) else ""))
        L.append("  PROVISIONAL: the Chinese gender-equality coding of robustness.identical_items is under review (Task 6)."
                 if item_set == "cn_items" else "  (no gender-equality item; Task 6 may still change the shared code)")
        L.append("  Social-media sources: main twitter / weibo (nine topics). Unweighted intervals of the survey gap differ")
        L.append("  slightly from identical_items' own stats file (gap_stats draws all four sources).")
        L += ["  " + c for c in r["checks"]]
        L.append(f"  respondents: U.S. {r['n']['US']:,}, China {r['n']['CN']:,}")
        for v in ("unweighted", "weighted"):
            L += ["  " + s for s in pg.lines(r["stats"][v], v)]
        L += _spec_lines(r["spectral"])
        for v in ("unweighted", "weighted"):
            L.append(f"  PR/K gap (China - U.S.), {v}: {_ci(spectral_gap(r['spectral'], v, v))}")
        L += ["  " + f for f in flags(r["stats"])] + [""]
        for v in ("unweighted", "weighted"):
            rows.append(_row(f"Identical items, {LABEL[item_set]} (provisional)", v, r["stats"][v],
                             spectral_gap(r["spectral"], v, v)))

    name = prefix or date_prefix()
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    stats = STATS_DIR / f"{name}_survey_weights_2c_results_stats.txt"
    stats.write_text("\n".join(L) + "\n")
    tex = report_dir("survey_weights", prefix) / "survey_weights_table.tex"
    tex.write_text(pg.tex_table(
        ["Comparison", "Weights", "U.S. mean $|r|$", "Chinese mean $|r|$", "Gap [95\\% CI]", "Ratio [95\\% CI]",
         "PR/$K$ gap [95\\% CI]"],
        [[c.replace("%", "\\%") for c in row] for row in rows],
        "Survey correlations without and with sampling weights (ANES \\texttt{V200010b}, WVS \\texttt{W\\_WEIGHT}). "
        "Gap and ratio of mean $|r|$, U.S.\\ minus / over China; PR/$K$ gap, China minus U.S.",
        "tab:si-survey-weights"))
    print(display(stats), display(tex), sep="\n")
    return stats, tex


# -- commands ---------------------------------------------------------------------------

def run(anes: Optional[str] = None, wvs: Optional[str] = None, raw: str = RAW, anes_weight: str = "V200010b",
        wvs_weight: str = WEIGHT, n_boot: int = N_BOOT, prefix: Optional[str] = None) -> Tuple[Path, Path]:
    """All checks; the main analysis only when both ``anes`` and ``wvs`` (prepared files with weights) are given."""
    if (anes is None) != (wvs is None):
        raise SystemExit("give both --anes and --wvs (prepared .dta files with the weight column), or neither")
    main = run_main(anes, wvs, anes_weight, wvs_weight, n_boot) if anes else None
    return report(main, run_wvs_us(raw, n_boot), run_identical(raw, n_boot), raw,
                  {"anes": anes, "wvs": wvs}, n_boot, prefix)


def wvs(raw: str = RAW, n_boot: int = N_BOOT, prefix: Optional[str] = None) -> Tuple[Path, Path]:
    """The WVS-U.S. and identical-items checks (runs now); main-analysis rows pending."""
    return run(raw=raw, n_boot=n_boot, prefix=prefix)


if __name__ == "__main__":
    import fire

    fire.Fire({"run": run, "wvs": wvs})
