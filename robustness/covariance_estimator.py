"""Task 0 (SPEC_review_checks_20261213): the pairwise-available covariance as the SI defines it.

ROBUSTNESS / CORRECTION. ``analysis.dimension.dimensions.pairwise_cov`` now
computes SI S2.3's estimator (deviations from each topic's mean over every row
observed on it, summed over the rows observed on both topics); the formula
used before 2026-12-13 is kept as ``legacy=True``. This module computes, for
every matrix of the main analysis and of the dimensionality checks, PR and
eRank under both formulas, for the covariance matrix (main analysis) and the
correlation matrix (check of S3.14), with the respondent / user bootstrap of
``spectral_bootstrap`` (2,000 draws, seed 20261008; one set of resample
weights is shared by the four variants, so their differences are paired).

Step 1, ``run`` (here for surveys; on the clusters for Twitter/X and Weibo):

    python -m robustness.covariance_estimator run --stems anes,wvs,...     # data/dimension/csr/<stem>/
    python -m robustness.covariance_estimator run --stems weibo --per_year 2021

writes ``outputs/reports/<date>_covariance_estimator/<stem>.json`` (point,
interval and replicates of every variant, per yearly matrix and averaged over
years) and, for the corrected estimator, files in the format of
``spectral_bootstrap`` under ``.../results/<cov|corr>/<stem>-none[-<year>]-bootstrap.json``
and ``<stem>-none-summary.json`` (to be copied to data/dimension/results/ once
the numbers are accepted).

Step 2, ``report`` (here): reads the json files (local and copied from the
clusters), checks that the legacy point estimates reproduce the stored results
in data/dimension/results/, and writes
``outputs/stats/<date>_covariance_estimator_2c_results_stats.txt``: old and new
values side by side for every source, and the U.S.-China gap in each medium
(PR/K, eRank/K) under both, with intervals.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy import sparse

from analysis.dimension.dimensions import cov_to_corr, pairwise_cov, regularize, spectral_effective_ranks_from_lam
from common.paths import CSR_DIR, STATS_DIR, date_prefix, dimension_results_dir, display, report_dir

N_BOOT = 2000
SEED = 20261008
VARIANTS = ("new_cov", "new_corr", "old_cov", "old_corr")   # (formula, matrix)
METRICS = ("PR", "eRank")

# Two-country stems (main analysis and dimensionality checks).
SURVEY_STEMS = ("anes", "wvs", "anes_media", "wvs_media", "anes_8", "wvs_8", "wvs_us", "wvs_us8")
PLATFORM_STEMS = ("twitter-us", "weibo", "twitter-us_8", "weibo_8")
# Gap rows of the report: (label, U.S. stem, China stem).
GAPS = (
    ("Survey", "anes", "wvs"),
    ("Social media", "twitter-us", "weibo"),
    ("Survey, social-media users", "anes_media", "wvs_media"),
    ("Survey, eight topics", "anes_8", "wvs_8"),
    ("Social media, eight topics", "twitter-us_8", "weibo_8"),
    ("Survey, WVS U.S. (eight topics)", "wvs_us8", "wvs_8"),
    ("Social media, 2021", "twitter-us@2021", "weibo@2021"),
)


def out_dir(prefix: Optional[str] = None) -> Path:
    return report_dir("covariance_estimator", prefix)


def _indicator(X: sparse.csr_matrix) -> sparse.csr_matrix:
    B = X.copy()
    B.data = np.ones_like(B.data)
    return B


def spectra(X, B, w) -> Dict[str, np.ndarray]:
    """PR, eRank (and the negative-eigenvalue mass) of the four variants for one weighting."""
    out = {}
    for legacy, tag in ((False, "new"), (True, "old")):
        cov = pairwise_cov(X, B, w, legacy=legacy)
        for matrix, M in (("cov", cov), ("corr", cov_to_corr(cov))):
            lam = np.linalg.eigvalsh(regularize(M))
            pr, er, _ = spectral_effective_ranks_from_lam(lam)
            neg = float(-lam[lam < 0].sum() / np.abs(lam).sum())
            out[f"{tag}_{matrix}"] = np.array([pr, er, neg])
    return out


def bootstrap_file(X, n_boot: int, rng) -> Dict[str, Dict[str, np.ndarray]]:
    """Point (3,) and replicates (n_boot, 2) of every variant for one matrix."""
    X = sparse.csr_matrix(X, dtype=float)
    B = _indicator(X)
    n = X.shape[0]
    point = spectra(X, B, None)
    reps = {v: np.zeros((n_boot, 2)) for v in VARIANTS}
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n, size=n), minlength=n).astype(float)
        s = spectra(X, B, w)
        for v in VARIANTS:
            reps[v][b] = s[v][:2]
    return {v: {"point": point[v], "reps": reps[v]} for v in VARIANTS}


def _summary(point: np.ndarray, reps: np.ndarray, alpha: float = 0.05) -> Dict[str, object]:
    d: Dict[str, object] = {}
    for j, m in enumerate(METRICS):
        d[m] = float(point[j])
        d[f"{m}_lo"] = float(np.quantile(reps[:, j], alpha / 2))
        d[f"{m}_hi"] = float(np.quantile(reps[:, j], 1 - alpha / 2))
        d[f"{m}_se"] = float(reps[:, j].std(ddof=1))
        d[f"{m}_reps"] = reps[:, j].tolist()
    return d


def run_stem(stem: str, csr_root: Optional[str] = None, n_boot: int = N_BOOT, seed: int = SEED,
             per_year: Sequence[int] = (), prefix: Optional[str] = None) -> Optional[Path]:
    folder = Path(csr_root or CSR_DIR) / stem
    files = sorted(folder.glob("*.csr.npz"))
    if not files:
        print(f"[{stem}] skipped: no matrices in {folder}")
        return None
    matrices = [sparse.load_npz(f) for f in files]
    years = [f.name.split(".")[0] for f in files]
    K = int(matrices[0].shape[1])
    print(f"[{stem}] {len(files)} matrix file(s) from {folder}, K={K}, n_boot={n_boot}", flush=True)

    # Averaged over years with one rng (as spectral_bootstrap.bootstrap_matrices).
    rng = np.random.default_rng(seed)
    per_file = []
    for y, X in zip(years, matrices):
        per_file.append(bootstrap_file(X, n_boot, rng))
        print(f"  {y}: " + ", ".join(f"{v} PR {per_file[-1][v]['point'][0]:.3f}" for v in VARIANTS), flush=True)
    res: Dict[str, object] = {"stem": stem, "K": K, "files": [f.name for f in files], "rows": [int(X.shape[0]) for X in matrices],
                              "n_boot": n_boot, "seed": seed, "source": display(folder), "variants": {}, "years": {}}
    for v in VARIANTS:
        point = np.mean([pf[v]["point"] for pf in per_file], axis=0)
        reps = np.mean([pf[v]["reps"] for pf in per_file], axis=0)
        res["variants"][v] = {**_summary(point, reps), "neg_eig_mass": float(point[2]),
                              "per_file": {y: [float(x) for x in pf[v]["point"]] for y, pf in zip(years, per_file)}}

    # Single-year checks: that year's matrix with its own rng(seed), as spectral_bootstrap.run(year=...).
    for y in [str(y) for y in per_year]:
        if y not in years:
            continue
        one = bootstrap_file(matrices[years.index(y)], n_boot, np.random.default_rng(seed))
        res["years"][y] = {v: {**_summary(one[v]["point"], one[v]["reps"]), "neg_eig_mass": float(one[v]["point"][2])}
                           for v in VARIANTS}

    d = out_dir(prefix)
    path = d / f"{stem}.json"
    path.write_text(json.dumps(res))
    # Corrected estimator in the format of spectral_bootstrap / dimension_pipeline.
    for matrix in ("cov", "corr"):
        v = f"new_{matrix}"
        rdir = d / "results" / matrix
        rdir.mkdir(parents=True, exist_ok=True)
        meta = {"stem": stem, "matrix": matrix, "files": res["files"], "n_boot": n_boot, "seed": seed, "alpha": 0.05,
                "unit": "rows (respondents / users) resampled with replacement within each file"}
        keep = {k: res["variants"][v][k] for k in res["variants"][v] if k[:2] in ("PR", "eR")}
        (rdir / f"{stem}-none-bootstrap.json").write_text(json.dumps({**meta, **keep}, indent=2))
        pf = res["variants"][v]["per_file"]
        (rdir / f"{stem}-none-summary.json").write_text(json.dumps(
            {"PR": [pf[y][0] for y in years], "eRank": [pf[y][1] for y in years]}, indent=2))
        for y, yr in res["years"].items():
            keep = {k: yr[v][k] for k in yr[v] if k[:2] in ("PR", "eR")}
            (rdir / f"{stem}-none-{y}-bootstrap.json").write_text(json.dumps({**meta, "files": [f"{y}.csr.npz"], **keep}, indent=2))
    print(f"[{stem}] saved {path}", flush=True)
    return path


def run(stems: Sequence[str] = SURVEY_STEMS, csr_root: Optional[str] = None, n_boot: int = N_BOOT,
        seed: int = SEED, per_year: Sequence[int] = (), prefix: Optional[str] = None) -> List[Path]:
    if isinstance(stems, str):
        stems = [s.strip() for s in stems.split(",") if s.strip()]
    if isinstance(per_year, (int, str)):
        per_year = [int(y) for y in str(per_year).split(",") if str(y).strip()]
    paths = [run_stem(s, csr_root, n_boot, seed, per_year, prefix) for s in stems]
    return [p for p in paths if p is not None]


# -- report (here) ------------------------------------------------------------------

def _load(dirs: Sequence[Path]) -> Dict[str, dict]:
    res = {}
    for d in dirs:
        for f in sorted(Path(d).glob("*.json")):
            res[f.stem] = json.loads(f.read_text())
    return res


def _entry(res: Dict[str, dict], key: str, variant: str) -> Optional[dict]:
    stem, _, year = key.partition("@")
    if stem not in res:
        return None
    r = res[stem]
    return r["years"].get(year, {}).get(variant) if year else r["variants"][variant]


def _ci(a: np.ndarray) -> str:
    lo, hi = np.quantile(a, [0.025, 0.975])
    return f"[{lo:.3f}, {hi:.3f}]"


def report(dirs: Sequence[str] = (), prefix: Optional[str] = None) -> Path:
    """Stats file from every <stem>.json in ``dirs`` (default: today's report folder)."""
    if isinstance(dirs, str):
        dirs = [s for s in dirs.split(",") if s]
    dirs = [Path(d) for d in dirs] or [out_dir(prefix)]
    res = _load(dirs)
    L = ["Paper statistics report  (task: covariance_estimator_2c)",
         "Generated by robustness/covariance_estimator.py (SPEC_review_checks_20261213, Task 0).", "",
         "SOURCE: " + "; ".join(display(d) for d in dirs) + " (one json per matrix, from `run`);",
         "  stored results of the old formula: data/dimension/results/<cov|corr>/<stem>-none-summary.json.",
         "CALCULATION: new = SI S2.3, cov_ij = sum over O_ij of (x_i - mu_i)(x_j - mu_j) / (C_ij - 1), mu over all rows",
         "  observed on the topic; old = (sum over O_ij of x_i x_j - C_ij mu_i mu_j) / (C_ij - 1). Ridge 1e-6, negative",
         "  eigenvalues dropped; corr = the same matrix rescaled to unit diagonal. Sources with several yearly matrices:",
         "  mean over years. 95% CI: percentile bootstrap of rows within each matrix (2,000 draws, seed 20261008), the",
         "  same resample weights for the four variants; gap intervals combine the two sources' independent replicates.",
         "  K = number of topics; PR/K and eRank/K as in Fig. 3.", ""]

    # Reproduction of the stored (old) results.
    L.append("CHECK: old formula reproduces the stored point estimates (|difference| < 1e-6)")
    for stem in sorted(res):
        for matrix in ("cov", "corr"):
            p = dimension_results_dir(matrix) / f"{stem}-none-summary.json"
            if not p.exists():
                continue
            ref = json.loads(p.read_text())
            got = res[stem]["variants"][f"old_{matrix}"]
            ok = all(abs(float(np.mean(ref[m])) - got[m]) < 1e-6 for m in METRICS)
            L.append(f"  {stem:14s} {matrix:4s} stored PR {np.mean(ref['PR']):.4f} eRank {np.mean(ref['eRank']):.4f}; "
                     f"old here PR {got['PR']:.4f} eRank {got['eRank']:.4f}  {'OK' if ok else 'MISMATCH'}")
    L.append("")

    for matrix, title in (("cov", "covariance matrix (main analysis)"), ("corr", "correlation matrix (check of S3.14)")):
        L.append(f"RESULT ({title}): every source, old and new")
        L.append(f"  {'source':22s} {'K':>2s}  {'PR old':>7s} {'PR new [95% CI]':>24s}  {'eRank old':>9s} {'eRank new [95% CI]':>24s}  neg. eig. mass old/new")
        keys = list(res) + [f"{s}@{y}" for s in res for y in res[s]["years"]]
        for key in keys:
            o, n = _entry(res, key, f"old_{matrix}"), _entry(res, key, f"new_{matrix}")
            K = res[key.split("@")[0]]["K"]
            L.append(f"  {key:22s} {K:2d}  {o['PR']:7.3f} {n['PR']:7.3f} [{n['PR_lo']:.3f}, {n['PR_hi']:.3f}]"
                     f"  {o['eRank']:9.3f} {n['eRank']:7.3f} [{n['eRank_lo']:.3f}, {n['eRank_hi']:.3f}]"
                     f"  {o['neg_eig_mass']:.3f}/{n['neg_eig_mass']:.3f}")
        L.append("")
        L.append(f"RESULT ({title}): U.S. - China gap in PR/K and eRank/K, old and new")
        gaps = {}
        for label, us, cn in GAPS:
            row = [f"  {label:34s}"]
            for tag in ("old", "new"):
                a, b = _entry(res, us, f"{tag}_{matrix}"), _entry(res, cn, f"{tag}_{matrix}")
                if a is None or b is None:
                    row.append(f"{tag}: (missing {us if a is None else cn})")
                    continue
                Ka, Kb = res[us.split('@')[0]]["K"], res[cn.split('@')[0]]["K"]
                for m in METRICS:
                    g = a[m] / Ka - b[m] / Kb
                    reps = np.asarray(a[f"{m}_reps"]) / Ka - np.asarray(b[f"{m}_reps"]) / Kb
                    gaps[(label, tag, m)] = (g, reps)
                    row.append(f"{tag} {m}/K {g:+.3f} {_ci(reps)}")
            L.append("; ".join(row))
        for tag in ("old", "new"):
            for m in METRICS:
                s, p = gaps.get(("Survey", tag, m)), gaps.get(("Social media", tag, m))
                if s is not None and p is not None:
                    L.append(f"  {tag}: survey gap minus social-media gap in {m}/K = {s[0] - p[0]:+.3f}, "
                             f"95% CI {_ci(s[1] - p[1])}")
        L.append("")
    path = STATS_DIR / f"{prefix or date_prefix()}_covariance_estimator_2c_results_stats.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n")
    print(path)
    return path


if __name__ == "__main__":
    import fire

    fire.Fire({"run": run, "report": report})
