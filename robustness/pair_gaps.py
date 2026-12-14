"""Mean |r|, U.S.-China gaps and ratios with the topic-pair bootstrap of the main analysis.

ROBUSTNESS ONLY. Shared by the review checks (SPEC_review_checks_20261213):
every variant reports the mean |r| of each source, the U.S.-China gap in each
medium with its interval, the difference between the two gaps with its
interval, and the ratio of the means with its interval. The bootstrap is the
one of plotting/paper_stats.py (2,000 resamples of each source's topic pairs,
each source resampled independently, numpy seed 0, drawn in the order U.S.
survey, U.S. social media, China survey, China social media), so a variant
that leaves a source unchanged reproduces that source's main intervals.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

SEED = 0
N_BOOT = 2000
ORDER: Tuple[Tuple[str, str], ...] = (("US", "Survey"), ("US", "Social media"), ("CN", "Survey"), ("CN", "Social media"))
MAIN_SOURCES = {("US", "Survey"): "anes", ("US", "Social media"): "twitter",
                ("CN", "Survey"): "wvs", ("CN", "Social media"): "weibo"}


def main_abs_r(src: str) -> np.ndarray:
    """|r| of the 36 topic pairs of a main source, in the order of plotting.figures."""
    from plotting import figures as v4
    return v4.load_pairwise_correlation(src)["correlation"].to_numpy(float)


def main_pairs(src: str):
    from plotting import figures as v4
    return v4.load_pairwise_correlation(src)


def gap_stats(absr: Dict[Tuple[str, str], np.ndarray], n_boot: int = N_BOOT, seed: int = SEED) -> Dict[str, object]:
    """``absr`` maps (country, medium) to the |r| of that source's pairs (missing sources = main)."""
    rng = np.random.default_rng(seed)
    a, boot = {}, {}
    for key in ORDER:
        x = np.asarray(absr[key] if key in absr else main_abs_r(MAIN_SOURCES[key]), float)
        a[key] = x
        boot[key] = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    out: Dict[str, object] = {"mean": {k: float(v.mean()) for k, v in a.items()},
                              "median": {k: float(np.median(v)) for k, v in a.items()},
                              "n_pairs": {k: len(v) for k, v in a.items()}, "gap": {}, "ratio": {}}
    q = lambda x: tuple(float(v) for v in np.quantile(x, [0.025, 0.975]))
    gb = {}
    for m in ("Survey", "Social media"):
        g = out["mean"][("US", m)] - out["mean"][("CN", m)]
        gb[m] = boot[("US", m)] - boot[("CN", m)]
        out["gap"][m] = (g, *q(gb[m]))
        out["ratio"][m] = (out["mean"][("US", m)] / out["mean"][("CN", m)], *q(boot[("US", m)] / boot[("CN", m)]))
    d = gb["Survey"] - gb["Social media"]
    out["gap_difference"] = (out["gap"]["Survey"][0] - out["gap"]["Social media"][0], *q(d))
    out["boot"] = boot
    return out


def ci(t) -> str:
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def lines(stats: Dict[str, object], label: str = "") -> List[str]:
    m = stats["mean"]
    head = f"{label}: " if label else ""
    return [
        f"{head}mean |r| U.S. survey {m[('US', 'Survey')]:.3f}, China survey {m[('CN', 'Survey')]:.3f}, "
        f"U.S. social media {m[('US', 'Social media')]:.3f}, China social media {m[('CN', 'Social media')]:.3f}",
        f"  gap (U.S. - China): survey {ci(stats['gap']['Survey'])}; social media {ci(stats['gap']['Social media'])}",
        f"  survey gap minus social-media gap {ci(stats['gap_difference'])}",
        f"  ratio (U.S. / China): survey {ci(stats['ratio']['Survey'])}; social media {ci(stats['ratio']['Social media'])}",
    ]


def tex_table(header: List[str], rows: List[List[str]], caption: str, label: str) -> str:
    cols = "l" + "r" * (len(header) - 1)
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    return (f"\\begin{{table}}[!ht]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n"
            f"\\begin{{tabular}}{{{cols}}}\n\\hline\n{' & '.join(header)} \\\\\n\\hline\n{body}\n\\hline\n"
            f"\\end{{tabular}}\n\\end{{table}}\n")
