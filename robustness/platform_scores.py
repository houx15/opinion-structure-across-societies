"""Readers for the platform account scores and posts (SPEC_review_checks_20261213, Tasks 1-3).

ROBUSTNESS ONLY. Shared by robustness/platform_reliability.py (Task 1),
robustness/min_posts.py (Task 2) and robustness/unique_accounts.py (Task 3).
The readers run on the clusters that hold the cleaned opinions (Twitter/X:
Adroit; Weibo: PKU), with the paths of config/config.py.

Account scores (``score_tables``) are the files the main correlations read:

    Twitter/X  <TWITTER_OPINION_DIR>/merged-<topic>.parquet, accounts in
               <LOCATION_DIR>/us_user_ids.json (as analysis.correlation.twitter_correlation)
    Weibo      <WEIBO_OPINION_DIR>/<topic_id>/avg_opinion.parquet (as analysis.correlation.weibo_correlation)

Each holds, per account, the mean stance in every year ("2016".."2023"), the
number of relevant posts in that year ("<year>_count") and the pooled mean
over 2016-2023 ("average" = sum of stances / number of posts). The pooled
number of posts is the sum of the yearly counts.

Posts (``topic_posts``) are read exactly as the cleaning step that built those
files read them (cleaning/twitter/opinion/yearly_opinion_calculator.py,
cleaning/weibo/opinion_aggregation.py); ``verify_posts`` checks, per account,
that the posts give the stored pooled count and mean.
"""

from __future__ import annotations

import glob
import json
import os
from typing import Dict, Iterator, List, Optional

import numpy as np
import pandas as pd

YEARS = [str(y) for y in range(2016, 2024)]
TWITTER_TOPICS: List[str] = ["abo", "gun", "clc", "sxo", "vac", "dpp", "soc", "minwage", "ubi"]
WEIBO_TOPICS: List[str] = ["7", "9", "11", "12", "10", "13", "15", "14", "0"]
TOPICS = {"twitter": TWITTER_TOPICS, "weibo": WEIBO_TOPICS}

# First-wave Twitter/X topics: BERT predictions per day in <TWITTER_DIR>/<folder>/<date>-opinion.pickle4
# (columns author_id, relevance, opinion); the second-wave topics in
# <TWITTER_DIR>/<settings.folder_map[topic]>-opinion/<date>-text.pickle4.
FIRST_WAVE_FOLDERS = {
    "abo": "abortion-opinion",
    "gun": "gun-opinion",
    "clc": "climate-change-opinion",
    "sxo": "sexual-orientation-opinion",
}


def _cfg():
    from config import cfg
    return cfg


def us_user_ids() -> set:
    with open(os.path.join(_cfg().LOCATION_DIR, "us_user_ids.json")) as fh:
        return {int(x) for x in json.load(fh)}


def _check_configured(**paths) -> None:
    for name, value in paths.items():
        if not value or str(value).startswith("/path/to"):
            raise SystemExit(f"config/config.py: {name} is not set ({value!r}); point it to the cleaned data on this server")


def _score_file(platform: str, topic: str) -> str:
    cfg = _cfg()
    if platform == "twitter":
        _check_configured(TWITTER_OPINION_DIR=cfg.TWITTER_OPINION_DIR, LOCATION_DIR=cfg.LOCATION_DIR)
    else:
        _check_configured(WEIBO_OPINION_DIR=cfg.WEIBO_OPINION_DIR)
    if platform == "twitter":
        return os.path.join(cfg.TWITTER_OPINION_DIR, f"merged-{topic}.parquet")
    if platform == "weibo":
        return os.path.join(cfg.WEIBO_OPINION_DIR, str(topic), "avg_opinion.parquet")
    raise ValueError(platform)


def tidy_scores(df: pd.DataFrame, keep_ids: Optional[set] = None) -> pd.DataFrame:
    """One topic's stored score table -> index account (int64), columns
    score (pooled mean clipped to [-2, 2]), raw_average, count (pooled posts),
    and per year y: y (mean) and y_count."""
    df = df.copy()
    df.index = pd.to_numeric(df.index, errors="coerce")
    df = df[df.index.notna()]
    df.index = df.index.astype("int64")
    if keep_ids is not None:
        df = df[df.index.isin(keep_ids)]
    years = [y for y in YEARS if y in df.columns]
    out = pd.DataFrame(index=df.index)
    for y in years:
        out[y] = df[y].astype(float)
        out[f"{y}_count"] = df[f"{y}_count"].fillna(0).astype("int64")
    out["count"] = out[[f"{y}_count" for y in years]].sum(axis=1).astype("int64")
    out["raw_average"] = df["average"].astype(float)
    out["score"] = np.clip(out["raw_average"], -2, 2)
    return out[out["raw_average"].notna()]


def score_tables(platform: str, topics: Optional[List[str]] = None) -> Dict[str, pd.DataFrame]:
    keep = us_user_ids() if platform == "twitter" else None
    tables = {}
    for t in topics or TOPICS[platform]:
        path = _score_file(platform, t)
        tables[t] = tidy_scores(pd.read_parquet(path, engine="fastparquet"), keep)
        print(f"[{platform}] {t}: {len(tables[t]):,} accounts from {path}", flush=True)
    return tables


# -- posts ---------------------------------------------------------------------------

def _year(path: str) -> Optional[str]:
    y = os.path.basename(path)[:4]
    return y if y in YEARS else None


def twitter_posts(topic: str, keep_ids: np.ndarray) -> Iterator[pd.DataFrame]:
    """Relevant posts of one topic (relevance == 1), accounts in ``keep_ids``: user, opinion, year (of the file's date)."""
    from cleaning.settings import TWITTER_DIR, folder_map

    if topic in FIRST_WAVE_FOLDERS:
        pattern = os.path.join(TWITTER_DIR, FIRST_WAVE_FOLDERS[topic], "*-opinion.pickle4")
    else:
        pattern = os.path.join(TWITTER_DIR, f"{folder_map[topic]}-opinion", "*-text.pickle4")
    files = [f for f in sorted(glob.glob(pattern)) if _year(f)]
    if not files:
        raise FileNotFoundError(pattern)
    for f in files:
        d = pd.read_pickle(f)
        d = d[d["relevance"] == 1]
        user = d["author_id"].astype("int64").to_numpy()
        keep = np.isin(user, keep_ids, assume_unique=False)
        yield pd.DataFrame({"user": user[keep], "opinion": d["opinion"].to_numpy(float)[keep],
                            "year": np.int16(_year(f))})


def weibo_posts(topic: str) -> Iterator[pd.DataFrame]:
    """Posts of one topic with a predicted stance (as opinion_aggregation.convert_data_to_opinions): user, opinion, year."""
    import pyarrow.parquet as pq
    from cleaning.settings import WEIBO_TOPIC_KEYWORD_DIR

    _check_configured(WEIBO_TOPIC_KEYWORD_DIR=WEIBO_TOPIC_KEYWORD_DIR)
    files = [f for f in sorted(glob.glob(os.path.join(WEIBO_TOPIC_KEYWORD_DIR, str(topic), "*.parquet"))) if _year(f)]
    if not files:
        raise FileNotFoundError(os.path.join(WEIBO_TOPIC_KEYWORD_DIR, str(topic)))
    for f in files:
        if "opinion" not in pq.ParquetFile(f).schema.names:
            continue
        d = pd.read_parquet(f, engine="fastparquet", columns=["user_id", "opinion"]).dropna(subset=["opinion"])
        user = pd.to_numeric(d["user_id"], errors="coerce")
        ok = user.notna().to_numpy()
        yield pd.DataFrame({"user": user[ok].astype("int64").to_numpy(), "opinion": d["opinion"].to_numpy(float)[ok],
                            "year": np.int16(_year(f))})


def topic_posts(platform: str, topic: str, keep_ids: Optional[set] = None) -> pd.DataFrame:
    if platform == "twitter":
        keep = np.fromiter(keep_ids if keep_ids is not None else us_user_ids(), dtype="int64")
        parts = twitter_posts(topic, np.sort(keep))
    else:
        parts = weibo_posts(topic)
    return pd.concat(list(parts), ignore_index=True)


def verify_posts(posts: pd.DataFrame, scores: pd.DataFrame, tol: float = 1e-6) -> Dict[str, float]:
    """Do the posts reproduce the stored pooled count and mean of every account?"""
    g = posts.groupby("user")["opinion"].agg(["size", "mean"])
    j = scores[["count", "raw_average"]].join(g, how="outer")
    both = j["size"].notna() & j["count"].notna()
    same = both & (j["size"] == j["count"]) & ((j["mean"] - j["raw_average"]).abs() < tol)
    return {"accounts_scores": int(j["count"].notna().sum()), "accounts_posts": int(j["size"].notna().sum()),
            "accounts_matched": int(same.sum()), "share_matched": float(same.sum() / max(len(j), 1))}
