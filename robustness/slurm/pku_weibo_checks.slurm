#!/bin/bash
#SBATCH --job-name=oss_weibo_checks
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=48:00:00

# Review checks (outputs/writing/SPEC_review_checks_20261213.md), Weibo, PKU server. Runs in turn:
#   1. Task 3  unique accounts                      (score files; minutes)
#   2. Task 2  correlations with >= m posts, m = 1, 2, 3, 5 (score files; minutes)
#   3. Task 7  BERT relevance metrics from the fine-tuning logs (minutes)
#   4. Task 1  split-half reliability, nine topics x 20 splits (every post with a stance; hours)
# Steps 1-3 do not stop the job if they fail (see the log); step 4 runs regardless.
# Task 0 (covariance) is the separate job pku_weibo_covariance.slurm.
#
#   sbatch robustness/slurm/pku_weibo_checks.slurm                       # from the repository root
#   sbatch robustness/slurm/pku_weibo_checks.slurm /path/to/bert/logs    # if BERT_LOG_DIR in config is not set
#
# Inputs (config/config.py): WEIBO_OPINION_DIR/<topic>/avg_opinion.parquet, WEIBO_TOPIC_KEYWORD_DIR/<topic>/<date>.parquet,
# BERT_LOG_DIR/topic-<t>/run-<i>-<task>/log.txt. Outputs under <OUTPUT_ROOT>/reports/:
#   20261213_unique_accounts/weibo_unique_accounts.json
#   20261213_min_posts/network_analysis_weibo_min{1,2,3,5}.csv
#   <date>_descriptive_stats_weibo_bert/bert_evaluation{,_summary}.csv
#   20261213_platform_reliability/weibo_reliability.csv   (check verify_share_matched = 1.000)

source ~/miniconda3/etc/profile.d/conda.sh
conda activate opinion

# Repo checkout (edit if yours is elsewhere), on branch review-checks-20261213.
REPO_DIR=${REPO_DIR:-/lustre/home/2401111059/opinion-structure-across-societies}
cd "$REPO_DIR"

set -uo pipefail
export MPLBACKEND=Agg
PREFIX=20261213
LOG_DIR="${1:-}"
echo "repo $(pwd) at $(git rev-parse --short HEAD) ($(git rev-parse --abbrev-ref HEAD))"

echo "=== 1. Task 3: unique Weibo accounts ==="
python -m robustness.unique_accounts count --platform weibo --prefix "$PREFIX" || echo "[WARN] Task 3 failed"

echo "=== 2. Task 2: minimum posts per account ==="
python -m robustness.min_posts correlations --platform weibo --prefix "$PREFIX" || echo "[WARN] Task 2 failed"

echo "=== 3. Task 7: BERT relevance metrics from the fine-tuning logs ==="
if [ -n "$LOG_DIR" ]; then
    python -m cleaning.descriptive_stats bert --log_dir "$LOG_DIR" --tag weibo_bert --all_topics || echo "[WARN] Task 7 failed"
else
    python -m cleaning.descriptive_stats bert --tag weibo_bert --all_topics || echo "[WARN] Task 7 failed"
fi

echo "=== 4. Task 1: split-half reliability ==="
python -m robustness.platform_reliability reliability --platform weibo --prefix "$PREFIX"
status=$?

echo "Done (Task 1 exit status $status)."
exit $status
