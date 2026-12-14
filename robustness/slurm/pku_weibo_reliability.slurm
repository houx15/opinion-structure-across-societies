#!/bin/bash
#SBATCH --job-name=oss_weibo_reliability
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=48:00:00

# Review checks (outputs/writing/SPEC_review_checks_20261213.md), Weibo, PKU server.
# Task 1: split-half reliability of account scores, nine topics x 20 random splits.
# Reads every post with a stance in <WEIBO_TOPIC_KEYWORD_DIR>/<topic>/<date>.parquet (user_id, opinion)
# and, to check them, the scores <WEIBO_OPINION_DIR>/<topic>/avg_opinion.parquet (config/config.py).
#
#   sbatch robustness/slurm/pku_weibo_reliability.slurm
#   sbatch robustness/slurm/pku_weibo_reliability.slurm 7,9      # only these topic ids (default: all nine)
#
# Writes <OUTPUT_ROOT>/reports/20261213_platform_reliability/weibo_reliability.csv (rewritten after each topic).
# Check the verify_share_matched column: 1.000 = the posts reproduce every stored account score.
# If it is not 1.000 for a topic, stop and report it.

source ~/miniconda3/etc/profile.d/conda.sh
conda activate opinion

# Repo checkout (edit if yours is elsewhere), on branch review-checks-20261213.
REPO_DIR=${REPO_DIR:-/lustre/home/2401111059/opinion-structure-across-societies}
cd "$REPO_DIR"

set -euo pipefail
export MPLBACKEND=Agg
PREFIX=20261213
TOPICS="${1:-}"
echo "repo $(pwd) at $(git rev-parse --short HEAD) ($(git rev-parse --abbrev-ref HEAD))"

echo "=== Task 1: split-half reliability, Weibo ${TOPICS:-all nine topics} ==="
if [ -n "$TOPICS" ]; then
    python -m robustness.platform_reliability reliability --platform weibo --topics "$TOPICS" --prefix "$PREFIX"
else
    python -m robustness.platform_reliability reliability --platform weibo --prefix "$PREFIX"
fi

echo "Done."
