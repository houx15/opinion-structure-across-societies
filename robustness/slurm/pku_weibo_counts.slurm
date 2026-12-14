#!/bin/bash
#SBATCH --job-name=oss_weibo_counts
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=03:00:00

# Review checks (outputs/writing/SPEC_review_checks_20261213.md), Weibo, PKU server.
# Task 3: distinct accounts (unique_accounts count) and Task 2: correlations with a minimum
# number of posts per account and topic, m = 1, 2, 3, 5 (min_posts correlations).
# Reads only the score files <WEIBO_OPINION_DIR>/<topic>/avg_opinion.parquet (config/config.py).
#
#   sbatch robustness/slurm/pku_weibo_counts.slurm            # from the repository root
#
# Writes <OUTPUT_ROOT>/reports/20261213_unique_accounts/weibo_unique_accounts.json
#        <OUTPUT_ROOT>/reports/20261213_min_posts/network_analysis_weibo_min{1,2,3,5}.csv

source ~/miniconda3/etc/profile.d/conda.sh
conda activate opinion

# Repo checkout (edit if yours is elsewhere), on branch review-checks-20261213.
REPO_DIR=${REPO_DIR:-/lustre/home/2401111059/opinion-structure-across-societies}
cd "$REPO_DIR"

set -euo pipefail
export MPLBACKEND=Agg
PREFIX=20261213
echo "repo $(pwd) at $(git rev-parse --short HEAD) ($(git rev-parse --abbrev-ref HEAD))"

echo "=== Task 3: unique Weibo accounts ==="
python -m robustness.unique_accounts count --platform weibo --prefix "$PREFIX"

echo "=== Task 2: minimum posts per account ==="
python -m robustness.min_posts correlations --platform weibo --prefix "$PREFIX"

echo "Done."
