#!/bin/bash
#SBATCH -o job.%j.oss-weibo-followup.out
#SBATCH --partition=C064M0256G
#SBATCH --qos=low
#SBATCH -J oss-weibo-followup
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=houyx15@gmail.com

# Follow-up to the review checks (SPEC_review_checks_20261213, Tasks 0-2), Weibo, PKU server. Runs in turn:
#   1. post-count bands: correlations among accounts with 1, 2, 3-4, 5+ posts on both topics (score files; minutes)
#   2. noise correction: within-account variance from every post with a stance, corrected correlations and
#      PR / eRank (reads every post once, as the split-half step of pku_weibo_checks.slurm did)
#
#   git pull && sbatch robustness/slurm/pku_weibo_followup.slurm        # from the repository root
#
# Inputs (config/config.py): WEIBO_OPINION_DIR/<topic>/avg_opinion.parquet, WEIBO_TOPIC_KEYWORD_DIR/<topic>/<date>.parquet.
# Outputs under <OUTPUT_ROOT>/reports/:
#   20261213_post_count_bands/network_analysis_weibo_band{1,2,3-4,5plus}.csv, weibo_band_composition.csv
#   20261213_noise_corrected/weibo_noise.csv, weibo_pairs.csv, weibo_spectral.json

source ~/.bashrc
conda activate opinion

set -uo pipefail
export MPLBACKEND=Agg
PREFIX=20261213
echo "repo $(pwd) at $(git rev-parse --short HEAD) ($(git rev-parse --abbrev-ref HEAD))"

echo "=== 1. post-count bands ==="
python -m robustness.post_count_bands correlations --platform weibo --prefix "$PREFIX" || echo "[WARN] post-count bands failed"
echo "=== 2. noise correction ==="
python -m robustness.noise_corrected run --platform weibo --prefix "$PREFIX"
echo "Done (exit status $?)."
