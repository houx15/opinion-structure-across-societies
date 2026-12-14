#!/bin/bash
# Follow-up to the review checks (SPEC_review_checks_20261213, Tasks 0-2) on U.S. Twitter/X (Princeton Adroit). In turn:
#   1. post-count bands: correlations among accounts with 1, 2, 3-4, 5+ posts on both topics (score files; minutes)
#   2. noise correction: within-account variance from every relevant post, corrected correlations and
#      PR / eRank (reads every post once, about half an hour)
#
#   cd ~/opinion-structure-across-societies && sbatch robustness/slurm/review_followup_twitter.slurm
#
# Outputs: $OUTPUT_ROOT/reports/20261213_{post_count_bands,noise_corrected}/
#SBATCH --job-name=oss-followup-tw
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/network/yh6580/oss/logs/followup-tw-%j.out

set -euo pipefail
export PATH=$HOME/.conda/envs/py310/bin:$PATH
export MPLBACKEND=Agg OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
cd $HOME/opinion-structure-across-societies
PREFIX=20261213
echo "repo at $(git rev-parse --short HEAD)"

python -m robustness.post_count_bands correlations --platform twitter --prefix "$PREFIX"
python -m robustness.noise_corrected run --platform twitter --prefix "$PREFIX"
