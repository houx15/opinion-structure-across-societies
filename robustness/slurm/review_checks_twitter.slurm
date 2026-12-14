#!/bin/bash
# Review checks of SPEC_review_checks_20261213 on U.S. Twitter/X (Princeton Adroit).
# Array task 0: Tasks 2 + 3 (min posts, unique accounts; score files only, minutes)
#            1: Task 1 (split-half reliability; reads every relevant post, a few hours)
#            2: Task 0 (old vs new covariance estimator on twitter-us and twitter-us_8, 2,000 draws)
#
#   cd ~/opinion-structure-across-societies && sbatch robustness/slurm/review_checks_twitter.slurm
#   sbatch --array=1 robustness/slurm/review_checks_twitter.slurm      # one step only
#
# Outputs: $OUTPUT_ROOT/reports/<date>_{min_posts,unique_accounts,platform_reliability,covariance_estimator}/
# (OUTPUT_ROOT and the data paths come from config/config.py).
#SBATCH --job-name=oss-review-tw
#SBATCH --array=0-2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/network/yh6580/oss/logs/review-tw-%A_%a.out

set -euo pipefail
export PATH=$HOME/.conda/envs/py310/bin:$PATH
export MPLBACKEND=Agg OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
cd $HOME/opinion-structure-across-societies
PREFIX=${PREFIX:-$(date +%Y%m%d)}
python --version

case "${SLURM_ARRAY_TASK_ID:-0}" in
  0)
    python -m robustness.unique_accounts count --platform twitter --prefix "$PREFIX"
    python -m robustness.min_posts correlations --platform twitter --prefix "$PREFIX"
    ;;
  1)
    python -m robustness.platform_reliability reliability --platform twitter --prefix "$PREFIX"
    ;;
  2)
    # twitter-us yearly matrices from the score files (as dimension_pipeline transform --social), then the
    # eight-topic subset; both written under $DATA_ROOT/dimension/csr/.
    python -c "from analysis.dimension.dimension_pipeline import convert_and_save_twitter_data as f; f('us')"
    python -c "from robustness.topics8 import subset_matrices as f; f('twitter-us_8')"
    python -m robustness.covariance_estimator run --stems twitter-us,twitter-us_8 --per_year 2021 --prefix "$PREFIX"
    ;;
esac
