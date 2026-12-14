#!/bin/bash
# Review checks of SPEC_review_checks_20261213 on Weibo (PKU cluster; run by Yuxin).
#
# Before submitting:
#   1. Update the repository on the cluster to this version and check config/config.py:
#      WEIBO_OPINION_DIR        (<topic>/avg_opinion.parquet, as for the main correlations)
#      WEIBO_TOPIC_KEYWORD_DIR  (<topic>/<date>.parquet with user_id, opinion: the post-level predictions)
#      DATA_ROOT / OUTPUT_ROOT  (where data/dimension/csr/ and outputs/ go)
#   2. Edit the three lines marked EDIT below (partition, python environment, log folder).
#   3. From the repository root:
#        sbatch robustness/slurm/review_checks_weibo.slurm               # all four steps (array 0-3)
#        sbatch --array=0 robustness/slurm/review_checks_weibo.slurm     # one step only
#
# Array task 0: Tasks 2 + 3 (min posts, unique accounts; score files only, minutes)
#            1: Task 1 (split-half reliability; reads every post with a stance, several hours)
#            2: Task 0 on weibo (eight yearly matrices + the 2021 matrix alone, 2,000 draws; long)
#            3: Task 0 on weibo_8 (the same without topic 0)
# Each step writes under $OUTPUT_ROOT/reports/<date>_<task>/ ; see outputs/writing/RUN_review_checks_20261213.md
# for what to bring back.
#SBATCH --job-name=oss-review-wb
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --partition=CHANGE_ME                      # EDIT: partition of the PKU cluster
#SBATCH --output=logs/review-wb-%A_%a.out          # EDIT: log folder (must exist before sbatch)

set -euo pipefail
PYTHON=${PYTHON:-python}                           # EDIT: e.g. PYTHON=$HOME/miniconda3/envs/<env>/bin/python
export MPLBACKEND=Agg OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
cd "${SLURM_SUBMIT_DIR:-.}"
PREFIX=${PREFIX:-$(date +%Y%m%d)}
$PYTHON --version

# Yearly matrices <DATA_ROOT>/dimension/csr/weibo/<year>.csr.npz (as dimension_pipeline transform --social),
# built only if they are not there yet.
ensure_weibo_csr() {
  $PYTHON -c "
from common.paths import CSR_DIR
if not sorted((CSR_DIR / 'weibo').glob('*.csr.npz')):
    from analysis.dimension.dimension_pipeline import convert_and_save_weibo_data
    convert_and_save_weibo_data()
print(sorted(p.name for p in (CSR_DIR / 'weibo').glob('*.csr.npz')))
"
}

case "${SLURM_ARRAY_TASK_ID:-0}" in
  0)
    $PYTHON -m robustness.unique_accounts count --platform weibo --prefix "$PREFIX"
    $PYTHON -m robustness.min_posts correlations --platform weibo --prefix "$PREFIX"
    ;;
  1)
    $PYTHON -m robustness.platform_reliability reliability --platform weibo --prefix "$PREFIX"
    ;;
  2)
    ensure_weibo_csr
    $PYTHON -m robustness.covariance_estimator run --stems weibo --per_year 2021 --prefix "$PREFIX"
    ;;
  3)
    ensure_weibo_csr
    $PYTHON -c "from robustness.topics8 import subset_matrices as f; f('weibo_8')"
    $PYTHON -m robustness.covariance_estimator run --stems weibo_8 --prefix "$PREFIX"
    ;;
esac
