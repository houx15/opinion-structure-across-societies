#!/bin/bash
# Great Britain as a third society (SI S3.16, robustness/great_britain.py), British Twitter/X on Princeton Adroit:
# PR and eRank of twitter-en with the covariance of SI S2.3 (the default formula), covariance and correlation
# matrix. The same two steps as for twitter-us (review_checks_twitter.slurm task 2, task0_apply_twitter.slurm):
#   1. matrix of 2021 from the score files, then robustness.covariance_estimator (point estimates and the user
#      bootstrap, 2,000 draws, seed 20261008)
#   2. per-year eigendecomposition and loadings (dimension_pipeline calculate)
#
#   cd ~/opinion-structure-across-societies && git pull && sbatch robustness/slurm/great_britain_twitter.slurm
#
# Output: $OUTPUT_ROOT/reports/20261217_covariance_estimator/{twitter-en.json,results/{cov,corr}/twitter-en-none-*}
#         $OUTPUT_ROOT/reports/20261217_great_britain_platform/{cov,corr}/twitter-en-*
# Afterwards, on the laptop: copy results/{cov,corr}/twitter-en-none-bootstrap.json and the files of
# 20261217_great_britain_platform/{cov,corr}/ into data/dimension/results/{cov,corr}/, then
#   python -m robustness.great_britain          # the NOT CURRENT mark of entwitter disappears
#SBATCH --job-name=oss-gb-tw
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/network/yh6580/oss/logs/gb-tw-%j.out

set -euo pipefail
export PATH=$HOME/.conda/envs/py310/bin:$PATH
export MPLBACKEND=Agg OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
cd $HOME/opinion-structure-across-societies
echo "repo at $(git rev-parse --short HEAD)"
PREFIX=20261217

python -c "from analysis.dimension.dimension_pipeline import convert_and_save_twitter_data as f; f('en')"
python -m robustness.covariance_estimator run --stems twitter-en --per_year 2021 --prefix "$PREFIX"

OUT=$(python -c "from common.paths import REPORT_DIR; print(REPORT_DIR)")/${PREFIX}_great_britain_platform
for m in cov corr; do
    python -m analysis.dimension.dimension_pipeline calculate twitter --mode en --matrix $m
    mkdir -p "$OUT/$m"
    RES=$(python -c "from common.paths import dimension_results_dir; print(dimension_results_dir('$m'))")
    cp -p "$RES"/twitter-en-*.csr-none.json "$RES"/twitter-en-*.csr-loadings.json \
          "$RES"/twitter-en-none-loadings-summary.txt "$RES"/twitter-en-none-summary.json "$OUT/$m/"
done
ls -l "$OUT"/*
echo "Done."
