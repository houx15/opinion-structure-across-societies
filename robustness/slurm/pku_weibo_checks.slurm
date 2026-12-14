#!/bin/bash
#SBATCH -o job.%j.oss-weibo-checks.out
#SBATCH --partition=C064M0256G
#SBATCH --qos=low
#SBATCH -J oss-weibo-checks
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=2401111059@stu.pku.edu.cn

# Review checks (outputs/writing/SPEC_review_checks_20261213.md), Weibo, PKU server. Runs in turn:
#   1. Task 3  unique accounts                      (score files; minutes)
#   2. Task 2  correlations with >= m posts, m = 1, 2, 3, 5 (score files; minutes)
#   3. Task 7  BERT relevance metrics from the fine-tuning logs (minutes)
#   4. Task 1  split-half reliability, nine topics x 20 splits (every post with a stance; hours)
# Steps 1-3 do not stop the job if they fail (see the log); step 4 runs regardless.
# Task 0 (covariance) is the separate job pku_weibo_covariance.slurm.
#
#   sbatch robustness/slurm/pku_weibo_checks.slurm                       # from the repository root
#   sbatch robustness/slurm/pku_weibo_checks.slurm /path/to/bert/logs    # another log folder for Task 7
# Task 7 reads the BERT training folder /lustre/home/2401111059/bert-training (its logs/ and job.*.out);
# override with sbatch --export=ALL,BERT_TRAIN_DIR=/path ...
#
# Inputs (config/config.py): WEIBO_OPINION_DIR/<topic>/avg_opinion.parquet, WEIBO_TOPIC_KEYWORD_DIR/<topic>/<date>.parquet.
# Outputs under <OUTPUT_ROOT>/reports/:
#   20261213_unique_accounts/weibo_unique_accounts.json
#   20261213_min_posts/network_analysis_weibo_min{1,2,3,5}.csv
#   20261213_weibo_bert_records/ (log layout, configs.py, metric lines of the training jobs)
#   <date>_descriptive_stats_weibo_bert/bert_evaluation{,_summary}.csv (if the logs parse)
#   20261213_platform_reliability/weibo_reliability.csv   (check verify_share_matched = 1.000)

source ~/.bashrc
conda activate opinion

# Submit from the repository root (wm2 checkout, branch review-checks-20261213); the job runs there.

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
# The Weibo fine-tuning ran in BERT_TRAIN_DIR (train.py logs per run under logs/, Slurm outputs
# job.<id>.binary-<topic>.out / job.<id>.regression-<topic>.out next to it).
BERT_TRAIN_DIR=${BERT_TRAIN_DIR:-/lustre/home/2401111059/bert-training}
LOG_DIR="${LOG_DIR:-$BERT_TRAIN_DIR/logs}"
REC_DIR=$(python -c "from common.paths import report_dir; print(report_dir('weibo_bert_records', '$PREFIX'))")
# Raw records, kept whatever the parser below makes of them: the layout of the log folder, the
# training configs, and every metric line of the training jobs' outputs.
find "$LOG_DIR" -maxdepth 4 | head -500 > "$REC_DIR/log_dir_layout.txt" || true
ls -la "$BERT_TRAIN_DIR" > "$REC_DIR/bert_training_dir.txt" || true
cp "$BERT_TRAIN_DIR"/configs.py "$REC_DIR"/ || true
for f in "$BERT_TRAIN_DIR"/job.*.binary-*.out "$BERT_TRAIN_DIR"/job.*.regression-*.out "$BERT_TRAIN_DIR"/job.*.test-binary-*.out; do
    [ -e "$f" ] || continue
    echo "##### $(basename "$f")"
    grep -iE "precision|recall|auc|accuracy|f1|rmse|eval_|test" "$f" | tail -60
done > "$REC_DIR/training_job_metrics.txt" || true
echo "raw records in $REC_DIR"
python -m cleaning.descriptive_stats bert --log_dir "$LOG_DIR" --tag weibo_bert --all_topics || echo "[WARN] Task 7 parser failed (raw records are in $REC_DIR)"

echo "=== 4. Task 1: split-half reliability ==="
python -m robustness.platform_reliability reliability --platform weibo --prefix "$PREFIX"
status=$?

echo "Done (Task 1 exit status $status)."
exit $status
