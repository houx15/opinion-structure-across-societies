#!/bin/bash
#SBATCH --job-name=oss_weibo_bert_metrics
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00

# Review checks (outputs/writing/SPEC_review_checks_20261213.md), Weibo, PKU server.
# Task 7 (records): precision, recall and ROC AUC of the Weibo relevance classifiers from the
# fine-tuning logs (<BERT_LOG_DIR>/topic-<t>/run-<i>-<task>/log.txt, written by cleaning/bert/train.py;
# the last logged value of each metric = final evaluation), mean and sd over the runs. No GPU.
#
#   sbatch robustness/slurm/pku_weibo_bert_metrics.slurm                    # BERT_LOG_DIR of config/config.py
#   sbatch robustness/slurm/pku_weibo_bert_metrics.slurm /path/to/bert/logs
#
# Writes <OUTPUT_ROOT>/reports/<date>_descriptive_stats_weibo_bert/bert_evaluation{,_summary}.csv
# and <OUTPUT_ROOT>/stats/<date>_descriptive_stats_weibo_bert.txt

source ~/miniconda3/etc/profile.d/conda.sh
conda activate opinion

# Repo checkout (edit if yours is elsewhere), on branch review-checks-20261213.
REPO_DIR=${REPO_DIR:-/lustre/home/2401111059/opinion-structure-across-societies}
cd "$REPO_DIR"

set -euo pipefail
export MPLBACKEND=Agg
LOG_DIR="${1:-}"
echo "repo $(pwd) at $(git rev-parse --short HEAD) ($(git rev-parse --abbrev-ref HEAD))"

echo "=== Task 7: BERT relevance metrics from the fine-tuning logs ==="
if [ -n "$LOG_DIR" ]; then
    python -m cleaning.descriptive_stats bert --log_dir "$LOG_DIR" --tag weibo_bert --all_topics
else
    python -m cleaning.descriptive_stats bert --tag weibo_bert --all_topics
fi

echo "Done."
