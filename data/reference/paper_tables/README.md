# Cleaning-stage tables as published in the paper

Transcribed from the paper's SI tables (LLM labelling consistency and
fine-tuned BERT performance). They are the reference values for
`cleaning/descriptive_stats.py`, which recomputes what it can from the
merged LLM labels and the BERT logs.

| file | paper table | content |
|---|---|---|
| `llm_consistency_weibo.csv` | tab:weibo-llm-performance | per topic: labelled posts, share (%) of posts with >= 2 of 3 models agreeing, counts of the agreed label (-2 ... 2, irrelevant) |
| `llm_consistency_twitter.csv` | tab:twitter-llm-performance | same for the Twitter topics labelled with LLMs |
| `bert_performance_weibo.csv` | tab:weibo-bert-performance | relevance classifier accuracy / AUC, opinion regressor RMSE |
| `bert_performance_twitter.csv` | tab:twitter-bert-performance | same for Twitter; AUC not reported for gun / abo / clc / sxo (first-wave topics, earlier labelling pipeline) |

`topic_id` is the code used in the data (Weibo topic id, Twitter topic code).

Only the topics analysed in the paper are kept (common/topics.py: 10 Twitter
codes, 9 Weibo ids). Rows for topics that were labelled but not analysed were
removed on 2026-10-09: Twitter obesity and homework; Weibo Japan, Russia,
doctors, traditional Chinese medicine, healthcare system and COVID policies
(the full tables are in the git history).
Twitter abo / clc / gun / sxo are not in the LLM table: they were labelled in
the first data collection, before the LLM labelling pipeline.

## Checked against the recomputed statistics (2026-10-08)

* `llm_consistency_weibo.csv`, `llm_consistency_twitter.csv`: reproduced
  exactly by `python -m cleaning.descriptive_stats labelling` /
  `... twitter` from the merged LLM labels (counts identical, shares equal up
  to rounding).
* `bert_performance_twitter.csv`: reproduced by `python -m cleaning.bert.evaluate`
  (saved checkpoints on their saved test splits, mean over the 5 runs):
  accuracy, AUC and RMSE exactly for obe, soc, dpp, hwm, minwage, swe, ubi.
  The vac row is updated (2026-10-08) to the checkpoints that produced the
  vac opinions (trained 2025-06-11, predictions 2025-06-17); the earlier
  published row (0.7911, 0.7911, 1.2435) came from an earlier training.
  The AUC is computed from the predicted labels (as in training; equals
  balanced accuracy); the ROC AUC of the predicted probabilities is
  0.86-0.98. No checkpoints or logs survive for gun / abo / clc / sxo
  (earlier pipeline).
* `bert_performance_weibo.csv`: the Weibo fine-tuning logs are on the PKU
  cluster (/lustre/home/2401111059/bert-training/logs/topic-<t>/run-<i>-<task>/log.txt).
  2026-12-14: `relevance_precision`, `relevance_recall` added (precision and
  recall of the relevant class at the final evaluation, mean of the five runs,
  three decimals) from `cleaning.descriptive_stats bert` on those logs
  (`robustness/slurm/pku_weibo_checks.slurm`, job 17942113); its run-mean
  accuracies reproduce `relevance_accuracy`. The logs report no ROC AUC
  of the predicted probability (that needs `cleaning.bert.evaluate` on the
  checkpoints, GPU); `relevance_auc` is that of the predicted labels.
* `bert_performance_twitter.csv`: 2026-12-14, `relevance_precision`,
  `relevance_recall` added (relevant class, mean of the five runs).
  vac, soc, dpp, minwage, swe, ubi: `precision_mean`, `recall_mean` of
  outputs/reports/20261008_bert_reevaluation/summary.csv (task binary).
  gun, abo, clc, sxo: mean rows of bert-results-0304.xlsx, Sheet3, the same
  runs whose mean AUC is `relevance_roc_auc` below (climate: the setting with
  undersampling and three-fold augmentation, AUC 0.95296). The workbook's mean
  accuracies (0.838, 0.936, 0.935, 0.933) differ from `relevance_accuracy`;
  the accuracy column is left as published.

## ROC AUC of the Twitter relevance classifiers (added 2026-10-09)

`bert_performance_twitter.csv` column `relevance_roc_auc` = ROC AUC of the
predicted probability of "relevant" (mean over the 5 runs); the paper's
relevance column for Twitter/X reports this value. `relevance_auc` keeps the
label-based value (= balanced accuracy), which is the only AUC available for
Weibo.

* vac, soc, dpp, minwage, swe, ubi: `auc_prob_mean` of
  `python -m cleaning.bert.evaluate` (outputs/reports/20261008_bert_reevaluation).
* abo, gun, clc, sxo (first wave, no surviving checkpoints): mean AUC of the
  5 original runs in the archived results workbook bert-results-0304.xlsx,
  Sheet3 (the old pipeline computed roc_auc_score(labels, probabilities)):
  abortion 0.96478, gun control 0.87824, LGBT+ 0.97562; climate change
  0.95296, the setting with undersampling (label 1 to 80%) and augmentation
  of label 0 (x3), confirmed by the authors as the one used.
