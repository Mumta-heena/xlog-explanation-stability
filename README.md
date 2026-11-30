# X-Log — Alert and Explanation Stability under Log Churn

Code and experimental artefacts for:

> **X-Log: Alert and Explanation Stability of Interpretable Log Anomaly Detectors under Log Churn**
> Mumtaheena Binte Ahmed, K. M. Zawad Monsur, Ashrafi Siddika, Sadman Bin Khorshed Amio,
> Shah Murtaza Rashid Al-Masud.
> 13th International Conference on Informatics, Electronics & Vision (ICIEV 2026).

The paper asks whether the *explanation* a log anomaly detector gives survives the
drift that degrades its *detection*. Under out-of-vocabulary log churn, the alerts a
detector raises stay comparatively stable while its top-5 SHAP attributions move
considerably more — so detection robustness is not a proxy for explanation
robustness. The effect is measured on HDFS and replicated on BGL.

## What is here

```
hdfs/
  xlog.py                        core pipeline: Drain parsing, block sessionization,
                                 TF-IDF + transition entropy + shape features,
                                 OOV churn injection, top-k Jaccard stability metric
  xlog_hdfs_pipeline.ipynb       end-to-end HDFS run (Kaggle): parsing, detection,
                                 ablation, churn sweep, SHAP, latency
  robustness_E1_E4.py            E1 metric sensitivity, E2 template-level churn,
                                 E3 Extra Trees, E4 feature variants x model seeds
  baseline_and_stable_alert.py   clean-input refit baseline, and the stable-alert
                                 subset (sessions flagged before AND after churn)
  case_study.py                  picks the worked before/after example in Section 5.5

bgl/
  bgl_parsing_kaggle.ipynb       Kaggle notebook; only its parsing stage was used
                                 (Drain over BGL.log -> per-node 20-event sessions)
  01_features.py                 features + chronological split from the parsed cache
  02_experiments.py              detection, churn sweep, stable-alert subset,
                                 clean-input baseline, Extra Trees sweep, SHAP ranking
  run.log                        timestamped log of the run reported in the paper
  run_verification.log           independent second run; byte-identical results

results/
  hdfs/   E1-E4, R1 (clean baseline), R2 (stable-alert subset), case study
  bgl/    dataset stats, session construction, detection, churn + stability,
          clean baseline, Extra Trees sweep, global SHAP ranking
```

Every number in the paper's tables comes from the JSON files in `results/`.

## Data

Neither dataset is redistributed here. Both come from
[Loghub](https://github.com/logpai/loghub):

- **HDFS**: `HDFS.log` (11,175,629 lines) with `anomaly_label.csv`.
- **BGL**: `BGL.log` (4,747,963 lines, 348,464 alert lines). The label is the first
  field of each line, `-` for normal. Some redistributions ship the file with that
  column stripped, which silently yields a corpus with no anomalies — the parser
  checks for this and stops.

## Reproducing

Python 3.11+, with `scikit-learn==1.6.1`, `shap`, `drain3`, `numpy`, `pandas`.
The exact versions used were scikit-learn 1.6.1 and shap 0.54.1. CPU only; no GPU
is used anywhere.

**HDFS.** Run `hdfs/xlog_hdfs_pipeline.ipynb` against the Loghub HDFS files. It
caches `features_full.pkl` and `table1_full.pkl`, which the three scripts in
`hdfs/` then read.

**BGL.** Run the parsing cells of `bgl/bgl_parsing_kaggle.ipynb` to produce
`bgl_parsed.pkl` (the parsed sessions and template dictionary), then

```bash
python bgl/01_features.py      # ~5 s, writes the feature cache
python bgl/02_experiments.py   # ~80 min on 2 CPU cores
```

Parsing is the only expensive step that needs the raw 700 MB log; everything after
it runs from the ~39 MB cache. That cache is not committed here because of its size.

## Two details worth knowing

**BGL uses `min_samples_leaf=10`.** Unconstrained trees on BGL's 319-dimensional,
26%-anomalous training set grow to tens of thousands of nodes, which makes exact
TreeSHAP intractable. The constraint reduces them to roughly 360 nodes and
*improves* F1, from 0.8620 to 0.8776. HDFS uses the defaults.

**Everything is seeded.** `run_verification.log` records an independent second run
of `02_experiments.py` from a cleared working directory: the regenerated feature
matrices match by MD5 and all five result files are identical.

## Headline numbers

| | HDFS | BGL |
|---|---|---|
| Random Forest F1, clean | 0.9991 | 0.8776 |
| Flag retention at 20% churn | 0.8840 | 0.9758 |
| Top-5 Jaccard at 20% churn | 0.7856 | 0.7909 |
| Gap (retention − agreement) | 0.0984 | 0.1849 |

On HDFS the gap opens only beyond 10% churn; on BGL it is already 0.1574 at 5%.

## Citation

```bibtex
@inproceedings{ahmed2026xlog,
  author    = {Ahmed, Mumtaheena Binte and Monsur, K. M. Zawad
               and Siddika, Ashrafi and Amio, Sadman Bin Khorshed
               and Al-Masud, Shah Murtaza Rashid},
  title     = {X-Log: Alert and Explanation Stability of Interpretable
               Log Anomaly Detectors under Log Churn},
  booktitle = {13th International Conference on Informatics,
               Electronics \& Vision (ICIEV)},
  year      = {2026}
}
```
