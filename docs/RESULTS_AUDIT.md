# Evidence and numerical audit

Status: **historical results transcribed and cross-checked; no raw-log verification possible in this clone**. No training, checkpoint inference or benchmark evaluation was executed during portfolio preparation.

The complete 17-page report was read. Tables 2-5 were compared with the two branch findings documents. Every benchmark cell in the new CSV matches report Table 5 and the corresponding available findings table; alpha ablations match Table 4 and Experiment 1 notes. Agreement between summaries is not independent verification. All new result rows carry `report_only_no_raw_log`.

The working tree (including ignored files), all available branch trees, and reachable Git filename history contained no raw evaluation/training logs, prediction masks, dataset manifests, checkpoint files or environment lockfile. The ignore rules exclude historical `test_results*.txt`, `*_result.txt`, `*_dataset.txt` and `*.log`. No ignored data was silently recovered or invented.

## Missing evidence explicitly named by the report

| Artifact | Role | Status |
| --- | --- | --- |
| `test_results20261114-194037.txt` | Standardized zero-shot CHAMELEON baseline | Absent |
| `camo_result.txt` | CAMO baseline | Absent |
| `cod10k_result.txt` | COD10K baseline | Absent |
| `nc4k_result.txt` | NC4K baseline | Absent |
| `test_results20261020-102117.txt`, `test_results20261020-102214.txt` | Supervised references, not zero-shot evidence | Absent |
| `chameleon_dataset.txt` | Earlier nonstandard reference | Absent |
| Exp1/Exp2/combined and sweep raw logs | Check claimed results and configurations | No raw files supplied |
| Original per-image predictions / filenames | Recompute Figure 9 IoU and MAE | Absent; only embedded figure available |

## Corrections and limits

- COD10K combined weighted F delta is **0.7415 - 0.7378 = 0.0037**, not 0.0036 in Table 5 and the Experiment 2 narrative. Relative to the displayed baseline it is about **0.50%**, not 0.49%. Corrections use displayed rounded values, not unavailable full-precision logs.
- Combined results are missing for NC4K, as are gated-only results. Do not infer them from Exp1.
- Dynamic queries increase NC4K MAE from 0.0495 to 0.0498. Combined S-measure declines on CHAMELEON/COD10K; combined mean E-measure declines on all three evaluated datasets. These are multi-metric trade-offs, not uniform improvements.
- No numeric gamma-sweep table or raw evidence supports the claimed optimal gamma interval. No global-context benchmark exists. The no-norm ablation has only a reported CAMO S-measure of 0.7812 (baseline 0.7866; norm-preserving 0.7871).
- Reported image counts (76, 250, 2026, 4121) cannot be checked without dataset manifests. COD10K's subset identity requires particular care; no claim of full official-split equivalence is made.
- Evaluation uses resize to (512,384), aspect-ratio preservation and a 384 center crop. Comparisons with original-paper values are not controlled unless split, preprocessing and metric implementation match. This portfolio does not claim to beat the original paper.
- Hyperparameter selection used CAMO/CHAMELEON metrics according to the report. Thus no training on COS masks does not mean no use of COS labels for model selection. A held-out selection protocol is needed for unbiased generalization claims.
- Report hardware, parameter counts, FPS, prior pipeline latencies and original-paper numbers are historical statements, not measurements reproduced here. They are not promoted as portfolio performance claims.
- Figure 9 per-image metric labels are preserved as report content only. No masks or scripts exist to independently recompute them. Selected examples do not establish dataset-wide effects.
- No repeated runs, confidence intervals, latency measurements of the enhancements, or training records are available. Small observed deltas do not establish statistical significance.

## Verification procedure

`python scripts/audit_results.py` checks CSV schema, ranges, expected coverage, the corrected delta, and prints the evidence status. It does **not** validate model performance. When raw logs are recovered, preserve original bytes in `experiments/logs/`, record SHA-256, source branch, exact invocation, checkpoint hashes, environment, dataset membership and preprocessing. Only then reconcile all four metrics per dataset/method and upgrade evidence status. Never substitute a supervised `camf_cod.pth` run for a `camf_duts.pth` run.

The original PDF and archived narratives are unchanged source records apart from archive warning banners and trailing-whitespace cleanup; corrections are explicit here rather than silently rewriting history.
