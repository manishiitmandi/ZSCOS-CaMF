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

The original PDF and archived narratives are unchanged source records apart from archive clarification banners, repaired relative links, and trailing-whitespace cleanup; corrections are explicit here rather than silently rewriting history.

## Full reported benchmarks and ablations

| Dataset | Method | Fw ↑ | MAE ↓ | Sα ↑ | Mean Eφ ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| CHAMELEON | baseline | 0.7592 | 0.0584 | 0.8131 | 0.8214 |
| CHAMELEON | dynamic query | 0.7621 | 0.0579 | 0.8116 | 0.8174 |
| CHAMELEON | gated fusion | 0.7600 | 0.0582 | 0.8133 | 0.8230 |
| CHAMELEON | combined | 0.7631 | 0.0576 | 0.8117 | 0.8189 |
| CAMO | baseline | 0.7256 | 0.1014 | 0.7866 | 0.8115 |
| CAMO | dynamic query | 0.7290 | 0.1004 | 0.7871 | 0.8098 |
| CAMO | gated fusion | 0.7260 | 0.1012 | 0.7865 | 0.8126 |
| CAMO | combined | 0.7298 | 0.1001 | 0.7870 | 0.8110 |
| COD10K | baseline | 0.7378 | 0.0517 | 0.8084 | 0.8277 |
| COD10K | dynamic query | 0.7406 | 0.0514 | 0.8063 | 0.8237 |
| COD10K | gated fusion | 0.7389 | 0.0515 | 0.8078 | 0.8271 |
| COD10K | combined | 0.7415 | 0.0512 | 0.8066 | 0.8256 |
| NC4K | baseline | 0.8246 | 0.0495 | 0.8640 | 0.8828 |
| NC4K | dynamic query | 0.8273 | 0.0498 | 0.8622 | 0.8797 |

Combined NC4K and gated-only NC4K are **not evaluated in the available report**. From the displayed values, combined weighted-F deltas are +0.0039, +0.0042 and **+0.0037** for CHAMELEON, CAMO and COD10K. The last corrects the report's +0.0036 arithmetic error. These small differences are historical observations, not established statistically significant improvements. Sα and Eφ trade-offs remain; dynamic queries worsen NC4K MAE.

[Machine-readable results](../experiments/results/report_benchmarks.csv) · [Full audit and missing evidence](RESULTS_AUDIT.md)

## Ablations

Module ablations (baseline / dynamic / gated / combined) are included above. Report Table 4 gives:

| Alpha | CHAMELEON Fw | CAMO Fw | CAMO MAE |
| ---: | ---: | ---: | ---: |
| 0.00 | 0.7592 | 0.7256 | 0.1014 |
| 0.05 | 0.7608 | 0.7271 | 0.1009 |
| 0.10 | 0.7621 | 0.7290 | 0.1004 |
| 0.15 | 0.7631 | 0.7285 | 0.1006 |
| 0.20 | 0.7634 | 0.7278 | 0.1008 |
| 0.30 | 0.7580 | 0.7231 | 0.1022 |

Report-only norm ablation on CAMO Sα: baseline 0.7866, unnormalized residual 0.7812, norm-preserving update 0.7871. No raw sweep logs are available. A quantitative gamma sweep and global-context comparison are missing; no optimality claim is made. The current CLI does not expose a no-norm variant.

![Original report ablation figure](figures/alpha-ablation.png)
