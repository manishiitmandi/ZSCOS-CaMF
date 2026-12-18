# CAMF: Zero-Shot Segmentation Research Portfolio

**Manish Kumar · IIT Mandi · MTP research reproduction and architectural experimentation**

This project investigates how image-conditioned representations and decoder feature fusion affect zero-shot camouflaged object segmentation. It builds on **CAMF by Cheng Lei et al.** My work comprises baseline reproduction, two inference enhancements, and structured benchmark and ablation analysis. **I did not develop the original CAMF architecture.**

[Original project](https://github.com/AVC2-UESTC/ZSCOS-CaMF) · [Paper](https://arxiv.org/abs/2410.16953) · [MTP report](final_mtp_report.pdf) · [Attribution and license status](ATTRIBUTION.md)

## Research contributions

The original authors developed CAMF's EVA02-based encoder adaptation, parallel FFN adapters, multi-scale fine-grained alignment, semantic distillation, learned codebook, decoder, and released checkpoints. My independent contributions are:

- **Baseline reproduction:** evaluation and diagnosis of the released DUTS-trained zero-shot checkpoint across CHAMELEON, CAMO, COD10K, and NC4K.
- **Image-conditioned queries:** cross-attention from learned queries to deep visual tokens, followed by a residual update with per-token L2 norm preservation.
- **Top-down semantic fusion:** deep token-match maps spatially modulate shallow visual and token-match features before the original decoder fusion layer.
- **Controlled comparisons:** baseline, individual modules, their combination, alpha sensitivity, and a reported norm-preservation ablation.

Both enhancements reuse existing weights, add no trainable parameters, and are disabled by default. They change inference only; the original training path remains intact. “Training-free enhancements” refers to these modifications, not to the already-trained CAMF checkpoint. No new training run is claimed.

This work demonstrates foundation-model adaptation, multimodal representation understanding, dense perception, and evaluation discipline relevant to VLA and world-model research. It does not include robot policies, action prediction, or learned temporal dynamics. [Architecture diagrams and methodology](docs/ARCHITECTURE.md).

## Reported results

**Historical logs are unavailable. These values match the report but are not independently log-verified or rerun during portfolio preparation.** Evaluation used `camf_duts.pth`, alpha=0.10, gamma=0.15, and 384-pixel center crops.

| Dataset | Baseline Fw ↑ | Combined Fw ↑ | Baseline MAE ↓ | Combined MAE ↓ |
| --- | ---: | ---: | ---: | ---: |
| CHAMELEON | 0.7592 | 0.7631 | 0.0584 | 0.0576 |
| CAMO | 0.7256 | 0.7298 | 0.1014 | 0.1001 |
| COD10K | 0.7378 | 0.7415 | 0.0517 | 0.0512 |

The COD10K Fw delta is **+0.0037**, correcting the report's arithmetic. Structural/alignment metrics show trade-offs; statistical significance is unestablished. Gated-only and combined NC4K evaluation remains pending. [Full benchmarks, ablations, and evidence audit](docs/RESULTS_AUDIT.md).

![Report Figure 9: CAMO segmentation comparisons](docs/figures/qualitative-camo.png)

[Open full-resolution qualitative figure](docs/figures/qualitative-camo.png). Images and embedded metrics are preserved report content; original prediction masks were not supplied.

## Reproducibility and limitations

Prepare the environment, datasets, EVA02 backbone weights, and DUTS checkpoint using the [reproduction guide](docs/REPRODUCIBILITY.md). Then run:

```sh
python scripts/run_evaluation.py --dataset CAMO --variant combined --dry-run
python scripts/run_evaluation.py --dataset CAMO --variant combined
```

Select `baseline`, `dynamic_query`, or `gated_fusion` for independent comparisons. The runner captures configurations, hashes, environment, logs, and completion/failure status. Dependency-free checks passed; GPU inference and runtime checkpoint compatibility remain unverified. Historical logs, dataset manifests, and a locked environment are missing. Hyperparameter selection used COS benchmark labels; no statistically significant or state-of-the-art improvement is claimed.

## Branch provenance

`master` → `baseline` (`7dcb1f6`, SDPA/CLI fixes) → `exp1-dynamic-query` (`8f9f38d`) → `exp2-gated-decoder` (`27faaf5`) → `research-final`. Both enhancements were inherited from exp2. `exp3-boundary-guidance` shares exp2's tip and contains no separate implementation. These are inspected local ref snapshots; original history and attribution remain preserved.
