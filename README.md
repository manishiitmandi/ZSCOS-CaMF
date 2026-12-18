# CAMF: Zero-Shot Segmentation Research Portfolio

**Manish Kumar · IIT Mandi · MTP research reproduction and architectural experimentation**

This fork studies zero-shot camouflaged object segmentation using the original **CAMF framework by Cheng Lei et al.** It reproduces the released DUTS-trained baseline and implements two optional inference enhancements: image-conditioned dynamic queries and top-down gated semantic decoder fusion. **I did not develop the original CAMF architecture.**

[Original project](https://github.com/AVC2-UESTC/ZSCOS-CaMF) · [Original paper](https://arxiv.org/abs/2410.16953) · [MTP report](final_mtp_report.pdf) · [Attribution and license status](ATTRIBUTION.md) · [Evidence audit](docs/RESULTS_AUDIT.md)

## Contribution boundary

| Original CAMF authors | My independent work |
| --- | --- |
| EVA02/MIM-based encoder adaptation, parallel FFN adapters, SFP, MFA, offline multimodal semantic distillation and learned inference codebook | Reproduction and diagnosis of the released zero-shot checkpoint |
| Original training objective, decoder and released checkpoints | Image-conditioned cross-attention queries with per-token L2 norm preservation |
| Original paper benchmarks | Top-down semantic gating of shallow decoder features |
| Original implementation and dependencies | Structured module/alpha/norm ablations and benchmark analysis, with evidence limitations recorded below |

The implemented enhancements reuse pretrained projections and add no trainable parameters. They operate only during inference and are **disabled by default**. “Training-free enhancements” does not mean the underlying CAMF checkpoint was never trained: it was trained on salient-object data. No new training run is claimed here.

For VLA and world-model research applications, this work demonstrates foundation-model adaptation, multimodal representation understanding, dense visual perception and controlled evaluation. It contains no robot actions, temporal dynamics model, policy learning or VLA benchmark; those are potential future applications rather than completed contributions.

## Architecture

![Dynamic queries: report Figure 3](docs/figures/dynamic-query.png)

Deep 1/32 SFP features condition the learned queries via cross-attention; the residual update is rescaled to the original per-token L2 norm. The existing codebook and projection weights are reused.

![Gated fusion: report Figure 5](docs/figures/gated-fusion.png)

Deep token-match maps form a spatial gate for shallow visual and token-match features before the original fusion head. See [architecture, equations and mechanism caveats](docs/ARCHITECTURE.md).

## Reported benchmarks — raw logs unavailable

**These values are transcribed from the report, not independently log-verified or rerun during portfolio preparation.** The matching branch summaries are secondary records. The report identifies `camf_duts.pth`, native SDPA, 384-pixel center-crop evaluation, alpha=0.10 and gamma=0.15. Dataset membership and checkpoint hashes are unavailable.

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

[Machine-readable results](experiments/results/report_benchmarks.csv) · [Full audit and missing evidence](docs/RESULTS_AUDIT.md)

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

![Original report ablation figure](docs/figures/alpha-ablation.png)

## Qualitative segmentation

![Report Figure 9: CAMO inputs, ground truth, baseline, individual enhancements and combined predictions](docs/figures/qualitative-camo.png)

Original Figure 9 extracted from PDF page 15, showing report sample indices 26, 151, 58 and 90. Embedded IoU/MAE annotations are historical report values, not recomputed metrics. Original masks, filenames and the figure-generation script were not supplied. [Figure provenance and hashes](docs/figures/manifest.json).

## Reproduce and inspect

See [environment, data, checkpoints and commands](docs/REPRODUCIBILITY.md) before running. Both EVA02 backbone weights and the DUTS-trained fine-tuning checkpoint are required; neither is bundled.

```sh
# Inspect the planned command without dependencies, weights or data.
python scripts/run_evaluation.py --dataset CAMO --variant combined --dry-run

# After preparing the research environment and assets:
python scripts/run_evaluation.py --dataset CAMO --variant baseline
python scripts/run_evaluation.py --dataset CAMO --variant dynamic_query
python scripts/run_evaluation.py --dataset CAMO --variant gated_fusion
python scripts/run_evaluation.py --dataset CAMO --variant combined

# Check transcription integrity and evidence status (not model accuracy).
python scripts/audit_results.py
```

[Branch comparison](docs/BRANCHES.md) · [Experiment inventory](experiments/README.md) · [Validation performed](docs/VALIDATION.md)

## Limitations and unfinished work

- Raw logs, original predictions, checkpoint hashes and a locked historical environment are missing. Full numerical verification remains blocked on those artifacts.
- `exp3-boundary-guidance` has no separate implementation; boundary refinement is future work.
- Gated/combined NC4K, global-context benchmarks, quantitative gamma sweeps and latency overhead measurements are incomplete.
- Hyperparameters were selected using reported COS benchmark metrics; this requires disclosure even without COS training labels.
- Selected qualitative examples and tiny aggregate deltas do not establish generality or statistical significance. Preprocessing/split differences prevent an unconditional comparison against original-paper results.
- Gate visualizations are contrast-stretched; shown raw gates imply mild amplification, not direct background suppression. L2 preservation does not prove invariant downstream attention temperature.
- No local GPU inference or training was run during this preparation. Original training entry points are retained but are not a turnkey DUTS reproduction recipe.

## Citation and attribution

Please cite **Lei et al., Towards Real Zero-Shot Camouflaged Object Segmentation without Camouflaged Annotations, arXiv:2410.16953** when using the base method. See [BibTeX, acknowledgements and license status](ATTRIBUTION.md). No repository-wide license was present in the available history; this fork does not assign new rights to upstream material. The [original README](docs/archive/UPSTREAM_README.md) is preserved for provenance.
