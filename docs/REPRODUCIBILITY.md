# Reproduction guide

## Environment status

The report names Linux and an NVIDIA RTX PRO 5000 Blackwell (48 GB), but supplies no package freeze, driver version or exact CUDA/PyTorch build. The original README's separate setup example uses Python >=3.9, PyTorch 2.4.1, torchvision 0.19.1, CUDA 11.8, xFormers 0.0.28 and MMCV 2.2.0. **That historical recipe is not a verified Blackwell environment.** No exact historical lockfile can be reconstructed from these records.

Use a Linux CUDA environment with a mutually compatible PyTorch/torchvision pair for your GPU, then install the repository dependencies. The following is a setup outline, not a tested lockfile:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install torch and torchvision builds appropriate to the GPU/CUDA environment.
# Install a compatible MMCV build (the original code imports mmcv.transforms).
python -m pip install mmengine
python -m pip install -r requirements.txt
python -c 'import torch, torchvision, mmcv, mmengine, einops, scipy, timm; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
python -m pip freeze > environment.local.txt
```

Consult the [preserved setup recipe](archive/UPSTREAM_README.md) for the original installation commands and dependency links. The inherited `requirements.txt` contains only einops, scipy and timm; it is not a complete environment specification. Torchvision brings Pillow/numpy requirements. Both research and baseline branches use `xattn=False` and native PyTorch SDPA for evaluation; xFormers is optional with this path. Package compatibility and a complete real-model smoke test remain to be validated on the target machine.

## Required checkpoints

1. Place `eva02_L_pt_m38m_p14to16.pt` from the upstream EVA02 source in `model_weights/`.
2. Convert it using `python convert_pt_weights.py`. This removes mask/language-head keys, prefixes remaining keys with `backbone.`, and writes `model_weights/eva02_L_pt_m38m_p14to16.pth`.
3. Place the original [DUTS-trained CAMF checkpoint](https://github.com/AVC2-UESTC/ZSCOS-CaMF/releases/download/weights/camf_duts.pth) in `model_weights/`.
4. Record SHA-256 for both inputs. No authoritative checkpoint hashes are present in the report or clone; the capture tool records the actual local files used.

Both backbone and fine-tuning files are needed by `BaseSegmentor_Config.model`. Loading is inherited and non-strict, so loader output must be inspected; successful loading alone is not proof that a checkpoint matches. No extra enhancement checkpoint is needed. `camf_cod.pth` is supervised and must not be used to support zero-shot claims. The legacy test config still selects it to preserve behavior; every new `configs/research/` preset explicitly selects `camf_duts.pth`.

## Dataset preparation and protocol

```text
datasets/CAMO/
  images/validation/*.jpg
  annotations/validation/*.png
```

Use matching stems (one mask for each image). Apply the same structure to CHAMELEON, COD10K and NC4K. Dataset licenses and downloads remain with the original providers linked in the archived README. No dataset is bundled. The report counts are 76 / 250 / 2026 / 4121; verify membership rather than relying on counts alone.

The test config uses `Resize(scale=(512,384), keep_ratio=True)`, a 384 center crop, ImageNet normalization, batch size 1 and seed 3407. The foreground loader sorts image/mask paths. Metrics are weighted F (beta squared 0.3), MAE, S-measure (alpha 0.5), mean E-measure, with the repository's `resize_logits=True` wrappers. Preserve these choices when comparing historical numbers; no full-image or original-paper protocol equivalence is assumed.

## Evaluation commands

From the repository root, after environment and assets are ready:

```sh
python scripts/run_evaluation.py --dataset CAMO --variant baseline
python scripts/run_evaluation.py --dataset CAMO --variant dynamic_query
python scripts/run_evaluation.py --dataset CAMO --variant gated_fusion
python scripts/run_evaluation.py --dataset CAMO --variant combined

# Repeat the four-way controlled comparison across all datasets.
for dataset in CHAMELEON CAMO COD10K NC4K; do
  for variant in baseline dynamic_query gated_fusion combined; do
    python scripts/run_evaluation.py --dataset "$dataset" --variant "$variant" || exit 1
  done
done
```

The commands describe prospective runs, not completed experiments. Gated/combined NC4K would add evidence absent from the report. `--dry-run` only prints the command and creates no run directory. `--data-root /absolute/path` selects another dataset location. `--weights` and `--pretrained-weights` select explicit checkpoint paths.

The wrapper captures stdout/stderr, return status, effective config (when setup succeeds), image and mask hashes, checkpoint hashes, package versions, GPU identity, Git commit/dirty status, source hashes and tracked patch into `experiments/runs/<timestamp>-<dataset>-<variant>/`. It copies new legacy metric text files while leaving original output behavior intact. Run sequentially: the legacy evaluator uses second-resolution result filenames. Failures during preflight, imports, setup, or evaluation are recorded as `failed`; Ctrl-C, SIGTERM, and signal-terminated evaluations are recorded as `interrupted`. Child processes are terminated and reaped on interruption. SIGKILL, power loss, or unavailable storage cannot be finalized and may leave `started` metadata. A run marked completed means process success, not a validated comparison. Review metric outputs and provenance before promoting results into versioned tables.

Equivalent legacy CLI (no capture wrapper):

```sh
python test.py --dataset CAMO --weights model_weights/camf_duts.pth
python test.py --dataset CAMO --weights model_weights/camf_duts.pth --dynamic-query --dynamic-query-alpha 0.1
python test.py --dataset CAMO --weights model_weights/camf_duts.pth --gated-fusion --gated-fusion-gamma 0.15
python test.py --dataset CAMO --weights model_weights/camf_duts.pth --dynamic-query --gated-fusion
```

For an alpha sweep, repeat the dynamic CLI with `--dynamic-query-alpha 0.05`, `0.10`, `0.15`, `0.20`, `0.30`, and retain baseline alpha=0 as the control. `--dynamic-query-mode global_context` supports a future pooled-context comparison. There is no no-norm CLI or logged gamma sweep. Do not pretend these are fully reproduced ablations.

## Training and qualitative reproduction limits

`python train.py` is the inherited entry point, with a hard-coded `configs/CAMF/config_CAMF_fgseg_train.py` config. It includes a CAMO path and a repository-relative EVA02 path; it is **not** the claimed DUTS zero-shot training recipe. Training also needs the expected caption/prompt data and compatible multimodal dataset configuration. The report's DUTS training description is not backed by local training logs or a complete prompt-generation pipeline. No new training is required to evaluate the two inference changes.

Qualitative assets here are lossless extractions from the report. A script and original masks for regenerating those exact selected examples are unavailable. The evaluator does not provide the figure-generation workflow; this remains an explicit reproducibility gap.

## Validation performed

No GPU inference or training was performed during portfolio preparation.

- Dependency-free tests cover: removing the optional inference branches yields the baseline inference AST exactly; both training forward methods match baseline; four presets select the intended zero-shot checkpoint and independent flags; the capture CLI supports dry-run and records missing assets. Six tests also cover setup exceptions, nonzero exits, Ctrl-C/SIGTERM handling, signal-terminated children, and child cleanup.
- All 111 Python files parsed successfully. Existing upstream docstring escape warnings remain.
- `scripts/audit_results.py` passed coverage, metric-range, delta arithmetic, PDF hash and extracted-figure hash checks. These verify transcription integrity, not historical performance.
- Relative links in current portfolio documentation resolve. The archived upstream README has only its two moved relative links repaired.
- Report pages containing all five extracted figures were rendered and visually inspected. Figures are original embedded images, with no synthesized segmentation results.
- The full baseline diff is checked with `git diff origin/baseline HEAD --check`.

Commands:

```sh
python -m unittest discover -s tests -v
python scripts/audit_results.py
python scripts/run_evaluation.py --dataset CAMO --variant combined --dry-run
git diff origin/baseline HEAD --check
```

Not validated here: effective MMCV config loading in a real environment, full checkpoint loading/state-dict compatibility, GPU execution, numerical identity across attention backends, output-mask correctness, training, benchmark accuracy, statistical significance, and historical per-image metrics. Static source equivalence supports disabled-feature compatibility but does not replace runtime regression tests. Actual run capture also requires an installed model environment; its failure/interruption handling is tested with controlled subprocesses, not model evaluation.

The original MTP PDF is unchanged, including its historical local workspace reference on PDF page 7. It is a source record, not an executable path or current setup instruction. Its SHA-256 is recorded in `docs/figures/manifest.json`.
