# Validation during portfolio preparation

No benchmarks or training runs were executed. This macOS checkout lacks PyTorch, MMCV, mmengine, datasets and checkpoints. The PDF reader was installed only into a temporary tools directory; it is not a model runtime dependency.

Completed checks:

- Three dependency-free unit tests passed: removing the optional inference branches yields the baseline inference AST exactly; both training forward methods match baseline; four presets select the intended zero-shot checkpoint and independent flags; the capture CLI supports dry-run and rejects missing assets.
- All 107 Python source/config/tool/test files parsed successfully. Existing upstream docstring escape warnings remain.
- `scripts/audit_results.py` passed coverage, metric-range, delta arithmetic, PDF hash and extracted-figure hash checks. These verify transcription integrity, not historical performance.
- Relative links in current portfolio documentation resolve. Historical README links are preserved as originally written and are not treated as current navigation.
- Report pages containing all five extracted figures were rendered and visually inspected. Figures are original embedded images, with no synthesized segmentation results.
- Git whitespace checks passed. All available branch tips were compared and inventoried.

Commands:

```sh
python -m unittest discover -s tests -v
python scripts/audit_results.py
python scripts/run_evaluation.py --dataset CAMO --variant combined --dry-run
git diff --check
```

Not validated here: effective MMCV config loading in a real environment, full checkpoint loading/state-dict compatibility, GPU execution, numerical identity across attention backends, output-mask correctness, training, benchmark accuracy, statistical significance, and historical per-image metrics. Static source equivalence supports disabled-feature compatibility but does not replace runtime regression tests. Actual run capture also requires an installed model environment; only its dry-run and missing-file paths were executed.
