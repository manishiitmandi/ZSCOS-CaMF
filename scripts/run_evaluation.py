"""Capture a single evaluation without changing legacy test.py behavior."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ('baseline', 'dynamic_query', 'gated_fusion', 'combined')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=('CHAMELEON', 'CAMO', 'COD10K', 'NC4K'))
    parser.add_argument('--variant', required=True, choices=VARIANTS)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--weights', type=Path, default=ROOT / 'model_weights/camf_duts.pth')
    parser.add_argument('--pretrained-weights', type=Path, default=ROOT / 'model_weights/eva02_L_pt_m38m_p14to16.pth')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    data_root = (args.data_root or ROOT / 'datasets' / args.dataset).resolve()
    weights, pretrained = args.weights.resolve(), args.pretrained_weights.resolve()
    config = ROOT / f'configs/research/{args.variant}.py'
    # Use data-root alone: legacy test.py gives --dataset precedence over --data-root.
    command = [sys.executable, str(ROOT / 'test.py'), '--config', str(config),
               '--data-root', str(data_root), '--weights', str(weights),
               '--pretrained-weights', str(pretrained), '--num-workers', '0']
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return 0
    for path in (weights, pretrained):
        if not path.is_file():
            parser.error(f'Required checkpoint missing: {path}')
    images = sorted((data_root / 'images/validation').glob('*.jpg'))
    if not images:
        parser.error(f'No validation JPG images under {data_root}')
    masks = [data_root / 'annotations/validation' / (p.stem + '.png') for p in images]
    missing = [str(p) for p in masks if not p.is_file()]
    if missing:
        parser.error(f'Missing masks: {missing[:5]}')
    # Resolve the effective inherited config before launching a run.
    from mmengine.config import Config
    effective = Config.fromfile(str(config))
    effective.Dataset_cfg.dataset_cfg_args.data_root = str(data_root)
    effective.Model_cfg.model_cfg_args.finetune_weights = str(weights)
    effective.Model_cfg.model_cfg_args.pretrained_weights = str(pretrained)
    effective.Scheduler_cfg.scheduler_cfg_args.num_workers = 0
    run_id = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    output = ROOT / 'experiments/runs' / f'{run_id}-{args.dataset}-{args.variant}'
    output.mkdir(parents=True, exist_ok=False)
    effective.dump(str(output / 'effective_config.py'))
    git = lambda *a: subprocess.check_output(['git', *a], cwd=ROOT, text=True).strip()
    metadata = {
        'status': 'started', 'command': command, 'cwd': str(ROOT),
        'dataset': args.dataset, 'variant': args.variant, 'image_count': len(images),
        'git_commit': git('rev-parse', 'HEAD'), 'git_status': git('status', '--porcelain'),
        'python': sys.version,
        'checkpoints': {str(p): sha256(p) for p in (weights, pretrained)},
        'dataset_files': {str(p.relative_to(data_root)): sha256(p) for p in images + masks},
    }
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    (output / 'source.patch').write_text(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=ROOT, text=True))
    sources = sorted(set(ROOT.glob('configs/**/*.py')) | set(ROOT.glob('src/**/*.py')) |
                     set(ROOT.glob('train_utils/*.py')) | {ROOT / 'test.py', Path(__file__).resolve()})
    (output / 'source_hashes.json').write_text(json.dumps({str(p.relative_to(ROOT)): sha256(p) for p in sources}, indent=2) + '\n')
    with (output / 'environment.txt').open('w') as stream:
        subprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=stream, stderr=subprocess.STDOUT, check=True)
    import torch
    metadata['torch'] = torch.__version__
    metadata['cuda'] = torch.version.cuda
    metadata['gpu'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    previous = set(ROOT.glob('test_results*.txt'))
    with (output / 'stdout.log').open('w') as stream:
        result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    # Preserve the legacy root result and copy new output into the capture folder.
    for path in set(ROOT.glob('test_results*.txt')) - previous:
        (output / path.name).write_bytes(path.read_bytes())
    metadata.update(status='completed' if result.returncode == 0 else 'failed', returncode=result.returncode)
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Capture: {output}; exit code: {result.returncode}')
    return result.returncode


if __name__ == '__main__':
    raise SystemExit(main())
