"""Dependency-free checks; these are not model inference or accuracy tests."""
import ast
from pathlib import Path
import runpy
import subprocess
import sys
import unittest
from unittest import mock
import contextlib
import io
import json
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def method(tree, cls, name):
    klass = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == cls)
    return next(x for x in klass.body if isinstance(x, ast.FunctionDef) and x.name == name)


class PortfolioChecks(unittest.TestCase):
    def test_disabled_inference_matches_baseline_source(self):
        path = 'src/Models/decode_heads/CAMF_decoder.py'
        baseline = ast.parse(subprocess.check_output(['git', 'show', f'7dcb1f6:{path}'], cwd=ROOT, text=True))
        current = ast.parse((ROOT / path).read_text())
        for cls, flag in [('MFA', 'dynamic_query'), ('camf_decoder', 'gated_fusion')]:
            actual = method(current, cls, 'infer_forward')
            # Removing the guarded enhancement must yield the original inference AST.
            guarded = [n for n in actual.body if isinstance(n, ast.If) and
                       any(isinstance(x, ast.Attribute) and x.attr == flag for x in ast.walk(n.test))]
            self.assertEqual(len(guarded), 1)
            actual.body.remove(guarded[0])
            self.assertEqual(ast.dump(actual), ast.dump(method(baseline, cls, 'infer_forward')))
            self.assertEqual(ast.dump(method(current, cls, 'forward')),
                             ast.dump(method(baseline, cls, 'forward')))

    def test_presets_select_zero_shot_and_independent_flags(self):
        for variant, expected in [('baseline', (False, False)), ('dynamic_query', (True, False)),
                                  ('gated_fusion', (False, True)), ('combined', (True, True))]:
            config = runpy.run_path(str(ROOT / f'configs/research/{variant}.py'))
            args = config['Model_cfg']['model_cfg_args']
            self.assertEqual(args['finetune_weights'], './model_weights/camf_duts.pth')
            flags = args['decode_head_cfg']['ft_cfg']
            self.assertEqual((flags['dynamic_query'], flags['gated_fusion']), expected)

    def test_capture_dry_run_and_missing_assets(self):
        runner = runpy.run_path(str(ROOT / 'scripts/run_evaluation.py'))
        main = runner['main']
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = ['run_evaluation.py', '--dataset', 'CAMO', '--variant', 'combined']
            with mock.patch.dict(main.__globals__, ROOT=root), mock.patch.object(sys, 'argv', args + ['--dry-run']), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(), 0)
            self.assertFalse((root / 'experiments/runs').exists())
            with mock.patch.dict(main.__globals__, ROOT=root), mock.patch.object(sys, 'argv', args), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(), 1)
            output = next((root / 'experiments/runs').glob('*/metadata.json'))
            metadata = json.loads(output.read_text())
            self.assertEqual(metadata['status'], 'failed')
            self.assertIn('Required checkpoint missing', metadata['error'])
            self.assertIn('finished_at', metadata)

    def test_capture_records_success_failure_and_child_signal(self):
        runner = runpy.run_path(str(ROOT / 'scripts/run_evaluation.py'))
        with tempfile.TemporaryDirectory() as directory:
            for name, code, expected in [('ok', 0, 'completed'), ('error', 7, 'failed'), ('signal', -15, 'interrupted')]:
                output = Path(directory) / name
                def operation(code=code):
                    script = 'import os, signal; os.kill(os.getpid(), signal.SIGTERM)' if code < 0 else f'raise SystemExit({code})'
                    with (output / 'stdout.log').open('w') as stream:
                        return runner['run_process']([sys.executable, '-c', script], stream)
                result = runner['capture_run'](output, {}, operation)
                metadata = json.loads((output / 'metadata.json').read_text())
                self.assertEqual(metadata['status'], expected)
                self.assertEqual(result, 143 if code < 0 else code)
                self.assertIn('finished_at', metadata)

    def test_capture_records_setup_exception_and_interruptions(self):
        runner = runpy.run_path(str(ROOT / 'scripts/run_evaluation.py'))
        with tempfile.TemporaryDirectory() as directory:
            cases = [('setup', ImportError('missing runtime'), 'failed', 1),
                     ('ctrl_c', KeyboardInterrupt(), 'interrupted', 130),
                     ('termination', runner['RunInterrupted'](15), 'interrupted', 143)]
            for name, error, status, code in cases:
                def operation(error=error):
                    raise error
                output = Path(directory) / name
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(runner['capture_run'](output, {}, operation), code)
                metadata = json.loads((output / 'metadata.json').read_text())
                self.assertEqual(metadata['status'], status)
                self.assertIn('finished_at', metadata)

    def test_interrupted_child_is_terminated_and_reaped(self):
        runner = runpy.run_path(str(ROOT / 'scripts/run_evaluation.py'))
        child = mock.Mock()
        child.wait.side_effect = [KeyboardInterrupt(), 0]
        with mock.patch.object(subprocess, 'Popen', return_value=child):
            with self.assertRaises(KeyboardInterrupt):
                runner['run_process'](['unused'], None)
        child.terminate.assert_called_once()
        self.assertEqual(child.wait.call_count, 2)


if __name__ == '__main__':
    unittest.main()
