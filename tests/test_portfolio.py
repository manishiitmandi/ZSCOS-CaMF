"""Dependency-free checks; these are not model inference or accuracy tests."""
import ast
from pathlib import Path
import runpy
import subprocess
import sys
import unittest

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
        command = [sys.executable, str(ROOT / 'scripts/run_evaluation.py'), '--dataset', 'CAMO',
                   '--variant', 'combined', '--weights', '/nonexistent/camf-test-weight.pth']
        dry = subprocess.run(command + ['--dry-run'], text=True, capture_output=True)
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn('configs/research/combined.py', dry.stdout)
        missing = subprocess.run(command, text=True, capture_output=True)
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn('Required checkpoint missing', missing.stderr)


if __name__ == '__main__':
    unittest.main()
