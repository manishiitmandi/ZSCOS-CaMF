"""Audit the report transcription; never equate this with raw-log verification."""
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    rows = list(csv.DictReader((ROOT / 'experiments/results/report_benchmarks.csv').open()))
    expected = {(d, m) for d in ('CHAMELEON', 'CAMO', 'COD10K', 'NC4K')
                for m in ('baseline', 'dynamic_query', 'gated_fusion', 'combined')
                if d != 'NC4K' or m in ('baseline', 'dynamic_query')}
    assert len(rows) == len(expected) == 14
    assert {(r['dataset'], r['method']) for r in rows} == expected
    for row in rows:
        assert row['verification'] == 'report_only_no_raw_log'
        for metric in ('weighted_f', 'mae', 's_measure', 'e_measure'):
            assert Decimal(0) <= Decimal(row[metric]) <= Decimal(1)
    for dataset in ('CHAMELEON', 'CAMO', 'COD10K'):
        values = {r['method']: Decimal(r['weighted_f']) for r in rows if r['dataset'] == dataset}
        delta = values['combined'] - values['baseline']
        print(f'{dataset}: combined - baseline weighted F = {delta:+.4f} (report values)')
        if dataset == 'COD10K':
            assert delta == Decimal('0.0037')
    ablations = list(csv.DictReader((ROOT / 'experiments/results/report_ablations.csv').open()))
    assert [Decimal(r['alpha']) for r in ablations] == list(map(Decimal, ['0', '.05', '.10', '.15', '.20', '.30']))
    for row in ablations:
        assert row['verification'] == 'report_only_no_raw_log'
        for metric in ('chameleon_weighted_f', 'camo_weighted_f', 'camo_mae'):
            assert 0 <= Decimal(row[metric]) <= 1
    manifest = json.loads((ROOT / 'docs/figures/manifest.json').read_text())
    assert hashlib.sha256((ROOT / manifest['source']).read_bytes()).hexdigest() == manifest['source_sha256']
    for figure in manifest['figures']:
        assert hashlib.sha256((ROOT / 'docs/figures' / figure['file']).read_bytes()).hexdigest() == figure['sha256']
    print('PASS: coverage, ranges, delta arithmetic and figure/report hashes.')
    print('UNVERIFIED: all historical performance values lack raw logs; no benchmark was run.')


if __name__ == '__main__':
    main()
