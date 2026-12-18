# Branch comparison

Inspection covers all local and remote-tracking refs present in this clone on 2026-12-18; no remote fetch or push was performed. Remote-tracking refs are a local snapshot, not a claim about later GitHub changes.

| Ref | Tip | Relation / contents |
| --- | --- | --- |
| `master`, `origin/master`, `origin/HEAD` | `d5e445e` | Fork starting point; original CAMF implementation and inherited setup changes |
| `origin/baseline` | `7dcb1f6` | Descends from master; native SDPA, optional xFormers imports, CLI evaluation overrides, ignore rules; 8 files changed |
| `origin/exp1-dynamic-query` | `8f9f38d` | Descends from baseline; implementation `e8c28fb`, findings document; 5 files changed versus baseline |
| `origin/exp2-gated-decoder` | `27faaf5` | Descends from exp1; implementation `7f921cb`, findings document; 6 files changed versus baseline |
| `origin/exp3-boundary-guidance` | `27faaf5` | Exactly the same commit as exp2; no boundary-guidance implementation |
| `research-final` | Created from `27faaf5` | Both completed inference enhancements plus portfolio documentation, evidence inventory, evaluation presets and capture tooling |

No cherry-pick was necessary: exp2 already contains exp1. All original history is retained. The original model code and legacy configs are preserved. Both flags default to false, add no state-dict entries, and modify inference only; training forward paths are unchanged. Baseline here means `7dcb1f6`, including its SDPA change, not bitwise equivalence to upstream xFormers execution.

Review locally:

```sh
git diff origin/baseline research-final -- src/Models/decode_heads/CAMF_decoder.py
git diff origin/exp1-dynamic-query origin/exp2-gated-decoder -- src test.py configs
git log --all --graph --oneline --decorate
```

Generated Python bytecode inherited in Git was removed from research-final; source files remain. Historical experiment documents are archived with audit notices, and their old paths link to the archive. The original README is preserved verbatim in `docs/archive/UPSTREAM_README.md` (its relative links reflect its original root location).
