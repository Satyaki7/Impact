# ImpactTrace Repository Cleanup Plan

This is a small, conservative cleanup plan based on the current repository tree and source-reference checks. It does not authorize deleting project files automatically. Keep working code, tests, scientific data, and run history unless a change is confirmed safe.

## Audit findings

### Generated/local data: exclude from commits, retain locally as needed

The current `data/` folder contains runtime output: `jobs/` (~764 MB), `eos_cache/` (~19.5 MB), `model_cache/` (~14.3 MB), and `logs/` (~7.4 MB). `artifacts/` is empty. These are not application source. The existing `.gitignore` excludes these folders and simulation HDF5 files. Keep useful prior runs locally; archive or remove only if you decide their results are no longer needed. Do not commit runtime DBs, logs, caches, or job output.

Python `__pycache__/`, `backend/.pytest_cache/`, Vite cache, `frontend/node_modules/`, and `frontend/dist/` are generated/dependency/build directories. They should remain ignored and should not be committed. They may be recreated by installs/builds.

### Redundant dependency manifests: simplify

There are three overlapping Python dependency declarations: root `requirements.txt`, `requirements/base.txt` plus `requirements/dev.txt`, and `backend/pyproject.toml`. The README installs root `requirements.txt`; CI installs `requirements/dev.txt` and the editable backend. This is genuine duplication and creates drift risk. Choose one canonical dependency definition, make the README and CI use it, and keep development-only dependencies separate. Do not remove a manifest until its consumers are updated.

### Potentially optional code: keep pending explicit decision

- `backend/impacttrace/adapters/planit_bridge.py` has no production import found; it is imported by `test_scientific_audit_fixes.py` for reference-snapshot validation. Keep it if that validation is valuable. It is removable only together with that test and its reference-data purpose.
- `backend/impacttrace/cli.py` did not appear in the simple textual import scan. Check whether it is intended as a command-line entry point and whether `pyproject.toml` exposes it. If no supported CLI is intended, document that or remove the unused CLI deliberately.

### Files that look like duplicates but are active

- `backend/impacttrace/api/routes.py` is imported by `api/main.py` and aggregates the domain routers. Keep it.
- The individual API router modules are imported by that aggregator. Keep them.
- `swift_adapter.py` is imported by job management and tests; it also dispatches to the in-tree CPU/CUDA solver paths. Keep it.
- `cuda_sph_solver.py` is dynamically imported by the SWIFT/solver adapter and is an optional GPU path. Keep it unless the product intentionally drops CUDA support.
- Prediction adapters are selected through the prediction engine/registry; retain even when a direct import-count scan looks low.
- EOS files and arrays are used by ImpactTrace and/or vendored WoMa. Do not remove based on names alone.
- `scripts/check_docs.py`, `scripts/evaluate_models.py`, and `docs/evaluation_results.json` are used by CI or documented evaluation. Keep them.
- Tests for retired orbital endpoints confirm the old routes remain unavailable. They are regression tests, not an obsolete orbital implementation.

### Documentation issue

`docs/FRONTEND_GUIDE.md` links to `THIRD_PARTY_NOTICES.md`, which is absent. Remove or replace that stale link so it does not lead to a missing file.

### Git state

The `.git` directory exists, but `git ls-files` reports zero tracked files and `git status` lists the project files as untracked. Before the first commit, inspect the complete status and confirm generated data/build directories are ignored. This is not a reason to delete project files.

## Simple implementation steps

1. **Check ignore behavior.** Confirm generated data, caches, Python bytecode, `node_modules`, and `dist` do not appear as commit candidates. Keep local simulation history unless intentionally archived or removed.
2. **Resolve dependency duplication.** Select one canonical dependency setup; update README and CI commands; keep test/lint tools in the development dependency group.
3. **Resolve the two optional-code questions.** Decide whether the PlanIt reference-validation path and CLI are supported features. If not, remove each only with its associated tests/entry points and update docs. If yes, document how to invoke them and avoid implying they are required for normal operation.
4. **Fix the broken documentation link** in `FRONTEND_GUIDE.md`.
5. **Review Git status before the first commit.** Check tracked candidates and file sizes, then commit source, required bundled scientific assets, tests, and user-facing documentation; leave generated state out.
6. **Run existing CI commands after changes.** Verify the dependency install, documentation checker, backend tests, and frontend build still work. This is the validation gate for cleanup.

## Safety rule

Do not remove any source module solely because a search found few textual references. Dynamic imports, package entry points, tests, plugin/adapter registries, and user workflows can use files indirectly. For each proposed source deletion, confirm imports, runtime dispatch, tests, CLI entry points, and documentation first.
