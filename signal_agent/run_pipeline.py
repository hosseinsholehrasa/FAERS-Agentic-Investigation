#!/usr/bin/env python3
"""
Stage 1 (disproportionality) followed by Stage 2 (six deterministic tools) for one cohort.
No LLM, no GPU. Candidate signals in config.EXCLUDED_SOCS are excluded before Stage 2.

    python3 -m signal_agent.run_pipeline --cohort MYELOMA --workers 32

Stage 3 runs separately on the audit trail written here (signal_agent.stage3_agent).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from . import config, db
from .stage0_preprocessing import cohort_db
from .stage1_signal_detection.disproportionality import generate_candidate_signals
from .stage2_agent.investigate import run_deterministic
from .stage2_agent.schemas import Signal


def _log(message: str = "") -> None:
    print(message, file=sys.stderr, flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cohort", default=None, help="Cohort name (default: config.ACTIVE_COHORT_NAME)")
    parser.add_argument("--rebuild-stage1", action="store_true", help="Recompute the candidate signals.")
    parser.add_argument("--limit", type=int, default=None, help="Investigate only the first N signals (smoke test).")
    parser.add_argument("--workers", type=int, default=1,
                        help="Stage 2 worker processes; each gets 1/N of the CPU threads and memory.")
    return parser.parse_args()


def load_or_build_candidates(con, cohort: config.Cohort, rebuild: bool) -> list[dict]:
    """Stage 1 candidates outside config.EXCLUDED_SOCS.

    Stage 1 is reused from disk when present. The unfiltered pool (_all) is saved as well.
    """
    stem = f"candidate_signals_{cohort.name.lower()}"
    path = config.OUTPUT_DIR / f"{stem}{config.SOC_FILTERED_SCOPE_SUFFIX}{config.dedup_suffix()}.json"
    if path.exists() and not rebuild:
        _log(f"Loading candidate signals: {path}")
        return json.loads(path.read_text())

    all_path = config.OUTPUT_DIR / f"{stem}_all{config.dedup_suffix()}.json"
    if all_path.exists() and not rebuild:
        _log(f"Loading unfiltered candidate pool: {all_path}")
        candidates = json.loads(all_path.read_text())
    else:
        _log("Running Stage 1 disproportionality analysis...")
        candidates = [c.__dict__ for c in generate_candidate_signals(con, cohort)]
        all_path.write_text(json.dumps(candidates, indent=2))
        _log(f"Wrote {len(candidates)} unfiltered candidates -> {all_path}")

    filtered = [c for c in candidates if c.get("meddra_soc") not in config.EXCLUDED_SOCS]
    path.write_text(json.dumps(filtered, indent=2))
    _log(f"Wrote {len(filtered)} SOC-filtered candidates -> {path}")
    return json.loads(path.read_text())


def _investigate_one(con, cd: dict) -> dict:
    """Stage 2 (all 6 tools) for one candidate; returns its
    audit-trail entry."""
    signal = Signal.from_candidate_dict(cd)
    profile = run_deterministic(con, signal)
    return {
        "signal_id": signal.signal_id,
        "candidate_signal": cd,
        "evidence_profile": profile.to_dict(),
    }


_worker_con = None


def _init_worker(n_workers: int) -> None:
    global _worker_con
    threads = max(1, db._default_threads() // n_workers)
    _worker_con = db.connect(read_only=True, threads=threads, memory_fraction=1.0 / n_workers)


def _worker_investigate(cd: dict) -> dict:
    return _investigate_one(_worker_con, cd)


def main() -> int:
    args = parse_args()
    started = time.time()
    cohort = config.get_cohort(args.cohort)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    con = db.connect(read_only=True)
    candidate_dicts = load_or_build_candidates(con, cohort, args.rebuild_stage1)
    if args.limit is not None:
        candidate_dicts = candidate_dicts[: args.limit]

    # Output goes to output/deterministic/, dated so a rerun does not overwrite an earlier day.
    run_dir = config.OUTPUT_DIR / config.DETERMINISTIC_RUN_ID
    run_dir.mkdir(parents=True, exist_ok=True)
    date_str = time.strftime("%Y-%m-%d")
    base_name = (f"{cohort.name.lower()}_{config.DETERMINISTIC_RUN_ID}{config.SOC_FILTERED_SCOPE_SUFFIX}"
                 f"{config.dedup_suffix()}_{date_str}")

    _log(f"Investigating {len(candidate_dicts)} candidate signals ({cohort.name}), workers={args.workers}")

    # Cohort-only copy of the FAERS event tables that the tools query
    # (stage0_preprocessing/cohort_db.py). Built/checked HERE, once, before
    # any worker starts -- workers only attach it read-only.
    if candidate_dicts:
        cohort_db.ensure_built(cohort)

    entries: list[dict | None] = [None] * len(candidate_dicts)
    t0 = time.time()
    if args.workers <= 1:
        for n, cd in enumerate(candidate_dicts, start=1):
            _log(f"[{n}/{len(candidate_dicts)}] {cd['drug']} -> {cd['reaction']}")
            entries[n - 1] = _investigate_one(con, cd)
    else:
        con.close()  # workers open their own connections
        con = None
        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=_init_worker, initargs=(args.workers,)
        ) as ex:
            futures = {ex.submit(_worker_investigate, cd): i for i, cd in enumerate(candidate_dicts)}
            for n, fut in enumerate(as_completed(futures), start=1):
                entries[futures[fut]] = fut.result()
                if n % 100 == 0 or n == len(candidate_dicts):
                    rate = n / max(time.time() - t0, 1e-9)
                    _log(f"  {n}/{len(candidate_dicts)} done ({rate:.1f}/s, ETA {(len(candidate_dicts) - n) / rate:.0f}s)")
    if con is not None:
        con.close()

    audit_trail: list[dict] = [e for e in entries if e is not None]
    final_results: list[dict] = [
        {
            "drug": e["candidate_signal"]["drug"],
            "reaction": e["candidate_signal"]["reaction"],
            "case_count": e["candidate_signal"]["a"],
            "ror": e["candidate_signal"]["ror"],
        }
        for e in audit_trail
    ]

    audit_path = run_dir / f"audit_trail_{base_name}.json"
    audit_path.write_text(json.dumps(audit_trail, indent=2))
    results_path = run_dir / f"final_results_{base_name}.json"
    results_path.write_text(json.dumps(final_results, indent=2))

    _log("")
    _log("=" * 80)
    _log("PIPELINE COMPLETE")
    _log("=" * 80)
    _log(f"Cohort               : {cohort.name}")
    _log(f"Stage 2              : deterministic (all {len(config.AGENT_TOOL_NAMES)} tools)")
    _log(f"Signals investigated : {len(final_results)}")
    _log(f"Audit trail          : {audit_path}")
    _log(f"Final results        : {results_path}")
    _log(f"Elapsed              : {time.time() - started:.1f}s")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
