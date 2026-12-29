"""Run or resume a two-agent Stage 3 investigation, or record an expert review."""
import argparse
import json
import sys
import uuid
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--memory', type=Path, default=Path('signal_agent/output/stage3/research_memory.duckdb'))
    parser.add_argument('--checkpoints', type=Path, default=Path('signal_agent/output/stage3/checkpoints.sqlite3'))
    parser.add_argument('--pilot-size', type=int, help='Select a deterministic diverse pilot from the full audit')
    parser.add_argument('--pilot-seed', type=int, help='Seed for breaking pilot coverage ties (recorded in the selection manifest)')
    parser.add_argument('--selection', type=Path, help='Rerun the signals of an earlier .selection.json manifest, in its order')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--model')
    parser.add_argument('--role-model', action='append', default=[], metavar='ROLE=MODEL')
    parser.add_argument('--max-revisions', type=int, choices=[0, 1], default=1)
    parser.add_argument('--external-evidence', action='store_true')
    parser.add_argument('--no-external', action='store_true', help='Disable external evidence')
    parser.add_argument('--pubmed-only', action='store_true')
    parser.add_argument('--external-limit', type=int, choices=range(1, 21), default=5)
    parser.add_argument('--publication-cutoff')
    parser.add_argument('--refresh-external', action='store_true')
    parser.add_argument('--thread-id', help='Explicit ID for a single new investigation')
    parser.add_argument('--resume', metavar='THREAD_ID', help='Resume an interrupted investigation')
    parser.add_argument('--review', type=int, help='Review an investigation directly by DuckDB ID')
    parser.add_argument('--reviewer')
    parser.add_argument('--correction')
    parser.add_argument('--approve', action='store_true', help='Approve; omit to reject or revoke')
    parser.add_argument('--workers', type=int, default=1,
                        help='Run the selected signals in N parallel processes (hosted models); results are merged in order')
    parser.add_argument('--cache', nargs='?', type=Path, const=Path('signal_agent/output/stage3/cache'), metavar='DIR',
                        help='Reuse a validated result for a signal instead of running it again, when the evidence, model, '
                             'prompts and settings are identical (default DIR signal_agent/output/stage3/cache)')
    args = parser.parse_args()
    if args.selection is not None and args.pilot_size is not None:
        parser.error('--selection and --pilot-size are alternatives')
    if args.pilot_size is not None and (args.limit is not None or args.resume):
        parser.error('--pilot-size cannot combine with --limit or --resume')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.pubmed_only and not args.external_evidence:
        parser.error('--pubmed-only requires external retrieval')
    if args.external_evidence and args.no_external:
        parser.error('--external-evidence conflicts with --no-external')
    if args.review is not None and args.resume:
        parser.error('Choose either direct review or checkpoint resume')
    if args.review is not None and not (args.reviewer and args.correction):
        parser.error('--review requires --reviewer and --correction')
    if args.publication_cutoff:
        from datetime import date
        date.fromisoformat(args.publication_cutoff)
    role_models = {}
    for item in args.role_model:
        role, sep, model = item.partition('=')
        if not sep or not model:
            parser.error('--role-model must be ROLE=MODEL')
        role_models[role] = model

    from .agent import run_agent
    from .llm_client import create_clients
    from .memory import ResearchMemory
    memory = ResearchMemory(args.memory)
    external = None
    try:
        if args.review is not None:
            memory.review(args.review, args.reviewer, args.approve, args.correction)
            return 0
        if args.output is None or (args.audit is None and not args.resume):
            parser.error('--output and either --audit or --resume are required')
        if args.audit and args.output.resolve() == args.audit.resolve():
            parser.error('--output must differ from --audit')
        if args.output.exists() and not args.resume:
            parser.error('Output already exists; choose a new path')
        entries = json.loads(args.audit.read_text()) if args.audit else []
        selected = entries[:args.limit]
        if args.selection is not None:
            ids = json.loads(args.selection.read_text())['signal_ids']
            by_id = {e['signal_id']: e for e in entries}
            missing = [i for i in ids if i not in by_id]
            if missing:
                parser.error(f'Selection signals missing from the audit: {missing[:3]}')
            selected = [by_id[i] for i in ids]
        if args.pilot_size is not None:
            from .pilot import select_pilot
            selected, manifest = select_pilot(entries, args.pilot_size,
                                              **({'seed': args.pilot_seed} if args.pilot_seed is not None else {}))
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_output(args.output.with_suffix('.selection.json'), manifest)
        if args.thread_id and len(selected) != 1:
            parser.error('--thread-id requires exactly one selected audit entry')
        if args.workers > 1:
            if args.resume or args.thread_id:
                parser.error('--workers cannot combine with --resume or --thread-id')
            return run_parallel(args, selected)
        clients = create_clients(args.model, role_models)
        if args.external_evidence:
            from .external_evidence import ExternalEvidenceClient
            external = ExternalEvidenceClient(refresh=args.refresh_external)
        options = dict(max_revisions=args.max_revisions, external_client=external, external_limit=args.external_limit,
                       publication_cutoff=args.publication_cutoff, include_trials=not args.pubmed_only,
                       checkpoint_path=args.checkpoints)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.resume:
            result = run_agent(None, clients, memory, resume=True, thread_id=args.resume, **options)
            results = json.loads(args.output.read_text()) if args.output.exists() else []
            results = [r for r in results if r.get('thread_id') != result['thread_id']] + [result]
            selected = []
        else:
            results = []
        for entry in selected:
            key = cache_key(entry, args) if args.cache else None
            cached = read_cache(args.cache, key) if key else None
            if cached is not None:
                print(f'Stage 3 cached: {entry["signal_id"]}', file=sys.stderr, flush=True)
                results.append({**cached, 'cache': {'hit': True, 'key': key}})
                write_output(args.output, results)
                continue
            thread = args.thread_id or str(uuid.uuid4())
            print(f'Stage 3 thread: {thread}', file=sys.stderr, flush=True)
            try:
                result = run_agent(entry, clients, memory, thread_id=thread, **options)
            except Exception as exc:  # one failed investigation must not stop the batch
                print(f'Stage 3 thread {thread} not evaluated: {type(exc).__name__}', file=sys.stderr, flush=True)
                result = {'signal_id': entry['signal_id'], 'thread_id': thread, 'status': 'NOT_EVALUATED',
                          'validation_status': 'NOT_EVALUATED', 'error': f'{type(exc).__name__}: {exc}'[:500],
                          'resume': f'--resume {thread}'}
            if key and result.get('validation_status') == 'VALIDATED':  # only results with checked values are reused
                write_cache(args.cache, key, result)
                result = {**result, 'cache': {'hit': False, 'key': key}}
            results.append(result)
            write_output(args.output, results)
        write_output(args.output, results)
        return int(any(r['status'] in ('FAILED', 'NOT_EVALUATED') for r in results))
    finally:
        if external is not None:
            external.close()
        memory.close()


def run_parallel(args, selected):
    """Split the signals into --workers shards, run each as its own process, merge the results in selection order.

    Each shard has its own output, memory and checkpoint files; the external-evidence cache coordinates the NCBI
    rate limit across processes, and the result cache (--cache) is shared.
    """
    import subprocess
    # Cached results are read here, so only the signals that really need model calls are split across workers.
    cached = {}
    if args.cache:
        for entry in selected:
            key = cache_key(entry, args)
            hit = read_cache(args.cache, key)
            if hit is not None:
                cached[entry['signal_id']] = {**hit, 'cache': {'hit': True, 'key': key}}
    todo = [e for e in selected if e['signal_id'] not in cached]
    print(f'Stage 3: {len(cached)} signals from the cache, {len(todo)} to run', file=sys.stderr, flush=True)
    if not todo:
        results = [cached[e['signal_id']] for e in selected]
        write_output(args.output, results)
        print(f'Stage 3: merged {len(results)} results -> {args.output}', file=sys.stderr, flush=True)
        return int(any(r['status'] in ('FAILED', 'NOT_EVALUATED') for r in results))
    workers = min(args.workers, len(todo))
    shard_dir = args.output.with_name(args.output.stem + '_shards')
    shard_dir.mkdir(parents=True, exist_ok=True)
    own = ('--workers', '--output', '--memory', '--checkpoints', '--selection', '--pilot-size', '--pilot-seed', '--limit')
    base, skip = [], False
    for arg in sys.argv[1:]:  # forward every option except the ones each shard gets its own value for
        if skip:
            skip = False
        elif arg.split('=', 1)[0] in own:
            skip = '=' not in arg
        else:
            base.append(arg)
    processes = []
    for k in range(workers):
        ids = [e['signal_id'] for e in todo[k::workers]]
        stem = shard_dir / f'shard{k:02d}'
        write_output(stem.with_suffix('.selection.json'), {'strategy': 'shard', 'signal_ids': ids})
        for suffix in ('.json', '.memory.duckdb', '.checkpoints.sqlite3'):
            path = stem.with_suffix(suffix)
            if path.exists():
                path.unlink()
        command = [sys.executable, '-m', 'signal_agent.stage3_agent', *base,
                   '--selection', str(stem.with_suffix('.selection.json')), '--output', str(stem.with_suffix('.json')),
                   '--memory', str(stem.with_suffix('.memory.duckdb')),
                   '--checkpoints', str(stem.with_suffix('.checkpoints.sqlite3'))]
        log = open(stem.with_suffix('.log'), 'w')
        import os
        env = dict(os.environ)
        bases = [b for b in os.environ.get('STAGE3_OLLAMA_BASES', '').split(',') if b]
        if bases:  # local models: one Ollama server per worker (Ollama serves Qwen 3.5 one request at a time)
            env['OLLAMA_API_BASE'] = env['OLLAMA_HOST'] = bases[k % len(bases)]
        processes.append((subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env), log))
    print(f'Stage 3: {len(todo)} signals in {workers} parallel processes; logs in {shard_dir}', file=sys.stderr, flush=True)
    import time
    started, last = time.time(), -1
    while any(process.poll() is None for process, _ in processes):
        time.sleep(30)
        done = sum(len(_read_results(shard_dir / f'shard{k:02d}.json')) for k in range(workers))
        if done != last:
            elapsed = time.time() - started
            eta = elapsed / done * (len(todo) - done) if done else None
            print(f'Stage 3 progress: {done}/{len(todo)} signals done, {elapsed / 60:.1f} min elapsed'
                  + (f', about {eta / 60:.0f} min left' if eta is not None else ''), file=sys.stderr, flush=True)
            last = done
    for process, log in processes:
        process.wait()
        log.close()
    pool = dict(cached)
    for k in range(workers):
        path = (shard_dir / f'shard{k:02d}').with_suffix('.json')
        for result in json.loads(path.read_text()) if path.exists() else []:
            pool[result['signal_id']] = result
    results = []
    for entry in selected:
        results.append(pool.get(entry['signal_id']) or {
            'signal_id': entry['signal_id'], 'status': 'NOT_EVALUATED', 'validation_status': 'NOT_EVALUATED',
            'error': 'Shard process produced no result; see its log'})
    write_output(args.output, results)
    print(f'Stage 3: merged {len(results)} results -> {args.output}', file=sys.stderr, flush=True)
    return int(any(r['status'] in ('FAILED', 'NOT_EVALUATED') for r in results))


def _read_results(path):
    """Results a shard has written so far (each shard rewrites its file atomically after every signal)."""
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return []


def cache_key(entry, args):
    """Everything that can change a signal's result: its Stage 2 evidence, model, prompts and settings."""
    from .. import config
    from .agent import PROMPT_VERSION, digest
    return digest({'signal_id': entry['signal_id'], 'evidence': digest(entry), 'model': args.model,
                   'role_models': sorted(args.role_model), 'prompt_version': PROMPT_VERSION,
                   'reasoning_effort': config.LLM_REASONING_EFFORT, 'seed': config.LLM_SEED,
                   'max_new_tokens': config.LLM_MAX_NEW_TOKENS,
                   'max_revisions': args.max_revisions,
                   'external': args.external_evidence,
                   'external_limit': args.external_limit, 'pubmed_only': args.pubmed_only,
                   'publication_cutoff': args.publication_cutoff})


def read_cache(directory, key):
    path = directory / f'{key}.json'
    return json.loads(path.read_text()) if path.exists() else None


def write_cache(directory, key, result):
    directory.mkdir(parents=True, exist_ok=True)
    write_output(directory / f'{key}.json', result)


def write_output(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


if __name__ == '__main__':
    raise SystemExit(main())
