"""E2X: the continuation of the DOT E2 training stream for 8x / 16x token runs (user, 1 Dec 2026).

E2 (scripts/local_dot_e2_rebuild.py) is the first 2,000,000,000 tokens of the packed DCLM heal stream (pinned shard
order resources/a2_corpora_30b_20261029.json). It used shards 0..13 and the first 75,395,518 heal tokens of shard 14.
E2X is the NEXT --tokens tokens of the same heal stream (the rest of shard 14, then shards 15, 16, ... in file order),
so it never overlaps E2, cut into 512-token rows and permuted with the same rule as E2 (repack_e2: numpy
default_rng(0) row permutation, row-start flags set). E2 itself, its measurement / calibration rows and every earlier
run stay untouched; an 8x / 16x run trains on its 4x rows followed by E2X rows.

  python scripts/local_dot_e2x_build.py --root /disk/thuat/dot_data_20261126 --shards 50 --tokens 4000000000 --workers 10
(raw/dclm/<index>.parquet for every shard < --shards must be downloaded; tokenized shards are reused when present.)
Writes <root>/dot/e2x/train.{bin,starts}, train_order.npy and <root>/dot/e2x_build.json (sources and output hashes).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.a2_dot_rebuild_data import repack_e2  # noqa: E402
from scripts.a2_prepare_corpora import sha, shard_worker, verify_file, write_json  # noqa: E402

E2_TOKENS = 2_000_000_000


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--shards', type=int, default=50)
    p.add_argument('--tokens', type=int, default=4_000_000_000)
    p.add_argument('--workers', type=int, default=10)
    a = p.parse_args()
    if a.tokens % 512:
        raise ValueError('tokens must be a multiple of 512')
    recipe = json.loads((ROOT/'resources/a2_corpora_30b_20261029.json').read_text())
    tok_dir = a.root/'tokenizer'
    for name, want in recipe['tokenizer_files'].items():
        if sha(tok_dir/name) != want:
            raise ValueError('Tokenizer hash differs: ' + name)
    tok_sha = recipe['tokenizer_files']['tokenizer.json']
    e2 = json.loads((a.root/'dot'/'e2_local_rebuild.json').read_text())
    if not e2['ok']:
        raise ValueError('E2 rebuild record is not a verified match')
    used = {s['source_index']: s['tokens'] for s in e2['heal_prefix_sources']}
    if sum(used.values()) != E2_TOKENS:
        raise ValueError('E2 heal prefix does not sum to 2e9')
    files = recipe['corpora']['dclm']['files'][:a.shards]
    deadline = time.monotonic() + 8 * 3600
    tasks = []
    for record in files:
        record = dict(record, local=str(a.root/'raw'/'dclm'/f"{record['index']:05d}.parquet"))
        tasks.append((record, str(tok_dir/'tokenizer.json'), tok_sha, str(a.root/'shards'/f"{record['index']:05d}"), deadline))
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        results = list(pool.map(shard_worker, tasks))
    heal = [r['streams']['heal']['tokens'] for r in results]
    for idx, tokens in used.items():  # the reused shards must be the very ones E2 was cut from
        if heal[idx] < tokens or (idx != max(used) and heal[idx] != tokens):
            raise ValueError(f'shard {idx} heal tokens {heal[idx]} disagree with the E2 record {tokens}')
    available = sum(heal) - E2_TOKENS
    print('HEAL_TOKENS_PER_SHARD', heal, 'after E2', available, flush=True)
    if available < a.tokens:
        raise ValueError(f'Need more shards: {available} heal tokens after E2 < {a.tokens}')
    packed = a.root/'packed'/'dclm_e2x'
    packed.mkdir(parents=True, exist_ok=False)
    count, sources = 0, []
    with (packed/'heal.bin').open('xb') as ids, (packed/'heal.starts').open('xb') as starts:
        for (record, *_), saved in zip(tasks, results):
            skip = used.get(record['index'], 0)
            take = min(a.tokens - count, saved['streams']['heal']['tokens'] - skip)
            if take <= 0:
                if count >= a.tokens:
                    break
                continue
            root = Path(_[2])
            for suffix in ('.bin', '.starts'):
                verify_file(root/('heal' + suffix), saved['files']['heal' + suffix])
            for suffix, width, out in (('.bin', 4, ids), ('.starts', 1, starts)):
                remaining = take * width
                with (root/('heal' + suffix)).open('rb') as f:
                    f.seek(skip * width)
                    while remaining:
                        b = f.read(min(8 << 20, remaining))
                        if not b:
                            raise ValueError('Short shard stream')
                        out.write(b)
                        remaining -= len(b)
            sources.append(dict(source_index=record['index'], skip=skip, tokens=take))
            count += take
    if count != a.tokens:
        raise ValueError('E2X continuation incomplete')
    proof = repack_e2(packed, a.root/'dot'/'e2x', limits=[('train', 'heal', a.tokens)])['train']
    write_json(a.root/'dot'/'e2x_build.json', dict(proof=proof, sources=sources, heal_tokens_per_shard=heal,
                                                   e2_tokens=E2_TOKENS, recipe='resources/a2_corpora_30b_20261029.json'))
    print('E2X_BUILT', json.dumps(dict(proof=proof, sources=len(sources))), flush=True)


if __name__ == '__main__':
    main()
