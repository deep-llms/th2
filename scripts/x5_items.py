"""12 Dec: per-item results of the x5 downstream scores (ARC-Challenge, WinoGrande, OpenBookQA, SciQ, BoolQ) for every
downloaded bundle, in one process (requests and the lm-eval sample template loaded once).
  python -I scripts/x5_items.py --parts <part*.tar.gz ...> --dest <dir> --requests <requests_x5.json> --raw <raw_template_x5.json>
Extracts each part into <dest> (data filter; new files only), then writes downstream_items[_r1]_x5.npz and
downstream_summary[_r1]_x5.json next to every downstream_scores[_r1]_x5.json that has no items yet.
"""
import argparse
import json
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--parts', type=Path, nargs='*', default=[])
    p.add_argument('--dest', type=Path, required=True)
    p.add_argument('--requests', type=Path, required=True)
    p.add_argument('--raw', type=Path, required=True)
    a = p.parse_args()
    from scripts.local_downstream import load_requests
    from efficient_llm.warm_order import loop_screen_downstream as lsd
    a.dest.mkdir(parents=True, exist_ok=True)
    for part in a.parts:
        with tarfile.open(part) as tar:
            # regular files only: the a01 bundles carry summary.json as a symlink to the node path (not its content)
            members = [m for m in tar.getmembers() if m.isfile() and not (a.dest / m.name).exists()]
            tar.extractall(a.dest, members=members, filter='data')
        print('EXTRACTED', part.name, len(members), flush=True)
    prepared = load_requests(a.requests, 'x5')
    raw = json.loads(a.raw.read_text())
    kw = dict(expected_counts=lsd.COUNTS_X5, tasks=lsd.TASKS_X5, primary=lsd.PRIMARY_X5)
    done = 0
    for f in sorted(a.dest.glob('*/s*/*/downstream_scores*_x5.json')):
        tag = f.name[len('downstream_scores'):-len('.json')]
        out = f.parent / f'downstream_items{tag}.npz'
        if out.exists():
            continue
        scores = json.loads(f.read_text())['scores']
        summary = lsd.save_items(lsd.items(raw, prepared, scores, **kw), out)
        (f.parent / f'downstream_summary{tag}.json').write_text(json.dumps(dict(arm=f.parent.name, seed=int(f.parent.parent.name[1:]),
                                                                              tasks=summary), indent=1) + '\n')
        done += 1
    print('ITEMS_WRITTEN', done, flush=True)


if __name__ == '__main__':
    main()
