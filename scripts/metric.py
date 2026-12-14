"""The paper's metric from a run log: client-averaged accuracy and its standard deviation across clients.

    python scripts/metric.py runs/<run>/stdout.log [--window 10] [--require-final]

Each client's accuracy on the full test set is averaged over the last `window` test rounds (every
fifth round, so rounds 455-500 for a 500-round run), then the mean and the standard deviation are
taken across clients. Only full-test evaluations count: before round 450 the driver scores a fixed
512-image batch, which is used for the training curves only.

--require-final also needs the driver's final Statistics section (a run that was stopped after
round ~460 already has a complete window but has not finished).
Exit status: 0 when a number is printed, 1 otherwise.
"""
import re
import sys

FULL = re.compile(r'metric=test_full acc=([0-9.]+)')
WORKER = re.compile(r'worker=(\d+) ')
RND = re.compile(r'done \(Round (\d+)\)')
SUMMARY = re.compile(r'in last 10 test rounds:\s*([0-9.]+)')
FINAL = re.compile(r'=+ Statistics =+')


def parse(path, window=10, require_final=False):
    """((mean %, std % across clients, rounds used, clients), None) or (None, reason)."""
    final = False
    by_round, cur = {}, None          # round -> client -> accuracy; a resumed round replaces the earlier one
    with open(path, encoding='utf-8', errors='replace') as text:
        for line in text:
            m = RND.search(line)
            if m:
                cur = int(m.group(1))
            if require_final and not final and FINAL.search(line):
                final = True
            m = FULL.search(line)
            if m:
                accs = by_round.setdefault(cur, {})
                w = WORKER.search(line)
                accs[int(w.group(1)) if w else len(accs)] = float(m.group(1))

    if require_final and not final:
        return None, 'the run has not finished (no final Statistics section)'
    rounds = sorted(r for r in by_round if r is not None)
    if not rounds:
        return None, 'no full-evaluation rounds found'
    width = max(len(v) for v in by_round.values())
    complete = [r for r in rounds if len(by_round[r]) == width]
    if len(complete) < window:
        return None, 'only %d complete full-test rounds; need %d' % (len(complete), window)

    sel = complete[-window:]
    clients = sorted(by_round[sel[-1]])
    per_client = [sum(by_round[r][c] for r in sel) / window for c in clients]
    mean = sum(per_client) / width
    var = sum((v - mean) ** 2 for v in per_client) / width
    return (100 * mean, 100 * var ** 0.5, sel, width), None


def main(argv):
    path = argv[0]
    window = int(argv[argv.index('--window') + 1]) if '--window' in argv else 10
    got, err = parse(path, window, require_final='--require-final' in argv)
    if err:
        print('INCOMPLETE: %s' % err)
        return 1
    mean, std, sel, n = got
    print('rounds used : %s  (%d clients)' % (sel, n))
    print('metric      : %.2f%% +- %.2f%%' % (mean, std))
    with open(path, encoding='utf-8', errors='replace') as f:
        m = SUMMARY.search(f.read())
    if m:
        d = abs(float(m.group(1)) - mean)
        print('driver summary : %.2f%%  (difference %.3f)' % (float(m.group(1)), d))
    return 0


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1:]))
