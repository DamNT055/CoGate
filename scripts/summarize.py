"""Summarize finished runs into the paper's tables, next to the numbers the paper reports.

    python scripts/summarize.py [--runs runs] [--paper results/paper_results.csv]

Reads every runs/<method>_<task>_a<alpha>_r<ratio>_s<seed>_<variant>/stdout.log that has a complete
metric window. Cells or seeds that have not been run are left blank.
"""
import argparse
import csv
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metric  # noqa: E402

NAME = re.compile(r'^(cogate|semidfl)_(mnist|fashion|cifar10)_a([\d.]+)_r([\d.]+)_s(\d+)_(\w+)$')
GRID = [(t, a, r) for t, rs in (('mnist', ('0.5', '0.1')), ('fashion', ('0.5', '0.1')), ('cifar10', ('5', '1')))
        for a in ('100', '0.1') for r in rs]
ABL = [('cifar10', '0.1', '1', v) for v in ('noteach', 'pooled')] + \
      [('mnist', '0.1', '0.1', v) for v in ('noteach', 'pooled')] + \
      [('fashion', '0.1', '0.1', v) for v in ('noteach', 'pooled', 'vote50', 'nosgm', 'lamf0')]
TOPO = [('mnist', 'topo3'), ('fashion', 'topo4'), ('cifar10', 'topo5')]
TOPO_CELL = {'mnist': ('0.1', '0.1'), 'fashion': ('0.1', '0.1'), 'cifar10': ('0.1', '1')}


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def fmt(x, sign=False):
    return '' if x is None else (f'{x:+.2f}' if sign else f'{x:.2f}')


def load_runs(root):
    acc = {}
    if not os.path.isdir(root):
        return acc
    for d in os.listdir(root):
        m = NAME.match(d)
        log = os.path.join(root, d, 'stdout.log')
        if not m or not os.path.exists(log):
            continue
        got, _ = metric.parse(log, 10, require_final=True)
        if got:
            acc[m.groups()] = got[0]
    return acc


def load_paper(path):
    acc = {}
    with open(path, encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if row['accuracy']:
                key = (row['method'], row['task'], row['alpha'], row['label_ratio'], row['seed'], row['variant'])
                acc[key] = float(row['accuracy'])
    return acc


def table(acc, title):
    print(f'\n== {title} ==')
    print('Main grid: client-averaged accuracy, mean over the seeds found')
    print(f'{"cell":24s} {"CoGate":>8s} {"SemiDFL":>8s} {"margin":>8s}  seeds')
    for t, a, r in GRID:
        c = [acc[('cogate', t, a, r, s, 'full')] for s in ('42', '43', '44') if ('cogate', t, a, r, s, 'full') in acc]
        b = [acc[('semidfl', t, a, r, s, 'full')] for s in ('42', '43', '44') if ('semidfl', t, a, r, s, 'full') in acc]
        mc, mb = mean(c), mean(b)
        mg = mc - mb if mc is not None and mb is not None else None
        print(f'{t + f" a={a} r={r}%":24s} {fmt(mc):>8s} {fmt(mb):>8s} {fmt(mg, True):>8s}  {len(c)}/{len(b)}')
    print('Ablations: variant minus full CoGate at the same seed, mean over seeds')
    for t, a, r, v in ABL:
        d = [acc[('cogate', t, a, r, s, v)] - acc[('cogate', t, a, r, s, 'full')] for s in ('42', '43', '44')
             if ('cogate', t, a, r, s, v) in acc and ('cogate', t, a, r, s, 'full') in acc]
        print(f'{t + f" a={a} r={r}%":24s} {v:8s} {fmt(mean(d), True):>8s}  n={len(d)}')
    print('Topologies: seed 42')
    for t, v in TOPO:
        a, r = TOPO_CELL[t]
        c, b = acc.get(('cogate', t, a, r, '42', v)), acc.get(('semidfl', t, a, r, '42', v))
        mg = c - b if c is not None and b is not None else None
        print(f'{t + " " + v:24s} {fmt(c):>8s} {fmt(b):>8s} {fmt(mg, True):>8s}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='runs')
    ap.add_argument('--paper', default=os.path.join(os.path.dirname(__file__), '..', 'results', 'paper_results.csv'))
    a = ap.parse_args()
    mine = load_runs(a.runs)
    if mine:
        table(mine, f'your runs ({len(mine)} finished in {a.runs})')
    table(load_paper(a.paper), 'paper (results/paper_results.csv)')
