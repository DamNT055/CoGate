"""Round-boundary checkpoints (--ckpt_dir), for schedulers with a wall-time limit.

At a checkpoint round every worker process writes the state of its clients, then the driver writes
its own state and, last, the COMPLETE marker. A checkpoint without the marker is ignored, so a job
killed while writing resumes from the previous complete one; only the newest one is kept.

Saved is everything a round reads from earlier rounds:
  - per client: the module state (classifier and generator), both optimizers, the AMP scaler, the
    loader generators that --stable_run seeds, and every plain attribute except the ones the
    constructor and set_train_data rebuild or the round re-reads from shared memory (NET_SKIP);
  - per worker process: the marginal gossip state, the neighbor each client drew, the RNG state;
  - in the driver: the post-mixing models (they refill shared memory on resume), the accuracy
    histories, the SGM and FDLA caches and the RNG state.

Without --stable_run a run is not deterministic, so a resumed run is a valid run of the same
configuration rather than a bit copy of an uninterrupted one. With --stable_run the two match.
"""
import json
import os
import random
import shutil
import time

import numpy as np
import torch

# Exit status of a run that checkpointed on a stop request: resume it, do not count a failure.
EXIT_RESUMABLE = 75
COMPLETE = 'COMPLETE.json'
DRIVER_FILE = 'driver.pt'

# Client attributes that are not saved. The constructor and set_train_data rebuild the first
# group identically; the driver loop re-reads the second from shared memory after a resume
# (refresh in main.py); the optimizers and the scaler are saved through their state_dict.
NET_SKIP = frozenset({
    'logger', 'device', 'labeled_loader', 'unlabeled_loader', 'test_loader', 'train_transform', 'test_transform',
    'cur_params', 'adj_params', 'teacher_states', 'admission_index', 'optimizer', 'dpm_optim', 'scaler',
})
LOADERS = ('labeled_loader', 'unlabeled_loader')
# Flags that may differ between the segments of one run; every other flag must match on resume.
VOLATILE_FLAGS = ('--ckpt_dir', '--ckpt_every', '--stop_file', '--gpu_list')


def worker_file(process_id):
    return 'worker_%d.pt' % int(process_id)


def round_dir(ckpt_dir, rnd):
    return os.path.join(ckpt_dir, 'round_%04d' % int(rnd))


def _round_of(name):
    try:
        return int(name.split('_', 1)[1]) if name.startswith('round_') else None
    except ValueError:
        return None


def latest_complete(ckpt_dir):
    """(round, directory) of the newest checkpoint that has its COMPLETE marker, else (0, None)."""
    if not ckpt_dir or not os.path.isdir(ckpt_dir):
        return 0, None
    best = (0, None)
    for name in os.listdir(ckpt_dir):
        rnd = _round_of(name)
        path = os.path.join(ckpt_dir, name)
        if rnd is not None and rnd > best[0] and os.path.exists(os.path.join(path, COMPLETE)):
            best = (rnd, path)
    return best


def read_marker(path):
    with open(os.path.join(path, COMPLETE), encoding='utf-8') as f:
        return json.load(f)


def mark_complete(path, meta):
    tmp = os.path.join(path, COMPLETE + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=1)
    os.replace(tmp, os.path.join(path, COMPLETE))


def prune(ckpt_dir, keep_round):
    """Delete every round directory but `keep_round`, complete or not."""
    for name in os.listdir(ckpt_dir):
        rnd = _round_of(name)
        if rnd is not None and rnd != int(keep_round):
            shutil.rmtree(os.path.join(ckpt_dir, name), ignore_errors=True)


def clear(ckpt_dir):
    """Delete all checkpoints of a finished run (the logs hold its result)."""
    if ckpt_dir and os.path.isdir(ckpt_dir):
        for name in os.listdir(ckpt_dir):
            if _round_of(name) is not None:
                shutil.rmtree(os.path.join(ckpt_dir, name), ignore_errors=True)


def atomic_save(obj, path):
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load(path):
    return torch.load(path, map_location=None if torch.cuda.is_available() else 'cpu')


def stop_requested(stop_file):
    return bool(stop_file) and os.path.exists(stop_file)


def run_fingerprint(argv):
    """The command-line flags of a run without the ones that may change between its segments."""
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
            continue
        if a in VOLATILE_FLAGS:
            skip = True
            continue
        if any(a.startswith(f + '=') for f in VOLATILE_FLAGS):
            continue
        out.append(a)
    return out


def check_fingerprint(path, argv):
    """Refuse to resume a checkpoint written by a run with other flags (e.g. an edited tag)."""
    saved = read_marker(path).get('fingerprint')
    now = run_fingerprint(argv)
    if saved is not None and saved != now:
        raise SystemExit('checkpoint %s was written with other flags:\n  saved: %s\n  now:   %s'
                         % (path, ' '.join(saved), ' '.join(now)))


def marker_meta(rnd, argv, extra=None):
    meta = {'round': int(rnd), 'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'fingerprint': run_fingerprint(argv)}
    meta.update(extra or {})
    return meta


# ---- RNG ---------------------------------------------------------------------------------------
def rng_state():
    return {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state.get('cuda') is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


# ---- one client --------------------------------------------------------------------------------
def network_state(net):
    attrs = {k: v for k, v in vars(net).items()
             if not k.startswith('_') and k != 'training' and k not in NET_SKIP}
    state = {'module': net.state_dict(), 'attrs': attrs, 'optimizer': net.optimizer.state_dict()}
    if getattr(net, 'dpm_optim', None) is not None:
        state['dpm_optim'] = net.dpm_optim.state_dict()
    if getattr(net, 'scaler', None) is not None:
        state['scaler'] = net.scaler.state_dict()
    gens = {}
    for name in LOADERS:
        gen = getattr(getattr(net, name, None), 'generator', None)
        if gen is not None:
            gens[name] = gen.get_state()
    state['loader_generators'] = gens
    return state


def load_network_state(net, state):
    """Restore a client built as at the start of the run (constructor, load_state_dict, set_train_data),
    on the device it trains on, so the optimizer state lands there too."""
    net.load_state_dict(state['module'])
    for k, v in state['attrs'].items():
        setattr(net, k, v)
    net.optimizer.load_state_dict(state['optimizer'])
    if 'dpm_optim' in state:
        net.dpm_optim.load_state_dict(state['dpm_optim'])
    if 'scaler' in state:
        net.scaler = torch.cuda.amp.GradScaler()
        if state['scaler']:                      # empty when saved from a disabled (CPU) scaler
            net.scaler.load_state_dict(state['scaler'])
    for name, gen_state in state.get('loader_generators', {}).items():
        getattr(net, name).generator.set_state(gen_state)


# ---- the marginal gossip (cogate/marginal.py) -----------------------------------
_MARGINAL_FIELDS = ('a', 'b', 'x', 'n')


def marginal_state(consensus):
    return None if consensus is None else {k: getattr(consensus, k) for k in _MARGINAL_FIELDS}


def load_marginal_state(consensus, state):
    if consensus is not None and state is not None:
        for k in _MARGINAL_FIELDS:
            setattr(consensus, k, state[k])
