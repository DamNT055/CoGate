import logging
import os
import random
from datetime import datetime

import numpy as np
import torch

UINT32_MOD = 2 ** 32


def sm_array(shared_mem, shape, dtype=np.double):
    """A numpy array backed by a shared memory block."""
    return np.ndarray(shape, dtype=dtype, buffer=shared_mem.buf)


def get_logger(log_dir, file_stem):
    """Root logger that writes plain messages to <log_dir>/<file_stem>_<time>.log and to stderr."""
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    file_time = datetime.now().strftime('%Y%m%d-%H%M%S')
    fh = logging.FileHandler(f'{log_dir}/{file_stem}_{file_time}.log')
    fh.setLevel(logging.DEBUG)
    logger.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setLevel(logging.DEBUG)
    logger.addHandler(sh)
    return file_time, logger


def derive_seed(base_seed, *parts):
    """A 32-bit seed derived from a base seed and integer parts (client, loader, round)."""
    seed = int(base_seed) % UINT32_MOD
    for idx, part in enumerate(parts, start=1):
        seed = (seed * 1664525 + 1013904223 + int(part) + idx * 374761393) % UINT32_MOD
    return seed


def seed_worker(_worker_id):
    worker_seed = torch.initial_seed() % UINT32_MOD
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def choose_stable_neighbor(adjacent_ids, self_id):
    """--stable_run draws no neighbor: it takes the smallest neighbor id other than the client."""
    for adj_id in sorted(int(a) for a in adjacent_ids):
        if adj_id != int(self_id):
            return adj_id
    return int(self_id)


def configure_runtime_seed(seed, deterministic=False):
    """Seed every RNG; with deterministic=True also request deterministic CUDA kernels."""
    seed = int(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    info = {'seed': seed, 'deterministic_runtime': bool(deterministic), 'cudnn_deterministic': False,
            'cudnn_benchmark': torch.backends.cudnn.benchmark, 'deterministic_algorithms': False,
            'warn_only': False, 'error': None}
    if deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        info.update(cudnn_deterministic=True, cudnn_benchmark=False)
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
            info.update(deterministic_algorithms=True, warn_only=True)
        except TypeError:
            try:
                torch.use_deterministic_algorithms(True)
                info['deterministic_algorithms'] = True
            except Exception as exc:
                info['error'] = str(exc)
        except Exception as exc:
            info['error'] = str(exc)
    return info


class AverageMeter:
    """Current value and running average."""

    def __init__(self):
        self.val = self.avg = self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def calc_remain_time(max_iter, cur_i, iter_time):
    t_m, t_s = divmod((max_iter - cur_i) * iter_time.avg, 60)
    t_h, t_m = divmod(t_m, 60)
    return '{:02d}:{:02d}:{:02d}'.format(int(t_h), int(t_m), int(t_s))
