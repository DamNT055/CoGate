"""Model mixing after each round (Section IV-C of the paper).

SemiDFL mixes every module with softmax weights over the neighbors' accuracy on their own
generated samples. CoGate keeps that rule for the generators and mixes the classifiers with
spectral-Gram mixing (SGM):

  1. sketch the clients' classifier updates g_j with a Gaussian matrix S (k = 128 rows) drawn
     from a seed every client shares, and form the Gram matrix Gamma = (SG - mean)^T (SG - mean);
  2. solve  min_W  sum_j w_j^T (Gamma + rho_B tr(Gamma)/n I) w_j  over doubly stochastic W
     supported on the graph (a small QP, OSQP warm-started from the previous round);
  3. blend  W = (1 - lambda_F) W_QP + lambda_F B  with B the fastest-mixing (FDLA) matrix of the
     graph, which keeps a consensus contraction of at least lambda_F (1 - sigma_2(B)).

Code orientation: row i of a mixing matrix holds the weights client i gives its neighbors.
"""
import math
import time
import warnings
from logging import INFO

import cvxpy as cp
import numpy as np
import scipy.special
import torch

from config import *
from cogate.diag import diag_emit

warnings.filterwarnings('ignore')

# The previous round's SGM matrix (QP warm start) and the FDLA base of the graph (solved once).
# Both are saved in checkpoints.
SGM_CACHE = {'mixing': None, 'topology_signature': None}
FDLA_CACHE = {'signature': None, 'base': None}


class _Timer:
    """Accumulates wall clock per phase for --cost_benchmark; a no-op otherwise."""

    def __init__(self, enabled):
        self.times = {} if enabled else None

    def start(self, device=None):
        if self.times is None:
            return None
        _sync(device)
        return time.perf_counter()

    def stop(self, start, key, device=None):
        if self.times is None or start is None:
            return
        _sync(device)
        self.times[key] = self.times.get(key, 0.0) + time.perf_counter() - start


def _sync(device):
    if isinstance(device, torch.device) and device.type == 'cuda':
        torch.cuda.synchronize(device)


def _compute_device():
    if torch.cuda.is_available() and len(gpu_list) > 0:
        return torch.device('cuda:0')
    return torch.device('cpu')


def _mix(models, keys, mixing_matrix, timer, timer_key):
    """Every client's entries `keys` replaced by the mixing_matrix-weighted sum over clients."""
    if len(keys) == 0:
        return [{} for _ in models]
    start = timer.start()
    mixing = torch.from_numpy(mixing_matrix.astype(np.float32, copy=False))
    mixed_models = [dict() for _ in models]
    for key in keys:
        shape, dtype = models[0][key].shape, models[0][key].dtype
        stacked = torch.stack([m[key].detach().reshape(-1).to(torch.float32) for m in models], dim=0)
        mixed = mixing @ stacked
        for i in range(len(models)):
            mixed_models[i][key] = mixed[i].reshape(shape).to(dtype)
    timer.stop(start, timer_key)
    return mixed_models


# ---- SemiDFL's rule ------------------------------------------------------------------------
def semidfl_mixing_matrix(adjacency, round_id, gen_acc):
    """Softmax over the neighbors' accuracy on their generated samples, from sample_start_round on
    (uniform before). gen_acc[j] is client j's accuracy history."""
    n = len(adjacency)
    mixing = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        neighbors = np.where(adjacency[i])[0]
        weights = np.ones(len(neighbors), dtype=np.float64)
        if (round_id + 1) >= sample_start_round:
            for k, j in enumerate(neighbors):
                if len(gen_acc[j]) > 0:
                    weights[k] = gen_acc[j][-1]
            weights -= np.mean(weights)
        mixing[i, neighbors] = scipy.special.softmax(weights)
    return mixing


# ---- SGM: sketched Gram matrix -------------------------------------------------------------
def _update_matrix(models, prev_models, keys, device, timer):
    """[d, n] matrix whose column j is client j's classifier update over this round."""
    total = sum(int(models[0][k].numel()) for k in keys)
    start = timer.start(device)
    g = torch.empty((total, len(models)), dtype=torch.float64, device=device)
    for j, (cur, prev) in enumerate(zip(models, prev_models)):
        offset = 0
        for k in keys:
            size = int(cur[k].numel())
            g[offset:offset + size, j].copy_(
                (cur[k].detach().reshape(-1) - prev[k].detach().reshape(-1)).to(device=device, dtype=torch.float64))
            offset += size
    timer.stop(start, 'build_g_sec', device)
    return g, total


def sketched_gram(models, prev_models, round_id, keys, device, timer):
    """Gamma = (S G)^T (S G) after centering across clients, with S ~ N(0, 1/k) seeded by the round.

    S is generated in blocks of 4 rows so that the d-column matrix never lives in memory at once.
    """
    g, update_dim = _update_matrix(models, prev_models, keys, device, timer)
    sketch_dim = min(SKETCH_DIM, update_dim)
    shared_seed = int(seed + round_id)
    rng = np.random.default_rng(shared_seed)
    row_block = min(4, sketch_dim)

    start = timer.start(device)
    sketches = torch.empty((sketch_dim, len(models)), dtype=torch.float64, device=device)
    for row in range(0, sketch_dim, row_block):
        rows = min(row_block, sketch_dim - row)
        block = torch.from_numpy(rng.standard_normal((rows, update_dim), dtype=np.float64))
        if device.type != 'cpu':
            block = block.to(device=device, dtype=torch.float64)
        sketches[row:row + rows] = block @ g
    sketches /= math.sqrt(sketch_dim)
    timer.stop(start, 'sketch_sec', device)

    start = timer.start(device)
    centered = sketches - torch.mean(sketches, dim=1, keepdim=True)
    gamma = (centered.T @ centered).detach().cpu().numpy()
    timer.stop(start, 'gamma_sec', device)
    del sketches, g
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return gamma


def effective_ridge():
    """rho_B = rho * sqrt(32 / batch size): smaller batches give noisier Gram matrices."""
    if sgm_ridge <= 0.0:
        return 0.0
    return float(sgm_ridge * math.sqrt(RIDGE_REF_BATCH / max(1, int(local_batch_size))))


# ---- SGM: the QP and the FDLA base --------------------------------------------------------
def solve_sgm(gamma, adjacency, init=None):
    """SGM mixing matrix (paper orientation: column j holds client j's weights)."""
    n = gamma.shape[0]
    mask = adjacency.T.astype(np.float64)
    gamma = 0.5 * (gamma + gamma.T)
    data_gamma = gamma.copy()
    ridge = effective_ridge()
    if ridge > 0.0 and n > 0:
        trace_mean = float(np.trace(gamma)) / n
        if trace_mean > 0.0:
            gamma = gamma + (ridge * trace_mean) * np.eye(n, dtype=gamma.dtype)

    W = cp.Variable((n, n))
    gamma_psd = cp.psd_wrap(gamma)
    problem = cp.Problem(
        cp.Minimize(cp.sum([cp.quad_form(W[:, j], gamma_psd) for j in range(n)])),
        [cp.sum(W, axis=0) == 1, cp.sum(W, axis=1) == 1, W >= 0, W <= 1, cp.multiply(1.0 - mask, W) == 0])
    W.value = np.eye(n, dtype=np.float64) if init is None else init

    installed = set(cp.installed_solvers())
    used_solver, last_error = None, None
    for solver in ('OSQP', 'CLARABEL', 'SCS'):
        if solver not in installed:
            continue
        try:
            if solver == 'OSQP':
                problem.solve(solver=solver, warm_start=True, verbose=False, eps_abs=1e-8, eps_rel=1e-8,
                              max_iter=100000)
            elif solver == 'SCS':
                problem.solve(solver=solver, warm_start=True, verbose=False, eps=1e-7, max_iters=50000)
            else:
                problem.solve(solver=solver, warm_start=True, verbose=False)
        except Exception as exc:
            last_error = exc
            continue
        if problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            used_solver = solver
            break
    if used_solver is None:
        raise RuntimeError(f'SGM program failed to solve. Last solver error: {last_error}')

    w = np.asarray(W.value, dtype=np.float64)
    w[np.abs(w) < 1e-10] = 0.0
    support = float(np.max(np.abs(w[mask == 0.0]))) if np.any(mask == 0.0) else 0.0
    row = float(np.max(np.abs(np.sum(w, axis=1) - 1.0)))
    col = float(np.max(np.abs(np.sum(w, axis=0) - 1.0)))
    if float(np.min(w)) < -1e-6 or support > 1e-6 or row > 1e-5 or col > 1e-5:
        raise RuntimeError(f'SGM matrix violates its constraints: min={np.min(w):.3e}, support={support:.3e}, '
                           f'row={row:.3e}, col={col:.3e}')
    w = np.clip(w, 0.0, 1.0)
    w[mask == 0.0] = 0.0

    base_floor = 0.0
    if sgm_base_weight > 0.0:
        base = fdla_base(mask)
        base_floor = 1.0 - (1.0 - sgm_base_weight * contraction(base)['spectral_gap']) ** 2
        w = (1.0 - sgm_base_weight) * w + sgm_base_weight * base
        w[mask == 0.0] = 0.0

    stats = contraction(w)
    stats.update(solver=used_solver, status=problem.status, base_floor=base_floor,
                 gme=normalized_mixing_error(w.T, data_gamma))
    return w, stats


def metropolis_base(mask):
    """Metropolis-Hastings weights of the graph: 1 / (1 + max(d_i, d_j)) per edge."""
    n = mask.shape[0]
    adj = (mask > 0.0).astype(np.float64)
    np.fill_diagonal(adj, 0.0)
    deg = adj.sum(axis=1)
    B = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if adj[i, j] > 0.0:
                B[i, j] = 1.0 / (1.0 + max(deg[i], deg[j]))
        B[i, i] = 1.0 - B[i].sum()
    return B


def fdla_base(mask):
    """Fastest-mixing symmetric doubly stochastic matrix of the graph (Xiao and Boyd, 2004):
    min ||W - 11^T/n||_2 over symmetric, nonnegative, graph-supported, row-stochastic W.
    Solved once per graph; falls back to the Metropolis weights if the SDP fails."""
    mask = np.asarray(mask, dtype=np.float64)
    signature = (mask > 0.0).astype(np.int8).tobytes()
    if FDLA_CACHE['signature'] == signature and FDLA_CACHE['base'] is not None:
        return FDLA_CACHE['base']

    fallback = metropolis_base(mask)
    n = mask.shape[0]
    support = (mask > 0.0).copy()
    np.fill_diagonal(support, True)
    try:
        adj = (mask > 0.0)
        np.fill_diagonal(adj, False)
        J = np.full((n, n), 1.0 / n, dtype=np.float64)
        W = cp.Variable((n, n), symmetric=True)
        constraints = [cp.sum(W, axis=1) == 1, W >= 0]
        for i in range(n):
            for j in range(i + 1, n):
                if not adj[i, j]:
                    constraints.append(W[i, j] == 0)
        problem = cp.Problem(cp.Minimize(cp.norm(W - J, 2)), constraints)
        solved = False
        for solver in ('CLARABEL', 'SCS'):
            if solver not in set(cp.installed_solvers()):
                continue
            try:
                problem.solve(solver=solver, verbose=False)
            except Exception:
                continue
            if problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                solved = True
                break
        if not solved or W.value is None:
            base = fallback
        else:
            base = np.asarray(W.value, dtype=np.float64)
            base = 0.5 * (base + base.T)
            base[base < 0.0] = 0.0
            base[~support] = 0.0
            row = base.sum(axis=1, keepdims=True)       # repair solver slack
            row[row == 0.0] = 1.0
            base = base / row
            if not _is_doubly_stochastic(base, support):
                base = fallback
    except Exception:
        base = fallback
    FDLA_CACHE['signature'] = signature
    FDLA_CACHE['base'] = base
    return base


def _is_doubly_stochastic(base, support, tol=1e-3):
    return (np.all(np.isfinite(base)) and np.min(base) >= -tol
            and float(np.max(np.abs(base.sum(axis=1) - 1.0))) <= tol
            and float(np.max(np.abs(base.sum(axis=0) - 1.0))) <= tol
            and float(np.max(np.abs(base[~np.asarray(support > 0.0)]))) <= tol)


def contraction(mixing_matrix):
    """sigma = ||W - J||_2, spectral gap 1 - sigma and contraction gap p = 1 - sigma^2."""
    W = np.asarray(mixing_matrix, dtype=np.float64)
    n = W.shape[0]
    J = np.full((n, n), 1.0 / n, dtype=np.float64)
    sigma = float(np.linalg.svd(W - J, compute_uv=False)[0])
    clipped = min(max(sigma, 0.0), 1.0)
    return {'sigma': sigma, 'spectral_gap': 1.0 - clipped, 'contraction_gap': 1.0 - clipped ** 2}


def normalized_mixing_error(mixing_matrix, gamma):
    """tr(W Gamma W^T) / tr(Gamma) in code orientation: the share of the update disagreement that
    survives one mixing step."""
    W = np.asarray(mixing_matrix, dtype=np.float64)
    data_gamma = 0.5 * (gamma + gamma.T)
    energy = float(max(np.trace(data_gamma), 0.0))
    if energy <= np.finfo(np.float64).eps:
        return 0.0
    return max(float(np.trace(W @ data_gamma @ W.T)), 0.0) / energy


# ---- one round -----------------------------------------------------------------------------
def mix_models(logger, models, adjacency, round_id, gen_acc, prev_models):
    """Mix the post-training models of all clients. Returns the post-mixing models."""
    keys = list(models[0].keys())
    classifier_keys = [k for k in keys if not k.startswith('dpm.')]
    generator_keys = [k for k in keys if k.startswith('dpm.')]
    semidfl_matrix = semidfl_mixing_matrix(adjacency, round_id, gen_acc)
    timer = _Timer(cost_benchmark)

    signature = adjacency.astype(np.int8).tobytes()
    if round_id == 0 or SGM_CACHE['topology_signature'] != signature:
        SGM_CACHE['mixing'] = None
        SGM_CACHE['topology_signature'] = signature

    classifier_matrix, gamma = semidfl_matrix, None
    if sgm:
        device = _compute_device()
        try:
            gamma = sketched_gram(models, prev_models, round_id, classifier_keys, device, timer)
        except RuntimeError as exc:
            if device.type != 'cuda' or 'out of memory' not in str(exc).lower():
                raise
            torch.cuda.empty_cache()
            device = torch.device('cpu')
            logger.log(INFO, f'SGM round={round_id + 1}: GPU out of memory, sketching on the CPU')
            gamma = sketched_gram(models, prev_models, round_id, classifier_keys, device, timer)
        start = timer.start()
        init = None if SGM_CACHE['mixing'] is None else SGM_CACHE['mixing'].T
        w_paper, stats = solve_sgm(gamma, adjacency, init=init)
        timer.stop(start, 'solve_qp_sec')
        classifier_matrix = w_paper.T
        SGM_CACHE['mixing'] = classifier_matrix
        logger.log(INFO, f'SGM round={round_id + 1} solver={stats["solver"]} status={stats["status"]} '
                         f'gme={stats["gme"]:.6f} sigma={stats["sigma"]:.6f} p={stats["contraction_gap"]:.6f} '
                         f'base_floor={stats["base_floor"]:.6f}')

    if diag_jsonl:
        _emit_mixing_diag(logger, models, prev_models, round_id, classifier_keys, classifier_matrix,
                          semidfl_matrix, gamma)

    mixed_classifiers = _mix(models, classifier_keys, classifier_matrix, timer, 'mix_classifier_sec')
    mixed_generators = _mix(models, generator_keys, semidfl_matrix, timer, 'mix_generator_sec')

    mixed = []
    for i in range(len(models)):
        neighbors = np.where(adjacency[i])[0]
        logger.log(INFO, f'DistAvg: {i} {neighbors}')
        weights = ', '.join(f'{w:.4f}' for w in classifier_matrix[i, neighbors])
        logger.log(INFO, f'Classifier weights ({"SGM" if sgm else "SemiDFL"}): [{weights}]')
        weights = ', '.join(f'{w:.4f}' for w in semidfl_matrix[i, neighbors])
        logger.log(INFO, f'Generator weights (SemiDFL): [{weights}]')
        mixed.append({**mixed_classifiers[i], **mixed_generators[i]})

    if timer.times:
        items = ', '.join(f'{k}={v * 1000.0:.2f}ms' for k, v in timer.times.items())
        logger.log(INFO, f'Aggregation benchmark round={round_id + 1}: {items}')
    return mixed


def _emit_mixing_diag(logger, models, prev_models, round_id, classifier_keys, classifier_matrix,
                      semidfl_matrix, gamma):
    """--diag_jsonl: mixing error and contraction of the matrix that mixed the classifiers and of
    SemiDFL's matrix, on the same round's update Gram matrix. With SemiDFL's mixing the Gram matrix
    is sketched here with the same seed schedule; nothing is written back."""
    try:
        if gamma is None:
            gamma = sketched_gram(models, prev_models, round_id, classifier_keys, _compute_device(), _Timer(False))
        used = contraction(classifier_matrix)
        semidfl = contraction(semidfl_matrix)
        diag_emit(kind='mix', round=int(round_id),
                  mixing='semidfl' if classifier_matrix is semidfl_matrix else 'sgm',
                  gme=normalized_mixing_error(classifier_matrix, gamma),
                  sigma=used['sigma'], p=used['contraction_gap'],
                  gme_adaptive=normalized_mixing_error(semidfl_matrix, gamma),
                  sigma_adaptive=semidfl['sigma'], p_adaptive=semidfl['contraction_gap'])
    except Exception as exc:  # a diagnostic must never stop a run
        logger.log(INFO, f'DIAGMIX round={round_id + 1} skipped: {exc!r}')
