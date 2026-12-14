"""Run one experiment: CoGate or SemiDFL on N simulated clients.

    python main.py --method cogate --task fashion --label_ratio 0.1 --non_iid_alpha 0.1 ...

The clients live in worker processes (SEMI_DFL_NUM_PROCESSES, default 2; the paper's runs used 1)
and exchange models through shared memory. Each round:
  1. every worker process trains its clients for one round and writes their models;
  2. the main process mixes the models of all clients (cogate/mixing.py), evaluates them and
     writes the post-mixing models back;
  3. every worker process reloads its clients' post-mixing models, steps the marginal gossip
     (CoGate) and draws, for each client, the neighbor that scores its second view.
Each client then sees exactly its neighbors' models, as in decentralized training.
"""
import logging
import math
import os
import sys
import time
import warnings
from logging import INFO
from logging.handlers import QueueHandler
from multiprocessing import shared_memory

import numpy as np
import torch
import torch.multiprocessing as processing

from config import *
import utils.util as u
from utils import checkpoint as ckpt
import cogate.mixing as mixing
from cogate.client import Client
from cogate.marginal import MarginalConsensus
from cogate.teachers import EMBEDDING_PREFIX, embedding_state_keys, labeled_neighbors, one_hop_neighbors

warnings.filterwarnings('ignore')
torch.multiprocessing.set_sharing_strategy('file_system')


# ---- logging and process control ----------------------------------------------------------
def logging_process(queue, folder, file_stem):
    """Writes the records of every process, so that log lines never interleave."""
    file_time, _ = u.get_logger(folder, file_stem)
    queue.put(file_time)
    while True:
        try:
            record = queue.get()
            if record is None:
                break
            logging.getLogger(record.name).handle(record)
        except Exception as e:
            print(e)


def raise_open_file_limit():
    """One shared memory block (one open file) per tensor and client: a ResNet-18 run needs more
    than the usual soft limit of 1024. No-op where `resource` does not exist (Windows)."""
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        want = hard if hard != resource.RLIM_INFINITY else 1048576
        if soft != resource.RLIM_INFINITY and soft < want:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
    except (ImportError, ValueError, OSError):
        pass


def end_processes(process_pool, logger_process, log_queue, worker_timeout=120, logger_timeout=60):
    """Join the workers, then stop the logger; terminate only what is still alive after that.

    A worker terminated while it writes to the log queue can leave the queue's lock held, and the
    logger would then never receive its stop sentinel. Returns True if the logger took every record.
    """
    for p in process_pool:
        p.join(timeout=worker_timeout)
    log_queue.put_nowait(None)
    logger_process.join(timeout=logger_timeout)
    flushed = not logger_process.is_alive()
    for p in list(process_pool) + [logger_process]:
        if p.is_alive():
            p.terminate()
    log_queue.cancel_join_thread()
    return flushed


def hard_exit(code):
    """Exit without the interpreter's joins of child processes and queue threads (see end_processes)."""
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def exit_on_error(exc_type, exc, tb):
    """An uncaught exception in the driver terminates the workers and the logger and exits with 1."""
    sys.__excepthook__(exc_type, exc, tb)
    try:
        for p in processing.active_children():
            p.terminate()
    finally:
        hard_exit(1)


def num_processes_from_env(default=2):
    raw = os.environ.get('SEMI_DFL_NUM_PROCESSES', '').strip()
    if raw == '':
        return default
    if not raw.isdigit() or int(raw) < 1:
        raise ValueError('SEMI_DFL_NUM_PROCESSES must be a positive integer')
    return int(raw)


# ---- shared memory: one block per (state entry, client) ----------------------------------
def create_shared_memory(network):
    blocks, names, shapes, dtypes = {}, {}, {}, {}
    for k, v in network.state_dict().items():
        array = v.cpu().numpy()
        for w in range(num_worker):
            name = f'{k}_{w}'
            sm = shared_memory.SharedMemory(create=True, size=array.nbytes)
            blocks[name], names[name], shapes[name], dtypes[name] = sm, sm.name, array.shape, array.dtype
    return blocks, (names, shapes, dtypes)


def close_shared_memory(blocks):
    for sm in blocks.values():
        try:
            sm.close()
            sm.unlink()
        except FileNotFoundError:
            pass


def write_state(blocks, shapes, dtypes, wid, state_dict):
    for k, v in state_dict.items():
        name = f'{k}_{wid}'
        target = u.sm_array(blocks[name], shapes[name], dtypes[name])
        if torch.is_tensor(v):
            torch.from_numpy(target).copy_(v.detach(), non_blocking=False)
        else:
            target[...] = v


def read_state(blocks, shapes, dtypes, wid, keys, device=None):
    state = {}
    for k in keys:
        name = f'{k}_{wid}'
        tensor = torch.from_numpy(u.sm_array(blocks[name], shapes[name], dtypes[name]))
        state[k] = tensor if device is None else tensor.to(device)
    return state


# ---- worker process -----------------------------------------------------------------------
def worker_process(process_id, worker_ids, init_params, shm_info, p2c, c2p, log_queue, device='cuda:0',
                   resume_round=0):
    """Train the clients worker_ids, one after the other, every round."""
    names, shapes, dtypes = shm_info
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    logger.addHandler(QueueHandler(log_queue))

    # Attach the blocks of these clients and of their neighbors only.
    needed = set(worker_ids)
    for wid in worker_ids:
        needed.update(int(j) for j in np.where(adjacency[wid])[0])
    blocks = {name: shared_memory.SharedMemory(name=names[name]) for name in names
              if name.rsplit('_', 1)[-1].isdigit() and int(name.rsplit('_', 1)[-1]) in needed}

    if stable_run:
        process_seed = u.derive_seed(seed, process_id)
        info = u.configure_runtime_seed(process_seed, deterministic=True)
        logger.log(INFO, f'Stable run process {process_id}: seed={process_seed}, '
                         f'deterministic_algorithms={info["deterministic_algorithms"]}')
        if info['error'] is not None:
            logger.log(INFO, f'Stable run process {process_id} deterministic fallback: {info["error"]}')

    clients = {}
    for wid in worker_ids:
        client = Client(device, model, task, wid, logger)
        client.load_state_dict(init_params)     # every client starts from the same weights
        client.set_train_data()
        if not keep_on_gpu:
            client.to('cpu')
        clients[wid] = client

    # Gossip of the pooled M/U class marginal (CoGate). It needs every M/U client in this process.
    gossip = None
    if method == 'cogate':
        members = [int(w) for w in list(m_client_ids) + list(u_client_ids)]
        missing = sorted(set(members) - set(int(w) for w in worker_ids))
        if missing:
            raise RuntimeError(f'the marginal gossip needs every M/U client in one process (missing {missing}); '
                               f'run with SEMI_DFL_NUM_PROCESSES=1')
        relays = [int(w) for w in l_client_ids] if marginal_relay else []
        gossip = MarginalConsensus(adjacency, members, relays=relays)
        logger.log(INFO, 'PRIORNET gossip nodes: members=%s relays=%s' % (gossip.members, gossip.relays))

    classifier_keys = embedding_state_keys(init_params.keys())

    def load_teachers(wids):
        return [{k[len(EMBEDDING_PREFIX):]: v for k, v in read_state(blocks, shapes, dtypes, t, classifier_keys,
                                                                       device).items()}
                for t in wids]

    def refresh(client, wid, neighbor_id):
        """Load the client's post-mixing model, the drawn neighbor's classifier and the teachers.
        Returns the seconds of the first load (for --cost_benchmark)."""
        start = time.perf_counter()
        client.cur_params = read_state(blocks, shapes, dtypes, wid, client.state_dict().keys(), device)
        client.adj_params = read_state(blocks, shapes, dtypes, neighbor_id, classifier_keys, device)
        seconds = time.perf_counter() - start
        if client.receives_teachers():
            admission = labeled_neighbors(wid, adjacency, l_client_ids, m_client_ids)
            if neighbor_kd:
                # KD distills every one-hop neighbor; the admission teachers are the L/M ones among them.
                hop = one_hop_neighbors(wid, adjacency)
                client.teacher_states = load_teachers(hop)
                client.admission_index = [hop.index(t) for t in admission]
            else:
                client.teacher_states = load_teachers(admission)
                client.admission_index = None
        return seconds

    p2c.get()       # start signal

    cnt = 0
    if resume_round > 0:
        # The driver refilled shared memory with the post-mixing models of the checkpoint round.
        state = ckpt.load(os.path.join(ckpt.round_dir(ckpt_dir, resume_round), ckpt.worker_file(process_id)))
        for wid in worker_ids:
            if not keep_on_gpu:
                clients[wid].to(device)
            ckpt.load_network_state(clients[wid], state['networks'][wid])
            if not keep_on_gpu:
                clients[wid].to('cpu')
        ckpt.load_marginal_state(gossip, state['marginal'])
        for wid in worker_ids:
            refresh(clients[wid], wid, state['adj_choice'][wid])
        ckpt.set_rng_state(state['rng'])
        cnt = int(resume_round)
        logger.log(INFO, f'Worker group {process_id} resumed after round {cnt}')

    while cnt < round_num:
        upload_sec = reload_sec = 0.0
        results = []
        for wid in worker_ids:
            client = clients[wid]
            if not keep_on_gpu:
                client.to(device)
            loss = client.run_round(cnt)
            if not keep_on_gpu:
                client.to('cpu')
            results.append((client.g_acc, loss))
            start = time.perf_counter()
            write_state(blocks, shapes, dtypes, wid, client.state_dict())
            upload_sec += time.perf_counter() - start
            logger.log(INFO, f'Worker {wid} done (Round {cnt + 1}).')
        c2p.put(results)
        proceed = p2c.get()      # the driver has mixed; {'ckpt': True} asks for a checkpoint

        if gossip is not None:
            estimates = gossip.step({w: clients[w].scan_marginal for w in gossip.members},
                                    {w: clients[w].marginal_count for w in gossip.members})
            if estimates is not None:
                for w, pi in estimates.items():
                    clients[w].pooled_marginal = pi
                pooled = gossip.pooled()
                # Total variation between each client's own marginal and the pool: ~0 near IID.
                tv = [0.5 * float((clients[w].scan_marginal.float() / clients[w].scan_marginal.float().sum()
                                   - pooled).abs().sum()) for w in gossip.members]
                logger.log(INFO, 'PRIORNET round=%d pooled_min=%.4f pooled_max=%.4f consensus_err=%.5f '
                                 'tv_mean=%.3f tv_max=%.3f'
                           % (cnt + 1, float(pooled.min()), float(pooled.max()),
                              max(float((pi - pooled).abs().max()) for pi in estimates.values()),
                              sum(tv) / len(tv), max(tv)))

        adj_choice = {}
        for wid in worker_ids:
            neighbors = np.where(adjacency[wid])[0]
            if len(neighbors) == 0:
                neighbor_id = wid
            elif stable_run:
                neighbor_id = u.choose_stable_neighbor(neighbors, wid)
            else:
                neighbor_id = np.random.choice(neighbors)
            adj_choice[wid] = int(neighbor_id)
            reload_sec += refresh(clients[wid], wid, neighbor_id)

        if cost_benchmark:
            logger.log(INFO, f'Worker group {process_id} shared-memory benchmark round={cnt + 1}: '
                             f'upload={upload_sec * 1000.0:.2f}ms, reload={reload_sec * 1000.0:.2f}ms')
            if str(device).startswith('cuda'):
                logger.log(INFO, f'Worker group {process_id} memory round={cnt + 1}: '
                                 f'peak_alloc={torch.cuda.max_memory_allocated(device) / 2 ** 20:.1f}MiB '
                                 f'peak_reserved={torch.cuda.max_memory_reserved(device) / 2 ** 20:.1f}MiB')

        if proceed.get('ckpt'):
            path = ckpt.round_dir(ckpt_dir, cnt + 1)
            os.makedirs(path, exist_ok=True)
            ckpt.atomic_save({'networks': {wid: ckpt.network_state(clients[wid]) for wid in worker_ids},
                              'marginal': ckpt.marginal_state(gossip), 'adj_choice': adj_choice,
                              'rng': ckpt.rng_state()},
                             os.path.join(path, ckpt.worker_file(process_id)))
            c2p.put('ckpt_done')
            if p2c.get() == 'stop':
                logger.log(INFO, f'Worker group {process_id} stopped after round {cnt + 1}')
                break
        cnt += 1

    for sm in blocks.values():
        sm.close()


# ---- main process -------------------------------------------------------------------------
def main():
    raise_open_file_limit()
    os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(str(x) for x in gpu_list)
    processing.set_start_method('spawn', force=True)
    test_device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    if stable_run:
        info = u.configure_runtime_seed(seed, deterministic=True)

    run_log_dir = os.path.join(log_dir, task)
    os.makedirs(run_log_dir, exist_ok=True)
    log_queue = processing.Queue(-1)
    logger_process = processing.Process(target=logging_process, args=(
        log_queue, run_log_dir, f'{method}_{label_ratio:.1f}_{non_iid_alpha}'))
    logger_process.daemon = True        # an early exit terminates it instead of waiting for it
    logger_process.start()
    sys.excepthook = exit_on_error
    log_queue.get()
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    logger.addHandler(QueueHandler(log_queue))

    logger.log(INFO, 'Config parameters:')
    for k, v in sorted(vars(args).items()):
        logger.log(INFO, f'{k}: {v}')
    if stable_run:
        logger.log(INFO, f'Stable run: base_seed={seed}, deterministic_algorithms={info["deterministic_algorithms"]}; '
                         f'each client takes its smallest neighbor id; generated samples are scored unaugmented.')
        if info['error'] is not None:
            logger.log(INFO, f'Stable run deterministic fallback: {info["error"]}')

    # The main process holds one evaluation model and the shared memory of every client.
    test_model = Client(device='cpu', model=model, task=task, logger=logger)
    state_keys = tuple(test_model.state_dict().keys())
    classifier_keys = embedding_state_keys(state_keys)
    test_model.set_test_data()
    blocks, (names, shapes, dtypes) = create_shared_memory(test_model)
    initial = test_model.state_dict()
    prev_models = [{k: initial[k] for k in classifier_keys} for _ in range(num_worker)]

    # Checkpoints (--ckpt_dir): resume from the newest complete one.
    use_ckpt = bool(ckpt_dir)
    start_round, resume_path, resume_state = 0, None, None
    if use_ckpt:
        os.makedirs(ckpt_dir, exist_ok=True)
        start_round, resume_path = ckpt.latest_complete(ckpt_dir)
        if resume_path is not None:
            ckpt.check_fingerprint(resume_path, sys.argv[1:])
            resume_state = ckpt.load(os.path.join(resume_path, ckpt.DRIVER_FILE))
            logger.log(INFO, f'RESUME from {resume_path}: {start_round} of {round_num} rounds done')
        logger.log(INFO, f'Checkpoints: {ckpt_dir} every {ckpt_every} rounds; stop file: {stop_file or "(none)"}')

    n_proc = min(num_processes_from_env(), num_worker)
    chunk = math.ceil(num_worker / n_proc)
    groups = [list(range(num_worker))[i:i + chunk] for i in range(0, num_worker, chunk)]
    if resume_path is not None:
        saved = ckpt.read_marker(resume_path).get('worker_groups')
        if saved is not None and saved != groups:
            raise SystemExit(f'checkpoint {resume_path} has worker groups {saved}, this run {groups} '
                             f'(set SEMI_DFL_NUM_PROCESSES as in the first segment)')
    print(f'Creating {len(groups)} process(es) for {num_worker} clients.')

    process_pool, p2c_links, c2p_links = [], [], []
    for i, group in enumerate(groups):
        n_gpu = torch.cuda.device_count()
        device = f'cuda:{i % n_gpu}' if n_gpu > 0 else 'cpu'
        logger.log(INFO, f'Process {i} (device {device}) handles clients {group}')
        p2c_links.append(processing.SimpleQueue())
        c2p_links.append(processing.SimpleQueue())
        process_pool.append(processing.Process(target=worker_process, args=(
            i, group, test_model.state_dict().copy(), (names, shapes, dtypes), p2c_links[i], c2p_links[i],
            log_queue, device, start_round)))
        time.sleep(0.1)
    for p in process_pool:
        p.start()

    test_model.device = test_device
    test_model.embedding.to(test_device)

    test_acc = [[] for _ in range(num_worker)]
    gen_acc = [[] for _ in range(num_worker)]
    avg_test_accs = []
    if resume_state is not None:
        for wid in range(num_worker):
            write_state(blocks, shapes, dtypes, wid, resume_state['models'][wid])
            prev_models[wid] = {k: resume_state['models'][wid][k] for k in classifier_keys}
        test_acc, gen_acc = resume_state['test_acc'], resume_state['gen_acc']
        avg_test_accs = resume_state['avg_test_accs']
        mixing.SGM_CACHE.update(resume_state['sgm_cache'])
        mixing.FDLA_CACHE.update(resume_state['fdla_cache'])

    for link in p2c_links:
        link.put('start')
    logger.log(INFO, '\nTraining Start!')
    iter_time = u.AverageMeter()
    if resume_state is not None:
        ckpt.set_rng_state(resume_state['rng'])
        resume_state = None

    stopped = False
    for round_idx in range(start_round, round_num):
        end = time.time()
        logger.log(INFO, f'Global round {round_idx + 1}......')
        load_sec = store_sec = 0.0
        models = [None] * num_worker
        losses = [0.0] * num_worker
        for pi, c2p in enumerate(c2p_links):
            for wid, (g_acc, loss) in zip(groups[pi], c2p.get()):
                losses[wid] = float(loss or 0.0)
                if g_acc is not None:
                    gen_acc[wid].append(g_acc)
                start = time.perf_counter()
                models[wid] = read_state(blocks, shapes, dtypes, wid, state_keys)
                load_sec += time.perf_counter() - start

        models = mixing.mix_models(logger, models, adjacency, round_idx, gen_acc, prev_models)

        # Evaluation: the 512-image batch for the curves, the full test set in the last ten test rounds.
        if (round_idx + 1) % test_round_interval == 0:
            for i, state in enumerate(models):
                test_model.load_state_dict(state.copy())
                if (round_idx + 1) >= (round_num - test_round_interval * 10):
                    acc = test_model.evaluate(round_idx, i)
                else:
                    acc = test_model.evaluate_batch(round_idx, i)
                test_acc[i].append(acc)
                logger.log(INFO, f'Worker round metrics: worker={i} group={role_of(i)} '
                                 f'loss={losses[i]:.6f} acc={float(acc):.6f}')
            avg_test_accs.append(np.mean([test_acc[i][-1] for i in range(num_worker)]))
            logger.log(INFO, f'Mean accuracy over clients: {avg_test_accs[-1]:.4f}')

        # Every post-mixing model is written before any worker continues.
        for wid in range(num_worker):
            start = time.perf_counter()
            write_state(blocks, shapes, dtypes, wid, models[wid].copy())
            store_sec += time.perf_counter() - start
            prev_models[wid] = {k: models[wid][k] for k in classifier_keys}

        # Checkpoint every ckpt_every rounds, and at once when the stop file appears.
        stop_now = use_ckpt and ckpt.stop_requested(stop_file)
        do_ckpt = use_ckpt and (round_idx + 1) < round_num and (stop_now or (round_idx + 1) % ckpt_every == 0)
        for p2c in p2c_links:
            p2c.put({'ckpt': do_ckpt})

        iter_time.update(time.time() - end)
        logger.log(INFO, f'Round: [{round_idx + 1}/{round_num}], Round time {iter_time.val:.3f} '
                         f'({iter_time.avg:.3f}) Remain {u.calc_remain_time(round_num, round_idx, iter_time)}')
        if cost_benchmark:
            logger.log(INFO, f'Server shared-memory benchmark round={round_idx + 1}: '
                             f'load={load_sec * 1000.0:.2f}ms, store={store_sec * 1000.0:.2f}ms')
            if torch.cuda.is_available():
                logger.log(INFO, f'Server memory round={round_idx + 1}: '
                                 f'peak_alloc={torch.cuda.max_memory_allocated(0) / 2 ** 20:.1f}MiB '
                                 f'peak_reserved={torch.cuda.max_memory_reserved(0) / 2 ** 20:.1f}MiB')

        if do_ckpt:
            # The workers save their clients first; the driver writes its part and the marker last.
            rnd = round_idx + 1
            path = ckpt.round_dir(ckpt_dir, rnd)
            os.makedirs(path, exist_ok=True)
            for c2p in c2p_links:
                ack = c2p.get()
                if ack != 'ckpt_done':
                    raise RuntimeError(f'checkpoint round {rnd}: unexpected worker message {ack!r}')
            ckpt.atomic_save({'models': models, 'test_acc': test_acc, 'gen_acc': gen_acc,
                              'avg_test_accs': avg_test_accs, 'sgm_cache': dict(mixing.SGM_CACHE),
                              'fdla_cache': dict(mixing.FDLA_CACHE), 'rng': ckpt.rng_state()},
                             os.path.join(path, ckpt.DRIVER_FILE))
            ckpt.mark_complete(path, ckpt.marker_meta(rnd, sys.argv[1:], {'worker_groups': groups}))
            ckpt.prune(ckpt_dir, rnd)
            logger.log(INFO, f'CHECKPOINT round={rnd} saved to {path}' + (' (stop requested)' if stop_now else ''))
            for p2c in p2c_links:
                p2c.put('stop' if stop_now else 'go')
            if stop_now:
                stopped = True
                break

    if stopped:
        logger.log(INFO, f'STOPPED after round {round_idx + 1} of {round_num} on {stop_file}; '
                         f'resume from {ckpt.round_dir(ckpt_dir, round_idx + 1)}')
        end_processes(process_pool, logger_process, log_queue)
        close_shared_memory(blocks)
        hard_exit(ckpt.EXIT_RESUMABLE)

    # The metric: each client's accuracy averaged over the last ten test rounds, then across clients.
    logger.log(INFO, '=================== Statistics ====================')
    final_accs = []
    for wid, accs in enumerate(test_acc):
        logger.log(INFO, f'Worker: {wid}')
        logger.log(INFO, accs)
        final_accs.append(accs[-10:])
    logger.log(INFO, 'The average accuracy of all clients for each round: ')
    logger.log(INFO, avg_test_accs)
    logger.log(INFO, 'The average accuracy of all agents in last 10 test rounds: ')
    logger.log(INFO, f'{np.mean(avg_test_accs[-10:]) * 100 if avg_test_accs else 0.0:.2f}%')
    final = np.array([x for x in final_accs if len(x) > 0])
    if final.size > 0 and final.ndim > 1:
        logger.log(INFO, f'{np.mean(np.mean(final, axis=1)) * 100:.2f}%')
        logger.log(INFO, 'The std accuracy of all agents in last 10 test rounds: ')
        logger.log(INFO, f'{np.std(np.mean(final, axis=1)) * 100:.2f}%')

    print('Terminating all processes...')
    logged = end_processes(process_pool, logger_process, log_queue)
    close_shared_memory(blocks)
    if use_ckpt:
        if logged:
            ckpt.clear(ckpt_dir)        # the run is complete; its log holds the result
        else:
            print(f'the logger did not take every record; checkpoints kept in {ckpt_dir}')
    hard_exit(0)


if __name__ == '__main__':
    main()
