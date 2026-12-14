"""One client: its classifier and generator, local training, pseudo-labeling and evaluation.

Each round (Algorithm 1 of the paper) a client
  1. loads its post-mixing model from the previous round,
  2. M/U-clients scan their unlabeled data and admit pseudo-labels (pseudo_label_loader; CGS for
     CoGate, SemiDFL's class-adaptive threshold for the baseline),
  3. samples its generator every few rounds and trains it for DIFFUSION_STEPS steps on labeled
     data and on admitted pseudo-labels (replay),
  4. takes K local SGD steps on a MixUp of labeled, pseudo-labeled and generated samples,
and then the driver (main.py) mixes the models of all clients.
"""
from logging import INFO

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
from torchvision import datasets
from torchvision.transforms import v2

from config import *
import utils.util as u
from cogate.admission import (EPS, client_bayes_divisor, generated_quality, prior_corrected, purification_stats,
                              replay_mask, select_pseudo_labels, semidfl_select, semidfl_target, teacher_votes,
                              two_view_target, view_agreement)
from cogate.data import DatasetLabeled, DatasetPL, DatasetUnlabeled, iter_loader, next_pseudo_batch
from cogate.diag import diag_emit
from cogate.diffusion import DPM, ContextUnet
from cogate.networks import ResNet18, cnn_forward, cnn_functional_forward, make_cnn, resnet_functional_forward
from cogate.teachers import EMBEDDING_PREFIX, kd_lambda_at, teacher_reliability, weighted_kd_loss

# Offsets that give every loader of a client its own seed under --stable_run.
LABELED_LOADER_SEED, UNLABELED_LOADER_SEED, PSEUDO_LOADER_SEED, TEST_LOADER_SEED = 101, 202, 303, 404


def log_loss(logger, worker_id, loss_value):
    logger.log(INFO, f'Worker train stats: worker={int(worker_id)} group={role_of(worker_id)} loss={float(loss_value):.6f}')


def log_accuracy(logger, worker_id, metric_name, accuracy):
    logger.log(INFO, f'Worker eval stats: worker={int(worker_id)} group={role_of(worker_id)} '
                     f'metric={metric_name} acc={float(accuracy):.6f}')


def mixup(inputs, targets, weights=None):
    """MixUp with lambda ~ Beta(0.5, 0.5) folded to [0.5, 1]; the sample weights are mixed too."""
    lam = np.random.beta(MIXUP_BETA, MIXUP_BETA)
    lam = max(lam, 1 - lam)
    idx = torch.randperm(inputs.size(0), device=inputs.device)
    mixed_input = lam * inputs + (1 - lam) * inputs[idx]
    mixed_target = lam * targets + (1 - lam) * targets[idx]
    if weights is None:
        return mixed_input, mixed_target, None
    weights = weights.to(device=targets.device, dtype=targets.dtype)
    return mixed_input, mixed_target, lam * weights + (1 - lam) * weights[idx]


def in_replay_window(iter_id):
    """Replay collects the admitted batches of the last REPLAY_LAST_K local steps."""
    return int(iter_id) >= max(0, epoch_iteration_num - REPLAY_LAST_K)


class Client(nn.Module):
    def __init__(self, device='cuda', model='cnn', task='mnist', worker_id=-1, logger=None):
        super().__init__()
        self.worker_id = worker_id
        self.logger = logger
        if task == 'cifar10':
            self.c, self.size = 3, 32
            self.mean, self.std = (0.4915, 0.4823, 0.4468), (0.2470, 0.2435, 0.2616)
        else:
            self.c, self.size = 1, 28
            self.mean, self.std = (0.5,), (0.5,)

        # The classifier is registered before the generator: the parameter order, and the order in
        # which the two consume the RNG at construction, follow from it.
        self.embedding = make_cnn() if model == 'cnn' else ResNet18(CLASSES)
        self.model = model
        self.task = task
        self.dpm = DPM(nn_model=ContextUnet(self.c, 128, n_classes=CLASSES, task=task), betas=(1e-4, 0.02),
                       n_T=1000, device=device, drop_prob=0.15, n_once=SAMPLES_PER_CALL // CLASSES)
        self.dpm.to(device)
        self.dpm_optim = torch.optim.Adam(self.dpm.parameters(), lr=dlr)
        self.optimizer = torch.optim.SGD(self.embedding.parameters(), lr=lr, momentum=0.9)
        self.scaler = None                  # AMP scaler of the generator, created at its first step
        self.dloss_ema = None               # generator loss EMA, for the log
        self.device = device
        self.to(device)

        self.labeled_loader = None
        self.unlabeled_loader = None
        self.train_transform = None
        self.test_loader = None
        self.test_samples, self.test_labels, self.test_transform = None, None, None
        self.size_testingset = 0
        self.g_samples, self.g_labels = None, None              # generated training samples
        self.g_test_samples, self.g_test_labels = None, None    # generated samples that score the generator
        self.g_acc = None                                       # classifier accuracy on them
        self.r_samples, self.p_labels = [], []                  # generator replay of admitted pseudo-labels
        self.cur_params = None          # this client's post-mixing model
        self.adj_params = None          # classifier of the neighbor drawn this round (second view)
        self.teacher_states = []        # neighbor classifiers (admission teachers, and KD teachers)
        self.admission_index = None     # positions of the admission teachers in teacher_states (None: all)
        self.tau_ema = None             # threshold tau_i
        self.scan_marginal = None       # pi_i
        self.marginal_count = 0         # n_i, the weight of pi_i in the pooled marginal
        self.pooled_marginal = None     # pi_bar, set by the driver's gossip
        self.sigma_old, self.sigma_new = None, None             # SemiDFL's class counts
        self.history_loss, self.history_acc = [], []

    # ---- helpers -------------------------------------------------------------------------
    def make_loader_generator(self, offset, round_id=0):
        if not stable_run:
            return None
        generator = torch.Generator()
        generator.manual_seed(u.derive_seed(seed, max(self.worker_id, 0), offset, round_id))
        return generator

    def _store(self, tensor):
        tensor = tensor.detach()
        return tensor if keep_on_gpu else tensor.to('cpu')

    def forward(self, x):
        return cnn_forward(self.embedding, x) if self.model == 'cnn' else self.embedding(x)

    def forward_with(self, state, x):
        """The classifier under another client's parameters."""
        if self.model == 'cnn':
            return cnn_functional_forward(self.embedding, state, x)
        return resnet_functional_forward(self.embedding, state, x)

    def receives_teachers(self):
        return method == 'cogate' and (self.worker_id in u_client_ids
                                       or (neighbor_kd and self.worker_id in m_client_ids))

    def admission_teachers(self):
        if self.admission_index is None:
            return self.teacher_states
        return [self.teacher_states[k] for k in self.admission_index]

    def generated_weight(self):
        """Loss weight of generated samples: 1 for SemiDFL, the generator's quality for CoGate."""
        return generated_quality(self.g_acc) if method == 'cogate' else 1.0

    def weighted_loss(self, inputs, targets, weights):
        """Soft-label cross-entropy; weighted sums are normalized by the batch size."""
        per_sample = -torch.sum(F.log_softmax(self.forward(inputs), dim=1) * targets, dim=1)
        if weights is None:
            return per_sample.mean()
        weights = weights.to(device=per_sample.device, dtype=per_sample.dtype).clamp(min=0.0)
        return torch.sum(per_sample * weights) / float(max(1, local_batch_size))

    def sgd_step(self, loss):
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.embedding.parameters(), 1.0)
        self.optimizer.step()

    def kd_loss(self, x, round_id):
        """Neighbor distillation (--neighbor_kd) on unlabeled images, weighted by s_T * v_T."""
        weight = kd_lambda_at(round_id, kd_start_round, kd_warmup_rounds, kd_lambda)
        if weight <= 0.0 or x is None or len(self.teacher_states) < 1:
            return None
        with torch.no_grad():
            teacher_logits = torch.stack([self.forward_with(t, x) for t in self.teacher_states], dim=0)
            reliability = teacher_reliability(torch.softmax(teacher_logits, dim=2))
            mean_teacher_logits = teacher_logits.mean(dim=0)
        if float(reliability.sum()) <= EPS:
            return None
        loss, _ = weighted_kd_loss(self.forward(x), mean_teacher_logits, KD_TEMPERATURE, reliability)
        return loss * float(weight)

    def log_round(self, loss, kd_values):
        loss_value = float(loss.item())
        self.history_loss.append(loss_value)
        log_loss(self.logger, self.worker_id, loss_value)
        if neighbor_kd and self.worker_id in m_client_ids + u_client_ids:
            kd_mean = float(torch.stack(kd_values).mean().item()) if kd_values else 0.0
            self.logger.log(INFO, f'KD worker {self.worker_id}: kd_loss={kd_mean:.6f}')
        return loss_value

    # ---- one round -----------------------------------------------------------------------
    def run_round(self, round_id):
        try:
            if self.worker_id in l_client_ids:
                loss = self.train_labeled(round_id)
            elif self.worker_id in m_client_ids:
                loss = self.train_mixed(round_id)
            else:
                loss = self.train_unlabeled(round_id)
            if self.g_samples is not None and self.g_labels is not None:
                self.evaluate_generated()
            return loss
        finally:
            if self.receives_teachers():
                self.teacher_states, self.admission_index = [], None   # reloaded every round

    def maybe_sample(self, round_id):
        if (round_id + 1) >= sample_start_round and (round_id + 1) % sample_round_interval == 0:
            self.g_samples, self.g_labels = self.generate(1000)
            self.g_test_samples, self.g_test_labels = self.generate(100)

    @torch.no_grad()
    def generate(self, n):
        return self.dpm.sample_loop(n, (self.c, self.size, self.size), n_once=SAMPLES_PER_CALL)

    def train_generator(self, labeled_loader):
        """DIFFUSION_STEPS steps of the generator on labeled images and on replayed pseudo-labels.
        L-clients use labels only, U-clients replay only, M-clients both (labels alone if replay is
        empty). A U-client with an empty replay buffer skips the round."""
        device, logger = self.device, self.logger
        if self.scaler is None:
            self.scaler = torch.cuda.amp.GradScaler()
        has_labels = self.worker_id in l_client_ids + m_client_ids
        if has_labels:
            labeled_iter = iter(labeled_loader)
        has_replay = False
        if self.worker_id in m_client_ids + u_client_ids:
            if len(self.r_samples) > 0 and len(self.p_labels) > 0:
                replay_x, replay_y = torch.cat(self.r_samples), torch.cat(self.p_labels)
                has_replay = True
            elif self.worker_id in u_client_ids:
                logger.log(INFO, f'diffusion skipped: {self.worker_id}: no pseudo-labeled replay samples')
                return
            else:
                logger.log(INFO, f'diffusion on real labels only: {self.worker_id}: no pseudo-labeled replay samples')

        for _ in range(DIFFUSION_STEPS):
            if has_labels:
                try:
                    samples, labels, _ = next(labeled_iter)
                except StopIteration:
                    labeled_iter = iter(labeled_loader)
                    samples, labels, _ = next(labeled_iter)
            if self.worker_id in l_client_ids or not has_replay:
                x, c = samples.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            else:
                rand_idx = torch.randperm(len(replay_x))[:local_batch_size]
                if replay_x.is_cuda:
                    rand_idx = rand_idx.to(replay_x.device)
                r_x = replay_x[rand_idx].to(device, non_blocking=True)
                r_y = replay_y[rand_idx].to(device, non_blocking=True)
                if self.worker_id in m_client_ids:
                    x = torch.cat([samples.to(device, non_blocking=True), r_x])
                    c = torch.cat([labels.to(device, non_blocking=True), r_y])
                else:
                    x, c = r_x, r_y

            self.dpm_optim.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                loss = self.dpm.calc_loss(x, c)
            self.scaler.scale(loss).backward()
            detached = loss.detach()
            if self.dloss_ema is None:
                self.dloss_ema = detached.clone()
            else:
                self.dloss_ema.mul_(0.95).add_(detached, alpha=0.05)
            self.scaler.unscale_(self.dpm_optim)
            torch.nn.utils.clip_grad_norm_(self.dpm.parameters(), 1.0)
            self.scaler.step(self.dpm_optim)
            self.scaler.update()
        self.dpm_optim.zero_grad(set_to_none=True)
        logger.log(INFO, f'diffusion loss: {self.worker_id}: {float(self.dloss_ema.item()):.4f}')

    def _generated_batch(self, rand_idx, iter_id, to_source_device=True):
        idx = rand_idx[iter_id * local_batch_size:(iter_id + 1) * local_batch_size]
        if to_source_device:
            idx = idx.to(self.g_samples.device)
        return self.g_samples[idx].to(self.device), self.g_labels[idx].to(self.device)

    def _pseudo_batch(self, pl_iter, pl_loader):
        pl_iter, u_x, u_t, u_w, u_flags = next_pseudo_batch(pl_iter, pl_loader)
        u_x = u_x.to(self.device, non_blocking=True)
        u_t = u_t.to(self.device)
        if u_w is None:
            u_w = torch.ones(u_t.size(0), device=self.device, dtype=u_t.dtype)
        else:
            u_w = u_w.to(device=self.device, dtype=u_t.dtype)
        if u_flags is not None:
            u_flags = u_flags.to(device=self.device, dtype=torch.bool)
        return pl_iter, u_x, u_t, u_w, u_flags

    def _collect_replay(self, u_x, u_t, u_flags):
        if u_flags is not None:
            u_x, u_t = u_x[u_flags], u_t[u_flags]
        if len(u_x) > 0:
            self.r_samples.append(self._store(u_x))
            self.p_labels.append(self._store(u_t))

    def train_labeled(self, round_id):
        """L-client: labeled and generated samples."""
        if round_id != 0:
            self.load_state_dict(self.cur_params)
        device = self.device
        l_iter = iter(self.labeled_loader)
        gen_weight = self.generated_weight()
        for _ in range(LOCAL_EPOCHS):
            self.maybe_sample(round_id)
            if round_id != 0:
                self.train_generator(self.labeled_loader)
            if self.g_samples is not None:
                rand_idx = torch.randperm(len(self.g_samples))
                if self.g_samples.is_cuda:
                    rand_idx = rand_idx.to(self.g_samples.device)
            for iter_id in range(epoch_iteration_num):
                l_iter, x, y, _ = iter_loader(l_iter, self.labeled_loader, iter_id)
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                if self.g_samples is not None:
                    g_x, g_y = self._generated_batch(rand_idx, iter_id)
                    weights = torch.cat([torch.ones(y.size(0), device=device, dtype=y.dtype),
                                         torch.ones(g_y.size(0), device=device, dtype=y.dtype) * gen_weight])
                    batch = mixup(torch.cat([x, g_x]), torch.cat([y, g_y]), weights)
                else:
                    batch = mixup(x, y)
                loss = self.weighted_loss(*batch)
                self.sgd_step(loss)
        return self.log_round(loss, [])

    def train_mixed(self, round_id):
        """M-client: labeled, pseudo-labeled and generated samples."""
        if method == 'semidfl':
            self.sigma_old, self.sigma_new = self.sigma_new, {i: 0 for i in range(-1, CLASSES)}
        if round_id != 0:
            self.load_state_dict(self.cur_params)
        device = self.device
        l_iter = iter(self.labeled_loader)
        # Creating a loader iterator draws its base seed from the RNG, so this one is created even
        # when it is not used.
        ul_iter = iter(self.unlabeled_loader) if self.unlabeled_loader else None
        pl_loader = self.pseudo_label_loader(round_id)
        pl_iter = iter(pl_loader) if pl_loader is not None else None
        gen_weight = self.generated_weight()
        kd_values = []
        for _ in range(LOCAL_EPOCHS):
            self.maybe_sample(round_id)
            if round_id != 0:
                self.train_generator(self.labeled_loader)
            if self.g_samples is not None:
                rand_idx = torch.randperm(len(self.g_samples))
                if self.g_samples.is_cuda:
                    rand_idx = rand_idx.to(self.g_samples.device)
            self.r_samples, self.p_labels = [], []
            for iter_id in range(epoch_iteration_num):
                l_iter, x, y, _ = iter_loader(l_iter, self.labeled_loader, iter_id)
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                if pl_iter is None:
                    # Nothing admitted this round: labeled and generated samples only.
                    g_x = g_y = None
                    if self.g_samples is not None:
                        g_x, g_y = self._generated_batch(rand_idx, iter_id, to_source_device=False)
                    if g_x is not None and len(g_x) > 0:
                        weights = torch.cat([torch.ones(y.size(0), device=device, dtype=y.dtype),
                                             torch.ones(g_y.size(0), device=device, dtype=y.dtype) * gen_weight])
                        batch = mixup(torch.cat([x, g_x]), torch.cat([y, g_y]), weights)
                    else:
                        batch = (x, y, None)
                else:
                    pl_iter, u_x, u_t, u_w, u_flags = self._pseudo_batch(pl_iter, pl_loader)
                    inputs, targets = [x, u_x], [y, u_t]
                    weights = [torch.ones(x.size(0), device=device, dtype=u_t.dtype), u_w]
                    if self.g_samples is not None:
                        g_x, g_y = self._generated_batch(rand_idx, iter_id)
                        inputs.append(g_x)
                        targets.append(g_y)
                        weights.append(torch.ones(g_y.size(0), device=device, dtype=u_t.dtype) * gen_weight)
                    batch = mixup(torch.cat(inputs), torch.cat(targets), torch.cat(weights))
                    if in_replay_window(iter_id):
                        self._collect_replay(u_x, u_t, u_flags)
                loss = self.weighted_loss(*batch)
                if neighbor_kd and ul_iter is not None:
                    ul_iter, kd_views, _, _ = iter_loader(ul_iter, self.unlabeled_loader, iter_id)
                    kd = self.kd_loss(kd_views[0].to(device), round_id)
                    if kd is not None:
                        loss = loss + kd
                        kd_values.append(kd.detach())
                self.sgd_step(loss)
        return self.log_round(loss, kd_values)

    def train_unlabeled(self, round_id):
        """U-client: pseudo-labeled and generated samples (generated only if nothing is admitted)."""
        if method == 'semidfl':
            self.sigma_old, self.sigma_new = self.sigma_new, {i: 0 for i in range(-1, CLASSES)}
        if round_id != 0:
            self.load_state_dict(self.cur_params)
        device = self.device
        ul_iter = iter(self.unlabeled_loader) if self.unlabeled_loader else None
        pl_loader = self.pseudo_label_loader(round_id)
        pl_iter = iter(pl_loader) if pl_loader is not None else None
        gen_weight = self.generated_weight()
        kd_values = []
        loss = torch.tensor(0.0, device=device)
        for _ in range(LOCAL_EPOCHS):
            self.maybe_sample(round_id)
            if round_id != 0:
                self.train_generator(None)
            self.r_samples, self.p_labels = [], []
            if self.g_samples is not None:
                rand_idx = torch.randperm(len(self.g_samples), device=device)
            for iter_id in range(epoch_iteration_num):
                kd_x = None
                if neighbor_kd:
                    ul_iter, kd_views, _, _ = iter_loader(ul_iter, self.unlabeled_loader, iter_id)
                    kd_x = kd_views[0].to(device)
                if pl_iter is None:
                    if self.g_samples is None:
                        continue
                    g_x, g_y = self._generated_batch(rand_idx, iter_id)
                    if len(g_x) == 0:
                        continue
                    batch = mixup(g_x, g_y, torch.ones(g_y.size(0), device=device, dtype=g_y.dtype) * gen_weight)
                else:
                    pl_iter, u_x, u_t, u_w, u_flags = self._pseudo_batch(pl_iter, pl_loader)
                    if in_replay_window(iter_id):
                        self._collect_replay(u_x, u_t, u_flags)
                    inputs, targets, weights = u_x, u_t, u_w
                    if self.g_samples is not None:
                        g_x, g_y = self._generated_batch(rand_idx, iter_id)
                        inputs, targets = torch.cat([inputs, g_x]), torch.cat([targets, g_y])
                        weights = torch.cat([weights, torch.ones(g_y.size(0), device=device, dtype=u_t.dtype)
                                             * gen_weight])
                    batch = mixup(inputs, targets, weights)
                loss = self.weighted_loss(*batch)
                kd = self.kd_loss(kd_x, round_id)
                if kd is not None:
                    loss = loss + kd
                    kd_values.append(kd.detach())
                self.sgd_step(loss)
        return self.log_round(loss, kd_values)

    # ---- pseudo-labels -------------------------------------------------------------------
    @torch.no_grad()
    def pseudo_label_loader(self, round_id):
        """Scan the unlabeled data, admit pseudo-labels and return a loader over them (None if
        fewer than one batch is admitted).

        The second view is scored by the neighbor drawn this round (by the client's own model in
        round 0). CoGate divides the two-view target by the client-Bayes divisor of the previous
        scan's marginal, admits with select_pseudo_labels and updates tau_i and pi_i; SemiDFL
        sharpens the target and applies its class-adaptive threshold.
        """
        device, logger = self.device, self.logger
        cogate = method == 'cogate'
        is_u = self.worker_id in u_client_ids
        if round_id != 0:
            neighbor = {k[len(EMBEDDING_PREFIX):]: v for k, v in self.adj_params.items()}
        if cogate:
            if debias_marginal == 'bayes':
                divisor = client_bayes_divisor(self.scan_marginal, self.pooled_marginal)
            else:
                divisor = self.pooled_marginal
            marginal_sum, marginal_count = torch.zeros(CLASSES), 0
        else:
            counts = {i: 0 for i in range(-1, CLASSES)}
        teachers = self.admission_teachers() if is_u else []
        teacher_count = len(teachers)

        indexes, hidden_labels, targets = [], [], []
        agreement, same_class, view_conf, selected_conf = [], [], [], []
        consensus, support, vote_share, votes = [], [], [], []
        for views, labels_u, index_u in self.unlabeled_loader:
            x_loc = views[0].to(device)
            p_loc = torch.softmax(self.forward(x_loc), dim=-1)
            x_ref = views[-1].to(device)
            if round_id != 0:
                p_ref = torch.softmax(self.forward_with(neighbor, x_ref), dim=-1)
            else:
                p_ref = torch.softmax(self.forward(x_ref), dim=-1)
            if cogate:
                target = two_view_target(p_loc, p_ref).detach().cpu()
                marginal_sum += target.sum(dim=0)
                marginal_count += int(target.size(0))
                target = prior_corrected(target, divisor)
                agreement.append(view_agreement(p_loc, p_ref).detach().cpu())
                same_class.append((p_loc.argmax(dim=1) == p_ref.argmax(dim=1)).detach().cpu())
                view_conf.append(torch.minimum(p_loc.max(dim=1)[0], p_ref.max(dim=1)[0]).detach().cpu())
                if redundancy_probe:
                    y_hat = target.argmax(dim=1).to(p_loc.device).unsqueeze(1)
                    selected_conf.append(torch.minimum(p_loc.gather(1, y_hat),
                                                       p_ref.gather(1, y_hat)).squeeze(1).detach().cpu())
                if is_u and teacher_count > 0:
                    probs = [torch.softmax(self.forward_with(t, x_loc), dim=1) for t in teachers]
                    t_cons, t_support, t_share, t_votes = teacher_votes(probs, target.argmax(dim=1))
                    consensus.append(t_cons.detach().cpu())
                    support.append(t_support.detach().cpu())
                    vote_share.append(t_share.detach().cpu())
                    votes.append(t_votes.detach().cpu())
            else:
                target = semidfl_target(p_loc, p_ref).detach().cpu()
                above = torch.where(target.max(dim=1)[0] > SEMIDFL_THRESHOLD)[0].cpu()
                counts[-1] += len(index_u) - len(above)
                for i in above:
                    counts[target[i].argmax().tolist()] += 1
            indexes.append(index_u)
            hidden_labels.append(labels_u)
            targets.append(target)

        indexes, hidden_labels, targets = torch.cat(indexes), torch.cat(hidden_labels), torch.cat(targets)
        pred_classes = targets.argmax(dim=1)
        weights = flags = None
        if cogate:
            if marginal_count > 0:
                round_marginal = marginal_sum / float(marginal_count)
                self.marginal_count = marginal_count
                if self.scan_marginal is None:
                    self.scan_marginal = round_marginal
                else:
                    self.scan_marginal = EMA_MOMENTUM * self.scan_marginal + (1.0 - EMA_MOMENTUM) * round_marginal
            teacher_info = None
            if len(consensus) > 0:
                teacher_info = (torch.cat(consensus), torch.cat(support), torch.cat(vote_share))
            selection = select_pseudo_labels(
                targets, self.tau_ema, torch.cat(agreement), torch.cat(same_class), torch.cat(view_conf),
                self.scan_marginal, teachers=teacher_info, require_teacher=is_u and teacher_gate,
                vote_min=teacher_vote_min, selected_view_conf=torch.cat(selected_conf) if selected_conf else None)
            admitted, weights = selection['admitted'], selection['weights']
            if selection['probe'] is not None:
                p = selection['probe']
                logger.log(INFO, 'PLPROBE round=%s worker=%d group=%s n=%d admitted=%d tau=%.4f '
                                 'b_marginal=%d min_binds=%d min_flips=%d perclass_flips=%d '
                                 'merge_diff=%d merge_diff_half=%d n_half=%d floor_bound=%d starved=%d '
                                 'd_mean=%.4f d_min=%.4f'
                           % (str(round_id), int(self.worker_id), role_of(self.worker_id), p['n'], p['admitted'],
                              p['tau'], p['b_marginal'], p['min_binds'], p['min_flips'], p['perclass_flips'],
                              p['merge_diff'], p['merge_diff_half'], p['n_half'], p['floor_bound'],
                              p['starved'], p['d_mean'], p['d_min']))
            mean_conf = float(selection['current_mean'])
            if self.tau_ema is None:
                self.tau_ema = mean_conf
            else:
                self.tau_ema = EMA_MOMENTUM * float(self.tau_ema) + (1.0 - EMA_MOMENTUM) * mean_conf
            flags = replay_mask(targets[admitted], weights)
            mean_weight = float(weights.mean().item()) if len(weights) > 0 else 0.0
            replay_ready = int(flags.sum().item()) if len(flags) > 0 else 0
            logger.log(INFO, f'CGS stats worker {self.worker_id}: selected={len(admitted)}, '
                             f'teacher_count={teacher_count}, tau={selection["tau"]:.4f}, '
                             f'conf_ema={self.tau_ema:.4f}, mean_weight={mean_weight:.4f}, '
                             f'replay_ready={replay_ready}')
        else:
            self.sigma_new = {k: v for k, v in counts.items() if k != -1}
            admitted = semidfl_select(targets, counts, self.sigma_old, round_id)

        if len(admitted) > 0:
            pl_acc = float(torch.sum(hidden_labels[admitted].argmax(dim=1) == pred_classes[admitted]) / len(admitted))
        else:
            pl_acc = 0.0
        logger.log(INFO, f'Pseudo-label accuracy worker {self.worker_id}: {pl_acc:.6f}')
        if kappa_probe and len(votes) > 0:
            admitted_mask = torch.zeros(len(targets), dtype=torch.bool)
            admitted_mask[admitted] = True
            ks = purification_stats(teacher_preds=torch.cat(votes, dim=1), true_classes=hidden_labels.argmax(dim=1),
                                    consensus=torch.cat(consensus),
                                    unanimous=torch.cat(vote_share) >= 1.0 - EPS,
                                    admitted=admitted_mask, num_classes=CLASSES)
            logger.log(INFO, 'PLKAPPA round=%s worker=%d M=%d n=%d classes=%d kappa=%.3f B=%.4f '
                             'bound=%.4f err_uni=%.4f err_adm=%.4f zeta=%.4f bound_uni=%.4f bound_adm=%.4f'
                       % (str(round_id), int(self.worker_id), ks['M'], ks['n'], ks['classes'], ks['kappa'],
                          ks['B'], ks['bound'], ks['err_uni'], ks['err_adm'], ks['zeta'], ks['bound_uni'],
                          ks['bound_adm']))
        if diag_jsonl and self.worker_id in m_client_ids + u_client_ids:
            diag_emit(kind='pl', round=int(round_id), worker=int(self.worker_id), group=role_of(self.worker_id),
                      scanned=int(len(targets)), teacher_count=int(teacher_count), admitted=int(len(admitted)),
                      pl_acc=pl_acc,
                      pi_hat=self.scan_marginal.detach().cpu().tolist() if self.scan_marginal is not None else None)

        if len(admitted) < local_batch_size:
            return None
        idx = indexes[admitted]
        dataset = DatasetPL(self.unlabeled_loader.dataset.samples[idx], targets[admitted], idx,
                            self.train_transform, CLASSES, sample_weights=weights, replay_flags=flags)
        return data.DataLoader(dataset, batch_size=local_batch_size, shuffle=True, num_workers=0, pin_memory=True,
                               drop_last=True, generator=self.make_loader_generator(PSEUDO_LOADER_SEED, round_id + 1),
                               worker_init_fn=u.seed_worker if stable_run else None)

    # ---- evaluation ----------------------------------------------------------------------
    @torch.no_grad()
    def evaluate_batch(self, round_idx, worker_id):
        """Accuracy on the first 512 test images (the training curves before the final window)."""
        batch_size = 512
        samples = self.test_transform((self.test_samples[:batch_size] / 255.0).float()).to(self.device)
        labels = self.test_labels[:batch_size].to(self.device)
        output = torch.argmax(self.forward(samples), axis=-1)
        num_correct = len(torch.where(output == labels)[0])
        acc = num_correct / batch_size
        self.logger.log(INFO, f'ACC on one test batch: {num_correct} / {batch_size} = {acc * 100:.3f}%')
        log_accuracy(self.logger, worker_id, 'test_batch', acc)
        if diag_jsonl:
            recall = []
            for c in range(CLASSES):
                mask = labels == c
                n = int(mask.sum())
                recall.append(float((output[mask] == c).sum()) / n if n > 0 else None)
            diag_emit(kind='eval', round=int(round_idx), worker=int(worker_id), acc=float(acc), recall=recall)
        self.history_acc.append(acc)
        return acc

    @torch.no_grad()
    def evaluate(self, round_idx, worker_id):
        """Accuracy on the full test set (the reported metric)."""
        num_correct = 0
        class_correct = torch.zeros(CLASSES, dtype=torch.long)
        class_count = torch.zeros(CLASSES, dtype=torch.long)
        for samples, labels, _ in self.test_loader:
            samples, labels = samples.to(self.device), labels.to(self.device)
            output = torch.argmax(self.forward(samples), axis=-1)
            num_correct += len(torch.where(output == labels)[0])
            if diag_jsonl:
                labels_cpu = labels.detach().cpu()
                class_count += torch.bincount(labels_cpu, minlength=CLASSES)
                class_correct += torch.bincount(labels_cpu[output.detach().cpu() == labels_cpu], minlength=CLASSES)
        acc = num_correct / self.size_testingset
        self.logger.log(INFO, f'ACC on test set: {num_correct} / {self.size_testingset} = {acc * 100:.3f}%')
        log_accuracy(self.logger, worker_id, 'test_full', acc)
        if diag_jsonl:
            diag_emit(kind='eval_full', round=int(round_idx), worker=int(worker_id), acc=float(acc),
                      recall=[float(class_correct[c]) / int(class_count[c]) if int(class_count[c]) > 0 else None
                              for c in range(CLASSES)])
        self.history_acc.append(acc)
        return acc

    @torch.no_grad()
    def evaluate_generated(self):
        """Accuracy on 100 generated samples: SemiDFL's mixing weight and CoGate's generated-sample weight."""
        length = len(self.g_test_samples)
        batch_size = 512
        num_correct = 0
        transform = None if stable_run else v2.Compose([v2.RandomHorizontalFlip(0.5),
                                                        v2.RandomCrop(self.size, padding=PAD_SIZE)])
        for i in range(length // batch_size + 1):
            samples = self.g_test_samples[i * batch_size:(i + 1) * batch_size]
            labels = self.g_test_labels[i * batch_size:(i + 1) * batch_size]
            if transform is not None:
                samples = transform(samples)
            samples, labels = samples.to(self.device), labels.to(self.device)
            output = torch.argmax(self.forward(samples), axis=-1)
            num_correct += len(torch.where(output == labels.argmax(axis=-1))[0])
        self.g_acc = num_correct / length
        self.logger.log(INFO, f'Worker {self.worker_id}: ACC on generated samples: '
                              f'{num_correct} / {length} = {self.g_acc * 100:.3f}%')
        log_accuracy(self.logger, self.worker_id, 'generated', self.g_acc)
        return self.g_acc

    # ---- data ----------------------------------------------------------------------------
    def _raw_data(self, train):
        root = f'./samples/{self.task}'
        if self.task == 'mnist':
            ds = datasets.MNIST(root, train=train, download=True)
        elif self.task == 'fashion':
            ds = datasets.FashionMNIST(root, train=train, download=True)
        else:
            ds = datasets.CIFAR10(root, train=train, download=True)
            images = torch.from_numpy(ds.data.transpose(0, 3, 1, 2).reshape(-1, self.c, self.size, self.size))
            return images, torch.tensor(ds.targets)
        return ds.data.reshape(-1, self.c, self.size, self.size), ds.targets

    def set_train_data(self):
        """Load this client's labeled and unlabeled partition (DFLSemi_data/dataset_<task>/<topology>)."""
        logger = self.logger
        self.train_transform = v2.Compose([v2.RandomHorizontalFlip(0.5), v2.RandomCrop(self.size, padding=PAD_SIZE),
                                           v2.Normalize(self.mean, self.std)])
        images, labels = self._raw_data(train=True)
        prefix = (f'./DFLSemi_data/dataset_{self.task}/{topology:02d}/'
                  f'client_{self.worker_id:02d}_{label_ratio:.1f}_{non_iid_alpha:.2f}')

        def read(split):
            return pd.read_csv(f'{prefix}_{split}.csv', header=None).squeeze()

        def loader(dataset, split, seed_offset):
            drop_last = len(dataset) >= local_batch_size
            if not drop_last:
                logger.log(INFO, f'Worker {self.worker_id} has only {len(dataset)} {split} samples; '
                                 f'disabling drop_last for batch size {local_batch_size}.')
            return data.DataLoader(dataset, batch_size=local_batch_size, shuffle=True, num_workers=loader_worker,
                                   drop_last=drop_last, persistent_workers=loader_worker > 0,
                                   pin_memory=torch.cuda.is_available(),
                                   generator=self.make_loader_generator(seed_offset),
                                   worker_init_fn=u.seed_worker if stable_run else None)

        if self.worker_id in l_client_ids + m_client_ids:
            idx = read('labeled')
            self.labeled_loader = loader(DatasetLabeled(images[idx], labels[idx], self.train_transform, True, CLASSES),
                                         'labeled', LABELED_LOADER_SEED)
            logger.log(INFO, f'{self.worker_id}, length of labeled data loader, {len(self.labeled_loader)}')
        if self.worker_id in m_client_ids + u_client_ids:
            idx = read('unlabeled')
            self.unlabeled_loader = loader(DatasetUnlabeled(images[idx], labels[idx], self.train_transform, CLASSES),
                                           'unlabeled', UNLABELED_LOADER_SEED)
            logger.log(INFO, f'{self.worker_id}, length of unlabeled data loader, {len(self.unlabeled_loader)}')

    def set_test_data(self):
        self.test_samples, self.test_labels = self._raw_data(train=False)
        self.test_transform = v2.Normalize(self.mean, self.std)
        dataset = DatasetLabeled(self.test_samples, self.test_labels, self.test_transform, False, CLASSES)
        self.test_loader = data.DataLoader(dataset, batch_size=500, shuffle=False, num_workers=loader_worker,
                                           persistent_workers=loader_worker > 0, pin_memory=torch.cuda.is_available(),
                                           generator=self.make_loader_generator(TEST_LOADER_SEED),
                                           worker_init_fn=u.seed_worker if stable_run else None)
        self.size_testingset = len(self.test_samples)
