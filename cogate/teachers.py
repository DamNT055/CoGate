"""Neighbor models as teachers: who they are, and the distillation loss of the KD configuration.

A U-client admits a pseudo-label only if its labeled and mixed one-hop neighbors (the admission
teachers) vote for the same class (Section IV-B). The earlier configuration (--neighbor_kd) also
distills every one-hop neighbor on unlabeled images.
"""
import torch
import torch.nn.functional as F

EMBEDDING_PREFIX = 'embedding.'


def one_hop_neighbors(worker_id, adjacency):
    return [int(j) for j in torch.as_tensor(adjacency[worker_id]).nonzero(as_tuple=False).flatten().tolist()
            if int(j) != int(worker_id)]


def labeled_neighbors(worker_id, adjacency, l_client_ids, m_client_ids):
    """One-hop neighbors that hold labels (L and M), in the order of one_hop_neighbors."""
    labeled = set(int(i) for i in list(l_client_ids) + list(m_client_ids))
    return [j for j in one_hop_neighbors(worker_id, adjacency) if j in labeled]


def embedding_state_keys(state_dict_keys):
    """Keys of the classifier inside a client's state dict (the generator lives under 'dpm.')."""
    return tuple(key for key in state_dict_keys if key.startswith(EMBEDDING_PREFIX))


def kd_lambda_at(round_id, start_round, warmup_rounds, max_lambda):
    """Distillation weight: zero before start_round, then a linear ramp to max_lambda."""
    round_num = int(round_id) + 1
    if round_num < int(start_round):
        return 0.0
    ramp = min(1.0, float(round_num - int(start_round) + 1) / float(max(1, int(warmup_rounds))))
    return float(max_lambda) * ramp


def teacher_reliability(teacher_probs):
    """Per-sample reliability s_T * v_T of a teacher ensemble; teacher_probs is [M, N, C]."""
    consensus = teacher_probs.mean(dim=0)
    votes = (teacher_probs.argmax(dim=2) == consensus.argmax(dim=1).unsqueeze(0)).float().mean(dim=0)
    support = consensus.max(dim=1).values
    return (support * votes).clamp(0.0, 1.0)


def weighted_kd_loss(student_logits, teacher_logits, temperature, sample_weights):
    """T^2 * weighted mean of KL(teacher_T || student_T); also returns the raw mean KL."""
    temp = float(temperature)
    student_log_probs = F.log_softmax(student_logits / temp, dim=1)
    teacher_probs = F.softmax(teacher_logits / temp, dim=1)
    per_sample_kl = F.kl_div(student_log_probs, teacher_probs, reduction='none').sum(dim=1)
    weights = sample_weights.to(device=per_sample_kl.device, dtype=per_sample_kl.dtype).clamp(min=0.0)
    raw_kl = torch.sum(per_sample_kl * weights) / torch.clamp(weights.sum(), min=1e-8)
    return raw_kl * (temp ** 2), raw_kl
