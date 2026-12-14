"""Consensus-gated supervision (CGS, Section IV-B of the paper): which pseudo-labels a client
admits, with which target and which weight. Also SemiDFL's rule, for the baseline.

Notation of the paper: p_loc and p_ref are the predictions of the client's model and of a drawn
neighbor's model on two augmented views; q is their mean (the two-view target); pi_i is the
client's scan marginal (EMA of its mean target) and pi_bar the pooled M/U marginal (gossip,
cogate/marginal.py); tau_i is the client's threshold (EMA of its mean confidence).
"""
import numpy as np
import torch

from config import *

EPS = 1e-6
MARGINAL_FLOOR = 1e-3   # numerical floor of a class marginal before it divides a target


# ---- target --------------------------------------------------------------------------------
def two_view_target(p_loc, p_ref):
    """q(x) = (p_loc(x) + p_ref(x)) / 2, without sharpening."""
    mean_probs = 0.5 * (p_loc + p_ref)
    return mean_probs / mean_probs.sum(dim=1, keepdim=True).clamp_min(EPS)


def view_agreement(p_loc, p_ref):
    """d(x) = 1 - ||p_loc - p_ref||_1 / 2, the admission weight of a sample."""
    return (1.0 - 0.5 * torch.abs(p_loc - p_ref).sum(dim=1)).clamp(0.0, 1.0)


def client_bayes_divisor(own_marginal, pooled_marginal):
    """Divisor that turns q into the client-Bayes target q * pi_i / pi_bar^2.

    Under a class bias b shared by the models, the client's Bayes posterior is q * prior_i / b.
    The pooled marginal estimates b (the pooled prior is balanced) and pi_i / pi_bar the client's
    prior. Scaled so that its smallest entry is 1, which keeps the floor of prior_corrected inert.
    """
    if own_marginal is None or pooled_marginal is None:
        return None
    own = own_marginal.float().clamp_min(MARGINAL_FLOOR)
    pooled = pooled_marginal.float().clamp_min(MARGINAL_FLOOR)
    divisor = pooled * pooled / own
    return divisor / divisor.min()


def prior_corrected(target, divisor):
    """q(y) / divisor(y), renormalized. divisor None (no marginal yet) leaves q unchanged."""
    if divisor is None:
        return target
    pi = divisor.to(device=target.device, dtype=target.dtype).clamp_min(MARGINAL_FLOOR)
    adjusted = target / pi
    return adjusted / adjusted.sum(dim=1, keepdim=True).clamp_min(EPS)


# ---- admission -----------------------------------------------------------------------------
def teacher_votes(teacher_probs_list, pseudo_classes):
    """Vote of the admission teachers on each sample.

    Returns the consensus class, the consensus support s_T of the pseudo-label's class, the share
    v_T of teachers that vote for the consensus class, and every teacher's vote [M, N].
    """
    stacked_probs = torch.stack(teacher_probs_list, dim=0)
    stacked_preds = stacked_probs.argmax(dim=2)
    mean_probs = stacked_probs.mean(dim=0)
    consensus = mean_probs.argmax(dim=1)
    support = mean_probs.gather(1, pseudo_classes.to(device=mean_probs.device, dtype=torch.long).view(-1, 1)).squeeze(1)
    vote_share = (stacked_preds == consensus.unsqueeze(0)).float().mean(dim=0)
    return consensus, support, vote_share, stacked_preds


def select_pseudo_labels(targets, prev_tau, agreement, same_class, view_conf, scan_marginal,
                         teachers=None, require_teacher=False, vote_min=1.0, selected_view_conf=None):
    """Admission rule of CGS.

    A sample is admitted when (i) its confidence min(max q, max p_loc, max p_ref) exceeds the
    class threshold tau_c = tau * pi_c / max(pi), with tau the start-of-round EMA floored at nu/C,
    (ii) both views predict the same class, and (iii) at a U-client, the admission teachers
    vote unanimously for the pseudo-label's class. Its weight is d(x), times s_T at a U-client.

    teachers: (consensus, support, vote_share) from teacher_votes, or None if the client has no
    admission teacher (then a U-client admits nothing).
    """
    pseudo_conf, pred_classes = targets.max(dim=1)
    confidences = torch.minimum(pseudo_conf, view_conf)

    chance = 1.0 / max(int(targets.size(1)), 1)
    current_mean = float(confidences.mean().item()) if len(confidences) > 0 else chance
    tau = current_mean if prev_tau is None else float(prev_tau)
    tau = float(np.clip(tau, chance, 1.0 - EPS))
    tau_unfloored = tau
    starved = False
    tau_floor = float(min(TAU_FLOOR_NU * chance, 1.0 - EPS))
    tau = max(tau, min(tau_floor, 1.0 - EPS))
    # If the floor admits nothing at all, fall back to the unfloored threshold, so a client
    # whose model is still weak keeps training.
    if len(confidences) > 0 and not bool((confidences > tau).any()):
        tau = tau_unfloored
        starved = True

    sample_tau = tau
    if scan_marginal is not None:
        pi = scan_marginal.to(device=confidences.device, dtype=confidences.dtype).clamp_min(EPS)
        sample_tau = (tau * (pi / pi.max()).clamp(0.0, 1.0))[pred_classes]

    weights = agreement.to(confidences).clamp(0.0, 1.0)
    view_weights = weights
    admit = (confidences > sample_tau) & same_class.bool()

    if require_teacher:
        if teachers is None:
            admit = torch.zeros_like(admit)
            weights = torch.zeros_like(weights)
        else:
            consensus, support, vote_share = teachers
            class_match = consensus.to(pred_classes.device) == pred_classes
            factor = support.to(device=pred_classes.device, dtype=torch.float32).clamp(0.0, 1.0)
            weights = weights * (factor * class_match.to(factor.dtype)).to(weights)
            vote_min = float(np.clip(vote_min, 0.0, 1.0))
            agreed = vote_share.to(device=admit.device) >= vote_min - EPS
            admit = admit & class_match & agreed

    admit = admit & (weights > EPS)
    admitted = torch.where(admit)[0]

    probe = None
    if redundancy_probe:
        probe = _redundancy_probe(confidences, pseudo_conf, view_conf, selected_view_conf, same_class,
                                  sample_tau, tau, tau_unfloored, starved, view_weights, admitted)
    return {
        'admitted': admitted,
        'weights': weights[admitted],
        'tau': tau,
        'current_mean': current_mean,
        'probe': probe,
    }


@torch.no_grad()
def _redundancy_probe(confidences, pseudo_conf, view_conf, selected_view_conf, same_class, sample_tau,
                      tau, tau_unfloored, starved, view_weights, admitted):
    """How many admission decisions of this scan each term of the rule decides (Table S7).

    Read-only: every count is the number of samples whose admission would flip if the term were
    removed with tau held fixed, so a term whose count stays zero over a run can be deleted.
    """
    conf_pass = confidences > sample_tau
    agreement_flips = int((conf_pass & ~same_class.bool()).sum().item())
    min_binds = int((view_conf < pseudo_conf).sum().item())
    min_flips = int(((pseudo_conf > sample_tau) != conf_pass).sum().item())
    perclass_flips = int(((confidences > tau) != conf_pass).sum().item())
    # Could (confidence > tau, same class) merge into one test c > tau with c the smaller
    # probability that the two views give the pseudo-label's class? Counted overall and where
    # the applied threshold is at least 1/2, where the two rules provably agree.
    if selected_view_conf is None:
        merge_diff = merge_diff_half = n_half = -1
    else:
        c = torch.minimum(pseudo_conf, selected_view_conf.to(pseudo_conf))
        differs = (c > sample_tau) != (conf_pass & same_class.bool())
        half = torch.as_tensor(sample_tau).expand_as(c) >= 0.5
        merge_diff = int(differs.sum().item())
        n_half = int(half.sum().item())
        merge_diff_half = int((differs & half).sum().item())
    d = view_weights[admitted]
    return {
        'n': int(confidences.numel()), 'admitted': int(admitted.numel()), 'tau': float(tau),
        'b_marginal': agreement_flips, 'min_binds': min_binds, 'min_flips': min_flips,
        'perclass_flips': perclass_flips, 'merge_diff': merge_diff, 'merge_diff_half': merge_diff_half,
        'n_half': n_half, 'floor_bound': int(tau > tau_unfloored + EPS), 'starved': int(starved),
        'd_mean': float(d.mean().item()) if d.numel() > 0 else float('nan'),
        'd_min': float(d.min().item()) if d.numel() > 0 else float('nan'),
    }


def replay_mask(targets, weights):
    """Admitted pseudo-labels confident enough to also train the generator."""
    if weights is None or len(targets) == 0:
        return torch.zeros(len(targets), dtype=torch.bool, device=targets.device)
    return (weights >= REPLAY_MIN_WEIGHT) & (targets.max(dim=1)[0] >= REPLAY_MIN_CONF)


def generated_quality(generated_accuracy, num_classes=CLASSES):
    """Weight of generated samples: the client's accuracy on them, rescaled from [1/C, 1] to [0, 1]."""
    if generated_accuracy is None:
        return 0.0
    chance = 1.0 / max(int(num_classes), 1)
    return float(np.clip((float(generated_accuracy) - chance) / max(1.0 - chance, EPS), 0.0, 1.0))


# ---- SemiDFL baseline ----------------------------------------------------------------------
def semidfl_target(p_loc, p_ref):
    """SemiDFL's target: the two-view mean sharpened with temperature 0.5."""
    sharpened = (0.5 * (p_loc + p_ref)) ** (1 / SEMIDFL_SHARPEN_T)
    return sharpened / sharpened.sum(dim=1, keepdim=True)


def semidfl_select(targets, counts, prev_counts, round_id):
    """SemiDFL's class-adaptive threshold 0.95 * sigma_c / max sigma.

    counts[c] is how many samples of this scan predict class c above 0.95 (counts[-1]: below).
    From the second round the maximum also runs over the previous round's counts.
    """
    if (round_id + 1) > 1:
        max_count = max(max(counts.values()), max(prev_counts.values()))
    else:
        max_count = max(counts.values())
    thresholds = torch.tensor([SEMIDFL_THRESHOLD * counts[c] / max_count for c in range(CLASSES)])
    return torch.where(targets.max(dim=1)[0] > thresholds[targets.argmax(dim=1)])[0]


# ---- purification statistics (--kappa_probe) -----------------------------------------------
def purification_stats(teacher_preds, true_classes, consensus, unanimous, admitted, num_classes, min_count=50):
    """What teacher agreement purifies, next to the bound of Proposition 2 (Fig. 5).

    Reads the hidden labels of the unlabeled data, so it is a simulation diagnostic only. Per true
    class it estimates each teacher's confusion, the dependence kappa of the teachers, the ratio B
    and the bound B / (1 + B), and the error that the unanimous and the admitted sets carry.
    Laplace smoothing follows the offline estimator of Appendix B; classes with fewer than
    min_count samples are skipped.
    """
    M = int(teacher_preds.size(0))
    out = {'M': M, 'n': int(true_classes.numel()), 'classes': 0, 'kappa': float('nan'),
           'B': float('nan'), 'bound': float('nan'), 'err_uni': float('nan'), 'err_adm': float('nan'),
           'zeta': float('nan'), 'bound_uni': float('nan'), 'bound_adm': float('nan')}
    if M < 1 or true_classes.numel() == 0:
        return out
    tot = w_kappa = w_B = w_bound = w_err_uni = w_err_adm = w_zeta = 0.0
    # The errors are defined only on classes with a unanimous (admitted) sample, so they are
    # averaged over those classes, next to the bound averaged over the same classes.
    tot_uni = tot_adm = w_bound_uni = w_bound_adm = 0.0
    for y in range(num_classes):
        sel = true_classes == y
        n_y = int(sel.sum().item())
        if n_y < min_count:
            continue
        preds_y = teacher_preds[:, sel]
        p = torch.stack([(torch.bincount(preds_y[m], minlength=num_classes).to(torch.float64) + 1.0)
                         / (n_y + num_classes) for m in range(M)], dim=0)
        joint = ((preds_y == preds_y[0]).all(dim=0)).to(torch.long)
        agreed_cls = torch.where(joint.bool(), preds_y[0], torch.full_like(preds_y[0], -1))
        # kappa from raw counts, only on classes every teacher predicted: smoothing an
        # unobserved joint event against an unobserved product would invent dependence.
        raw = torch.stack([torch.bincount(preds_y[m], minlength=num_classes).to(torch.float64) / n_y
                           for m in range(M)], dim=0)
        raw_joint = torch.bincount(agreed_cls[agreed_cls >= 0], minlength=num_classes).to(torch.float64) / n_y
        raw_prod = raw.prod(dim=0)
        kappa_y = 1.0
        if M >= 2:
            usable = raw_prod > 0
            usable[y] = False
            if bool(usable.any()):
                ratio = (raw_joint[usable] / raw_prod[usable]) ** (1.0 / (M - 1))
                kappa_y = float(max(1.0, ratio.max().item()))
        psi = (p / p[:, y:y + 1].clamp_min(1e-12)).prod(dim=0)
        psi[y] = 0.0
        B_y = (kappa_y ** (M - 1)) * float(psi.sum().item())
        uni_y = unanimous[sel]
        n_uni = int(uni_y.sum().item())
        err_uni = float((consensus[sel][uni_y] != y).to(torch.float64).mean().item()) if n_uni else float('nan')
        adm_y = admitted[sel] & uni_y
        n_adm = int(adm_y.sum().item())
        err_adm = float((consensus[sel][adm_y] != y).to(torch.float64).mean().item()) if n_adm else float('nan')
        out['classes'] += 1
        tot += n_y
        w_kappa += n_y * kappa_y
        w_B += n_y * B_y
        w_bound += n_y * B_y / (1.0 + B_y)
        if n_uni:
            w_err_uni += n_y * err_uni
            w_zeta += n_y * (n_adm / n_uni)
            w_bound_uni += n_y * B_y / (1.0 + B_y)
            tot_uni += n_y
        if n_adm:
            w_err_adm += n_y * err_adm
            w_bound_adm += n_y * B_y / (1.0 + B_y)
            tot_adm += n_y
    if tot > 0:
        out.update(kappa=w_kappa / tot, B=w_B / tot, bound=w_bound / tot)
    if tot_uni > 0:
        out.update(err_uni=w_err_uni / tot_uni, zeta=w_zeta / tot_uni, bound_uni=w_bound_uni / tot_uni)
    if tot_adm > 0:
        out.update(err_adm=w_err_adm / tot_adm, bound_adm=w_bound_adm / tot_adm)
    return out
