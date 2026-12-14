"""Command-line options and fixed constants.

Every module reads its settings with ``from config import *``. The options are parsed once, at
import time, so a run is configured entirely by its command line (see scripts/run_cogate.sh and
scripts/run_semidfl.sh for the settings of the paper).
"""
from argparse import ArgumentParser

from utils.topology import get_topology


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    if v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    raise TypeError('Boolean value expected.')


def _flag(parser, name, default, help_text):
    parser.add_argument(name, type=str2bool, nargs='?', const=True, default=default, help=help_text)


def parse_args(argv=None):
    p = ArgumentParser(description='CoGate and SemiDFL for semi-supervised decentralized federated learning')

    # ---- method and setting --------------------------------------------------------------------
    p.add_argument('--method', choices=['cogate', 'semidfl'], default='cogate',
                   help='cogate: the proposed method; semidfl: the SemiDFL baseline')
    p.add_argument('--task', choices=['mnist', 'fashion', 'cifar10'], default='mnist')
    p.add_argument('--model', choices=['cnn', 'resnet18'], default='cnn')
    p.add_argument('--label_ratio', type=float, default=0.1, help='labeled share of the training set, in percent')
    p.add_argument('--non_iid_alpha', type=float, default=0.1, help='Dirichlet concentration (100: near IID)')
    p.add_argument('--topology', type=int, choices=[1, 3, 4, 5], default=1,
                   help='communication graph and client roles (utils/topology.py)')
    p.add_argument('--seed', type=int, default=42)

    # ---- training schedule ---------------------------------------------------------------------
    p.add_argument('--round_num', type=int, default=500, help='communication rounds R')
    p.add_argument('--epoch_iteration_num', type=int, default=50, help='local SGD steps K per round')
    p.add_argument('--local_batch_size', type=int, default=10)
    p.add_argument('--lr', type=float, default=0.05, help='classifier learning rate')
    p.add_argument('--dlr', type=float, default=0.001, help='generator (diffusion model) learning rate')
    p.add_argument('--test_round_interval', type=int, default=5)
    p.add_argument('--sample_start_round', type=int, default=50, help='first round that samples the generator')
    p.add_argument('--sample_round_interval', type=int, default=10, help='rounds between two generator samplings')

    # ---- CoGate: consensus-gated supervision (CGS) -------------------------------------------
    _flag(p, '--teacher_gate', True, 'U-clients admit a pseudo-label only under teacher unanimity')
    p.add_argument('--teacher_vote_min', type=float, default=1.0,
                   help='share of the teachers that must agree (1.0 = unanimity)')
    p.add_argument('--debias_marginal', choices=['bayes', 'network'], default='bayes',
                   help='bayes: client-Bayes target q*own/pooled^2; network: divide by the pooled marginal')
    _flag(p, '--marginal_relay', False, 'L-clients relay the marginal gossip (disconnected M/U subgraph)')

    # ---- CoGate: spectral-Gram mixing (SGM) ----------------------------------------------------
    _flag(p, '--sgm', True, 'mix the classifiers with SGM; false: SemiDFL mixing for every module')
    p.add_argument('--sgm_ridge', type=float, default=0.3, help='ridge rho of the SGM program')
    p.add_argument('--sgm_base_weight', type=float, default=0.5,
                   help='weight lambda_F of the FDLA base in the SGM blend')

    # ---- earlier configuration: neighbor knowledge distillation -------------------------------
    _flag(p, '--neighbor_kd', False, 'M/U-clients distill their one-hop neighbors on unlabeled images')
    p.add_argument('--kd_lambda', type=float, default=0.30)
    p.add_argument('--kd_start_round', type=int, default=60)
    p.add_argument('--kd_warmup_rounds', type=int, default=10)

    # ---- diagnostics (they never change training) ----------------------------------------------
    _flag(p, '--diag_jsonl', False, 'write per-round mechanism records to $SEMI_DFL_DIAG_PATH')
    _flag(p, '--kappa_probe', False, 'log the purification statistics of Proposition 2 (reads hidden labels)')
    _flag(p, '--redundancy_probe', True, 'log how many admissions each gate term decides (PLPROBE lines)')
    _flag(p, '--cost_benchmark', False, 'log the wall clock and memory of mixing and shared memory')

    # ---- runtime -------------------------------------------------------------------------------
    p.add_argument('--gpu_list', type=int, nargs='+', default=[0])
    _flag(p, '--keep_on_gpu', True, 'keep every client on the GPU between its turns')
    p.add_argument('--loader_worker', type=int, default=0, help='DataLoader worker processes')
    _flag(p, '--stable_run', False, 'deterministic run: seeded RNGs, deterministic kernels')
    p.add_argument('--log_dir', type=str, default='logs')
    p.add_argument('--ckpt_dir', type=str, default='', help='checkpoint directory; empty: no checkpoints')
    p.add_argument('--ckpt_every', type=int, default=10)
    p.add_argument('--stop_file', type=str, default='',
                   help='if this file appears, checkpoint after the current round and exit with status 75')
    return p.parse_args(argv)


args = parse_args()

method = args.method
task = args.task
model = args.model
label_ratio = args.label_ratio
non_iid_alpha = args.non_iid_alpha
topology = args.topology
seed = args.seed

round_num = args.round_num
epoch_iteration_num = args.epoch_iteration_num
local_batch_size = args.local_batch_size
lr = args.lr
dlr = args.dlr
test_round_interval = args.test_round_interval
sample_start_round = args.sample_start_round
sample_round_interval = args.sample_round_interval

teacher_gate = args.teacher_gate
teacher_vote_min = float(min(max(args.teacher_vote_min, 0.0), 1.0))
debias_marginal = args.debias_marginal
marginal_relay = args.marginal_relay
sgm = args.sgm and method == 'cogate'
sgm_ridge = max(float(args.sgm_ridge), 0.0)
sgm_base_weight = float(min(max(args.sgm_base_weight, 0.0), 1.0))
neighbor_kd = args.neighbor_kd and method == 'cogate'
kd_lambda = args.kd_lambda
kd_start_round = args.kd_start_round
kd_warmup_rounds = args.kd_warmup_rounds

diag_jsonl = args.diag_jsonl
kappa_probe = args.kappa_probe
redundancy_probe = args.redundancy_probe
cost_benchmark = args.cost_benchmark

gpu_list = args.gpu_list
keep_on_gpu = args.keep_on_gpu
loader_worker = args.loader_worker
stable_run = args.stable_run
log_dir = args.log_dir
ckpt_dir = args.ckpt_dir
ckpt_every = args.ckpt_every
stop_file = args.stop_file

# Clients, their roles (L: labeled, M: mixed, U: unlabeled) and the adjacency matrix of the graph.
num_worker, l_client_ids, m_client_ids, u_client_ids, adjacency = get_topology(topology)


def role_of(worker_id):
    worker_id = int(worker_id)
    if worker_id in l_client_ids:
        return 'L'
    if worker_id in m_client_ids:
        return 'M'
    if worker_id in u_client_ids:
        return 'U'
    return '?'


# ---- fixed constants -------------------------------------------------------------------------
CLASSES = 10
PAD_SIZE = 4                  # padding of the random-crop augmentation
LOCAL_EPOCHS = 1              # one pass of K steps per round
MIXUP_BETA = 0.5              # MixUp coefficient ~ Beta(0.5, 0.5), as in SemiDFL

# Generator (class-conditional diffusion model, as in SemiDFL).
DIFFUSION_STEPS = 100         # generator SGD steps per round
GUIDANCE_W = 5.0              # classifier-free guidance scale
SAMPLES_PER_CALL = 50         # images sampled per solver call (5 per class)

# SemiDFL pseudo-labeling.
SEMIDFL_THRESHOLD = 0.95      # base confidence threshold, scaled per class
SEMIDFL_SHARPEN_T = 0.5       # temperature that sharpens the two-view mean

# CoGate.
EMA_MOMENTUM = 0.9            # threshold EMA tau_i and scan marginal pi_i
TAU_FLOOR_NU = 2.0            # threshold floor nu / C
REPLAY_MIN_CONF = 0.55        # a pseudo-label enters generator replay above this confidence ...
REPLAY_MIN_WEIGHT = 0.85      # ... and this admission weight
REPLAY_LAST_K = 10            # replay collects the admitted batches of the last K local steps
SKETCH_DIM = 128              # rows k of the shared Gaussian sketch of SGM
RIDGE_REF_BATCH = 32.0        # the ridge is rho * sqrt(32 / batch size)
KD_TEMPERATURE = 3.0
