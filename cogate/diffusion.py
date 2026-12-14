"""Class-conditional diffusion model that every client trains as its generator (as in SemiDFL).

A small U-Net predicts the noise; training follows DDPM with classifier-free guidance (the class
condition is dropped with probability drop_prob), and sampling uses DPM-Solver++ with 20 steps.
"""
import math

import torch
import torch.nn as nn

from config import *
from utils.dpm_solver_pytorch import NoiseScheduleVP, model_wrapper, DPM_Solver


def timestep_embedding(timesteps, dim, max_period=10000):
    """Sinusoidal embedding [N, dim] of the (possibly fractional) time steps [N]."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
    ).to(device=timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, is_res=False):
        super().__init__()
        self.same_channels = in_channels == out_channels
        self.is_res = is_res
        self.conv1 = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, 1, 1),
                                   nn.GroupNorm(4, out_channels), nn.GELU())
        self.conv2 = nn.Sequential(nn.Conv2d(out_channels, out_channels, 3, 1, 1),
                                   nn.GroupNorm(4, out_channels), nn.GELU())

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        if not self.is_res:
            return x2
        return ((x if self.same_channels else x1) + x2) / 1.414


class UnetDown(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.model = nn.Sequential(ResidualConvBlock(in_channels, out_channels), nn.MaxPool2d(2))

    def forward(self, x):
        return self.model(x)


class UnetUp(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.model = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, 2, 2),
            ResidualConvBlock(out_channels, out_channels),
            ResidualConvBlock(out_channels, out_channels),
        )

    def forward(self, x, skip):
        return self.model(torch.cat((x, skip), 1))


class EmbedFC(nn.Module):
    def __init__(self, input_dim, emb_dim):
        super().__init__()
        self.input_dim = input_dim
        self.model = nn.Sequential(nn.Linear(input_dim, emb_dim), nn.GELU(), nn.Linear(emb_dim, emb_dim))

    def forward(self, x):
        return self.model(x.view(-1, self.input_dim))


class ContextUnet(nn.Module):
    """Noise predictor eps(x_t, t, c) conditioned on the time step t and the one-hot class c."""

    def __init__(self, in_channels, n_feat=256, n_classes=10, task='fashion'):
        super().__init__()
        self.in_channels = in_channels
        self.n_feat = n_feat
        self.n_classes = n_classes
        self.time_dim = 64

        self.init_conv = ResidualConvBlock(in_channels, n_feat, is_res=True)
        self.down1 = UnetDown(n_feat, n_feat)
        self.down2 = UnetDown(n_feat, 2 * n_feat)
        self.to_vec = nn.Sequential(nn.AvgPool2d(7), nn.GELU())

        self.timeembed1 = EmbedFC(self.time_dim, 2 * n_feat)
        self.timeembed2 = EmbedFC(self.time_dim, 1 * n_feat)
        self.contextembed1 = EmbedFC(n_classes, 2 * n_feat)
        self.contextembed2 = EmbedFC(n_classes, 1 * n_feat)

        ks = 7 if task in ['fashion', 'mnist'] else 8
        self.up0 = nn.Sequential(nn.ConvTranspose2d(2 * n_feat, 2 * n_feat, ks, ks),
                                 nn.GroupNorm(8, 2 * n_feat), nn.ReLU())
        self.up1 = UnetUp(4 * n_feat, n_feat)
        self.up2 = UnetUp(2 * n_feat, n_feat)
        self.out = nn.Sequential(nn.Conv2d(2 * n_feat, n_feat, 3, 1, 1), nn.GroupNorm(8, n_feat), nn.ReLU(),
                                 nn.Conv2d(n_feat, self.in_channels, 3, 1, 1))

    def forward(self, x, t, c):
        x = self.init_conv(x)
        down1 = self.down1(x)
        down2 = self.down2(down1)
        hiddenvec = self.to_vec(down2)

        t = timestep_embedding(t, self.time_dim)
        cemb1 = self.contextembed1(c).view(-1, self.n_feat * 2, 1, 1)
        temb1 = self.timeembed1(t).view(-1, self.n_feat * 2, 1, 1)
        cemb2 = self.contextembed2(c).view(-1, self.n_feat, 1, 1)
        temb2 = self.timeembed2(t).view(-1, self.n_feat, 1, 1)

        up1 = self.up0(hiddenvec)
        up2 = self.up1(cemb1 * up1 + temb1, down2)
        up3 = self.up2(cemb2 * up2 + temb2, down1)
        return self.out(torch.cat((up3, x), 1))


def ddpm_schedules(beta1, beta2, T):
    """Linear beta schedule and the two coefficients of the forward process."""
    assert beta1 < beta2 < 1.0, 'beta1 and beta2 must be in (0, 1)'
    beta_t = torch.linspace(beta1, beta2, T)
    alphabar_t = torch.cumsum(torch.log(1 - beta_t), dim=0).exp()
    return {
        'beta_t': beta_t,
        'sqrtab': torch.sqrt(alphabar_t),          # sqrt(alpha_bar_t)
        'sqrtmab': torch.sqrt(1 - alphabar_t),     # sqrt(1 - alpha_bar_t)
    }


class DPM(nn.Module):
    def __init__(self, nn_model, betas, n_T, device, drop_prob=0.1, n_once=1):
        super().__init__()
        self.nn_model = nn_model.to(device)
        for k, v in ddpm_schedules(betas[0], betas[1], n_T).items():
            self.register_buffer(k, v)
        self.n_T = n_T
        self.device = device
        self.drop_prob = drop_prob
        self.loss_mse = nn.MSELoss()

        # Sampling: n_once images of every class per solver call, guided with scale GUIDANCE_W.
        noise_schedule = NoiseScheduleVP(schedule='discrete', betas=self.beta_t)
        self.condition = nn.functional.one_hot(torch.arange(CLASSES), num_classes=CLASSES).repeat(n_once, 1).to(device)
        self.uncondition = torch.zeros(CLASSES * n_once, CLASSES).to(device)
        model_fn = model_wrapper(nn_model, noise_schedule, model_type='noise', guidance_type='classifier-free',
                                 condition=self.condition, unconditional_condition=self.uncondition,
                                 guidance_scale=GUIDANCE_W)
        self.dpm_solver = DPM_Solver(model_fn, noise_schedule, algorithm_type='dpmsolver++')

    def calc_loss(self, x, c):
        """DDPM loss ||eps - eps_theta(x_t, t, c)||^2, with the condition dropped at rate drop_prob."""
        _ts = torch.randint(0, self.n_T, (x.shape[0],)).to(self.device)
        noise = torch.randn_like(x)
        x_t = self.sqrtab[_ts, None, None, None] * x + self.sqrtmab[_ts, None, None, None] * noise
        context_mask = torch.bernoulli(torch.zeros(len(c)) + self.drop_prob).to(self.device)
        c = c * (1 - context_mask[:, None])
        return self.loss_mse(noise, self.nn_model(x_t, _ts, c))

    def forward(self, x_t, _ts, c):
        return self.nn_model(x_t, _ts, c)

    def sample_loop(self, sn, size, n_once=100):
        """sn class-balanced samples with one-hot labels, n_once per solver call."""
        g_s_list, g_l_list = [], []
        for _ in range(int(sn // n_once)):
            g_s, g_l = self.quick_sample(n_once, size)
            if keep_on_gpu:
                g_s_list.append(g_s.detach())
                g_l_list.append(g_l.detach())
            else:
                g_s_list.append(g_s.detach().to('cpu'))
                g_l_list.append(g_l.detach().to('cpu'))
        return torch.cat(g_s_list, dim=0), torch.cat(g_l_list, dim=0)

    def quick_sample(self, n_sample, size):
        x_i = torch.randn(n_sample, *size).to(self.device)
        x_i = self.dpm_solver.sample(x_i, steps=20, order=2, skip_type='time_uniform', method='multistep')
        return x_i, self.condition
