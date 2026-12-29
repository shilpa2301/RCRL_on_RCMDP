# shilpa Windows only
import os

if os.name == "nt":
    os.add_dll_directory(r"C:\Users\rinki\.mujoco\mujoco210\bin")
    os.add_dll_directory(r"C:\Users\rinki\miniconda3\envs\rpcrl_env\Library\bin")

os.environ["MUJOCO_PY_MUJOCO_PATH"] = r"C:\Users\rinki\.mujoco\mujoco210"

import torch
import torch.nn.functional as F
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler
from torch.utils.tensorboard import SummaryWriter
import torch.nn as nn
import numpy as np
from torch.distributions import Beta, Normal, Categorical
from torch.distributions import Uniform
import gymnasium as gym
import argparse
import pickle
import math
import random
import copy
from tqdm import tqdm
from gym import utils
from typing import Optional, List, Tuple
from gymnasium import spaces
# import matplotlib.subplots as subplots
import matplotlib.pyplot as plt

# --- Import HalfCheetah Environments ---
from envs.half_cheetah import HalfCheetahWithPos, HalfCheetahWithPosPerturbed

DEFAULT_CAMERA_CONFIG = {
    "trackbodyid": 2,
    "distance": 3.0,
    "lookat": np.array((0.0, 0.0, 1.15)),
    "elevation": -20.0,
}

def orthogonal_init(layer, gain=1.0):
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0)

class Actor_Beta(nn.Module):
    def __init__(self, args):
        super(Actor_Beta, self).__init__()
        self.fc1 = nn.Linear(args.state_dim, args.hidden_width)
        self.fc2 = nn.Linear(args.hidden_width, args.hidden_width)
        self.alpha_layer = nn.Linear(args.hidden_width, args.action_dim)
        self.beta_layer = nn.Linear(args.hidden_width, args.action_dim)
        self.activate_func = [nn.ReLU(), nn.Tanh()][args.use_tanh]

        if args.use_orthogonal_init:
            orthogonal_init(self.fc1)
            orthogonal_init(self.fc2)
            orthogonal_init(self.alpha_layer, gain=0.01)
            orthogonal_init(self.beta_layer, gain=0.01)

    def forward(self, s):
        s = self.activate_func(self.fc1(s))
        s = self.activate_func(self.fc2(s))
        alpha = F.softplus(self.alpha_layer(s)) + 1.0
        beta = F.softplus(self.beta_layer(s)) + 1.0
        return alpha, beta

    def get_dist(self, s):
        alpha, beta = self.forward(s)
        dist = Beta(alpha, beta)
        return dist

    def mean(self, s):
        alpha, beta = self.forward(s)
        mean = alpha / (alpha + beta)
        return mean

    def save(self, filename):
        torch.save(self.state_dict(), filename)

    def load(self, filename, device="cpu"):
        self.to(device)
        self.load_state_dict(torch.load(filename, map_location=torch.device(device)))


# --- SQUASHED GAUSSIAN ACTOR ---
class Actor_Gaussian(nn.Module):
    def __init__(self, args):
        super(Actor_Gaussian, self).__init__()

        self.max_action = args.max_action
        self.action_dim = args.action_dim

        self.fc1 = nn.Linear(args.state_dim, args.hidden_width)
        self.fc2 = nn.Linear(args.hidden_width, args.hidden_width)
        self.fc3 = nn.Linear(args.hidden_width, args.hidden_width)

        self.mean_layer = nn.Linear(args.hidden_width, args.action_dim)

        self.log_std = nn.Parameter(torch.full((1, args.action_dim), -1.0))
        self.LOG_STD_MIN = -2.0
        self.LOG_STD_MAX = 1.0

        self.activate_func = [nn.ReLU(), nn.ReLU(), nn.Tanh()][args.use_tanh]

        if args.use_orthogonal_init:
            orthogonal_init(self.fc1)
            orthogonal_init(self.fc2)
            orthogonal_init(self.fc3)
            orthogonal_init(self.mean_layer, gain=0.01)

    def get_features(self, s):
        x = self.activate_func(self.fc1(s))
        x = self.activate_func(self.fc2(x))
        x = self.activate_func(self.fc3(x))
        return x

    def get_raw_mean(self, s):
        x = self.get_features(s)
        raw_mean = self.mean_layer(x)
        raw_mean = torch.clamp(raw_mean, -10.0, 10.0)
        return raw_mean

    def forward(self, s):
        raw_mean = self.get_raw_mean(s)
        action = self.max_action * torch.tanh(raw_mean)
        return action

    def get_dist(self, s):
        raw_mean = self.get_raw_mean(s)
        log_std = self.log_std.expand_as(raw_mean)
        log_std = torch.clamp(log_std, self.LOG_STD_MIN, self.LOG_STD_MAX)
        std = torch.exp(log_std)
        std = torch.clamp(std, min=1e-6, max=10.0)
        return Normal(raw_mean, std)

    def sample_with_pre_tanh(self, s, deterministic=False):
        dist = self.get_dist(s)
        if deterministic:
            pre_tanh_action = dist.mean
        else:
            pre_tanh_action = dist.rsample()

        action = self.max_action * torch.tanh(pre_tanh_action)
        log_prob = self.squashed_log_prob_from_pre_tanh(dist=dist, pre_tanh_action=pre_tanh_action)
        return pre_tanh_action, action, log_prob

    def squashed_log_prob_from_pre_tanh(self, dist, pre_tanh_action, tanh_action=None):
        log_prob = dist.log_prob(pre_tanh_action)
        correction = 2.0 * (math.log(2.0) - pre_tanh_action - F.softplus(-2.0 * pre_tanh_action))
        correction = correction + math.log(self.max_action)
        log_prob = log_prob - correction
        return log_prob.sum(dim=-1, keepdim=True)

    def get_logprob_from_pre_tanh(self, s, pre_tanh_action):
        dist = self.get_dist(s)
        log_prob = self.squashed_log_prob_from_pre_tanh(dist=dist, pre_tanh_action=pre_tanh_action)
        return log_prob

    def entropy(self, s):
        dist = self.get_dist(s)
        return dist.entropy().sum(dim=-1, keepdim=True)

    def save(self, filename):
        torch.save(self.state_dict(), filename)

    def load(self, filename, device="cpu"):
        self.to(device)
        self.load_state_dict(torch.load(filename, map_location=torch.device(device)))


class Actor_Discrete(nn.Module):
    def __init__(self, args):
        super(Actor_Discrete, self).__init__()
        self.nA = args.action_dim
        self.fc1 = nn.Linear(args.state_dim, args.hidden_width)
        self.fc2 = nn.Linear(args.hidden_width, args.hidden_width)
        self.action_layer = nn.Linear(args.hidden_width, args.action_dim)
        self.activate_func = [nn.ReLU(), nn.Tanh()][args.use_tanh]
        if args.use_orthogonal_init:
            orthogonal_init(self.fc1)
            orthogonal_init(self.fc2)
            orthogonal_init(self.action_layer, gain=0.01)

    def forward(self, s):
        s = self.activate_func(self.fc1(s))
        s = self.activate_func(self.fc2(s))
        action = self.action_layer(s)
        return action

    def get_dist(self, s):
        action = self.forward(s)
        dist = Categorical(action)
        return dist


class RunningMeanStd:
    def __init__(self, shape):
        self.n = 0
        self.mean = np.zeros(shape)
        self.S = np.zeros(shape)
        self.std = np.sqrt(self.S)

    def update(self, x):
        x = np.array(x)
        self.n += 1
        if self.n == 1:
            self.mean = x
            self.std = x
        else:
            old_mean = self.mean.copy()
            self.mean = old_mean + (x - old_mean) / self.n
            self.S = self.S + (x - old_mean) * (x - self.mean)
            self.std = np.sqrt(self.S / self.n)


class Normalization:
    def __init__(self, shape):
        self.running_ms = RunningMeanStd(shape=shape)

    def __call__(self, x, update=True):
        if update:
            self.running_ms.update(x)
        x = (x - self.running_ms.mean) / (self.running_ms.std + 1e-8)
        return x

    def denormal(self, x, update=False):
        x = x * (self.running_ms.std + 1e-8) + self.running_ms.mean
        return x


class RewardScaling:
    def __init__(self, shape, gamma):
        self.shape = shape
        self.gamma = gamma
        self.running_ms = RunningMeanStd(shape=self.shape)
        self.R = np.zeros(self.shape)

    def __call__(self, x, update=True):
        self.R = self.gamma * self.R + x
        if update:
            self.running_ms.update(self.R)
        x = x / (self.running_ms.std + 1e-8)
        return x

    def reset(self):
        self.R = np.zeros(self.shape)

    def inverse(self, x_normalized):
        return x_normalized * (self.running_ms.std + 1e-8)


class Critic(nn.Module):
    def __init__(self, args):
        super(Critic, self).__init__()
        self.fc1 = nn.Linear(args.state_dim, args.hidden_width)
        self.fc2 = nn.Linear(args.hidden_width, args.hidden_width)
        self.fc3 = nn.Linear(args.hidden_width, args.hidden_width)
        self.fc4 = nn.Linear(args.hidden_width, 1)
        self.activate_func = [nn.ReLU(), nn.ReLU(), nn.Tanh()][args.use_tanh]

        if args.use_orthogonal_init:
            orthogonal_init(self.fc1)
            orthogonal_init(self.fc2)
            orthogonal_init(self.fc3)
            orthogonal_init(self.fc4)

    def forward(self, s):
        s = self.activate_func(self.fc1(s))
        s = self.activate_func(self.fc2(s))
        s = self.activate_func(self.fc3(s))
        v_s = self.fc4(s)
        return v_s

    def save(self, filename):
        torch.save(self.state_dict(), filename)

    def load(self, filename, device="cpu"):
        self.to(device)
        self.load_state_dict(torch.load(filename, map_location=torch.device(device)))


class CostCritic(nn.Module):
    def __init__(self, args):
        super(CostCritic, self).__init__()
        self.fc1 = nn.Linear(args.state_dim, args.hidden_width)
        self.fc2 = nn.Linear(args.hidden_width, args.hidden_width)
        self.fc3 = nn.Linear(args.hidden_width, args.hidden_width)
        self.fc4 = nn.Linear(args.hidden_width, 1)
        self.activate_func = nn.ReLU()

        if args.use_orthogonal_init:
            orthogonal_init(self.fc1)
            orthogonal_init(self.fc2)
            orthogonal_init(self.fc3)
            orthogonal_init(self.fc4)

    def forward(self, s):
        s = self.activate_func(self.fc1(s))
        s = self.activate_func(self.fc2(s))
        s = self.activate_func(self.fc3(s))
        v_s = self.fc4(s)
        return v_s

    def save(self, filename):
        torch.save(self.state_dict(), filename)

    def load(self, filename, device="cpu"):
        self.to(device)
        self.load_state_dict(torch.load(filename, map_location=torch.device(device)))


class ReplayBuffer:
    def __init__(self, args):
        self.s = np.zeros((args.batch_size, args.state_dim), dtype=np.float32)
        self.a = np.zeros((args.batch_size, args.action_dim), dtype=np.float32)
        self.a_logprob = np.zeros((args.batch_size, 1), dtype=np.float32)
        self.r = np.zeros((args.batch_size, 1), dtype=np.float32)
        self.c = np.zeros((args.batch_size, 1), dtype=np.float32)
        self.s_ = np.zeros((args.batch_size, args.state_dim), dtype=np.float32)
        self.dw = np.zeros((args.batch_size, 1), dtype=np.float32)
        self.done = np.zeros((args.batch_size, 1), dtype=np.float32)
        self.count = 0

    def store(self, s, a, a_logprob, r, c, s_, dw, done):
        self.s[self.count] = s
        self.a[self.count] = a
        self.a_logprob[self.count] = a_logprob
        self.r[self.count] = r
        self.c[self.count] = c
        self.s_[self.count] = s_
        self.dw[self.count] = dw
        self.done[self.count] = done
        self.count += 1

    def numpy_to_tensor(self):
        s = torch.as_tensor(self.s, dtype=torch.float32)
        a = torch.as_tensor(self.a, dtype=torch.float32)
        a_logprob = torch.as_tensor(self.a_logprob, dtype=torch.float32)
        r = torch.as_tensor(self.r, dtype=torch.float32)
        c = torch.as_tensor(self.c, dtype=torch.float32)
        s_ = torch.as_tensor(self.s_, dtype=torch.float32)
        dw = torch.as_tensor(self.dw, dtype=torch.float32)
        done = torch.as_tensor(self.done, dtype=torch.float32)
        return s, a, a_logprob, r, c, s_, dw, done


class Robust_RCAC_NPG:
    def __init__(self, args):
        if args.env == "HalfCheetahWithPos":
            self.env = HalfCheetahWithPos()
        elif args.env == "HalfCheetahWithPosPerturbed":
            self.env = HalfCheetahWithPosPerturbed(sigma_gravity=args.sigma_gravity)
        else:
            print("No env selected")
            
        self.policy_dist = args.policy_dist
        self.max_action = args.max_action
        self.batch_size = args.batch_size
        self.mini_batch_size = args.mini_batch_size
        self.max_train_steps = args.max_train_steps
        self.lr_a = args.lr_a
        self.lr_c = args.lr_c
        self.lr_cost = args.lr_cost
        self.gamma = args.gamma
        self.lamda = args.lamda
        self.epsilon = args.epsilon
        self.persistent_eps = args.persistent_eps
        self.K_epochs = args.K_epochs
        self.entropy_coef = args.entropy_coef
        self.set_adam_eps = args.set_adam_eps
        self.use_grad_clip = args.use_grad_clip
        self.use_lr_decay = args.use_lr_decay
        self.use_adv_norm = args.use_adv_norm
        self.adaptive_alpha = args.adaptive_alpha
        self.weight_reg = args.weight_reg
        self.lambda_ = args.lambda_
        
        if self.adaptive_alpha:
            self.target_entropy = -args.action_dim
            self.log_alpha = torch.zeros(1, requires_grad=True)
            self.alpha = self.log_alpha.exp()
            self.alpha_optimzier = torch.optim.Adam([self.log_alpha], lr=self.lr_a)
        else:
            self.alpha = 0.0

        if self.policy_dist == "Beta":
            self.actor = Actor_Beta(args)
        elif self.policy_dist == "Gaussian":
            self.actor = Actor_Gaussian(args)
        else:
            self.actor = Actor_Discrete(args)
            
        self.Rcritic = Critic(args)
        self.Ccritic = CostCritic(args)

        self.beta = args.beta
        self.warm_start_flag = args.warm_start_flag

        if self.set_adam_eps:
            self.optimizer_actor = torch.optim.Adam(self.actor.parameters(), lr=self.lr_a, eps=1e-5)
            self.optimizer_Rcritic = torch.optim.Adam(self.Rcritic.parameters(), lr=self.lr_c, eps=1e-5)
            self.optimizer_Ccritic = torch.optim.Adam(self.Ccritic.parameters(), lr=self.lr_cost, eps=1e-5)
        else:
            self.optimizer_actor = torch.optim.Adam(self.actor.parameters(), lr=self.lr_a)
            self.optimizer_Rcritic = torch.optim.Adam(self.Rcritic.parameters(), lr=self.lr_c)
            self.optimizer_Ccritic = torch.optim.Adam(self.Ccritic.parameters(), lr=self.lr_cost)

    def evaluate(self, s):
        s = torch.unsqueeze(torch.tensor(s, dtype=torch.float), 0)
        with torch.no_grad():
            if self.policy_dist == "Beta":
                a = self.actor.mean(s).detach().numpy().flatten()
            elif self.policy_dist == "Gaussian":
                a = self.actor(s).detach().numpy().flatten()
            else:
                a = self.actor(s).detach().numpy().flatten()
        return a

    def choose_action(self, s):
        s = torch.as_tensor(s, dtype=torch.float32).unsqueeze(0)

        if self.policy_dist == "Beta":
            with torch.no_grad():
                dist = self.actor.get_dist(s)
                a = dist.sample()
                a_logprob = dist.log_prob(a).sum(dim=-1, keepdim=True)
            return a.numpy().flatten(), a.numpy().flatten(), a_logprob.numpy().flatten()
            
        elif self.policy_dist == "Gaussian":
            with torch.no_grad():
                pre_tanh_a, env_a, a_logprob = self.actor.sample_with_pre_tanh(s)
            return (
                pre_tanh_a.detach().cpu().numpy().flatten(),
                env_a.detach().cpu().numpy().flatten(),
                a_logprob.detach().cpu().numpy().flatten(),
            )
        else:
            with torch.no_grad():
                dist = self.actor.get_dist(s)
                a = dist.sample()
                a_logprob = dist.log_prob(a)
            return a.numpy().flatten(), a.numpy().flatten(), a_logprob.numpy().flatten()

    def lr_decay(self, total_steps):
        lr_a_now = self.lr_a * (1 - total_steps / self.max_train_steps)
        lr_c_now = self.lr_c * (1 - total_steps / self.max_train_steps)
        lr_cost_now = self.lr_cost * (1 - total_steps / self.max_train_steps)

        for p in self.optimizer_actor.param_groups:
            p["lr"] = lr_a_now
        for p in self.optimizer_Rcritic.param_groups:
            p["lr"] = lr_c_now
        for p in self.optimizer_Ccritic.param_groups:
            p["lr"] = lr_cost_now

    def log_sum_exp_fn(self, a, b, eta=0.01):
        if not isinstance(a, torch.Tensor):
            a = torch.tensor(a, dtype=torch.float32)
        if not isinstance(b, torch.Tensor):
            b = torch.tensor(b, dtype=torch.float32)
        max_val = torch.max(a, b)
        lse = max_val + eta * torch.log(
            torch.exp((a - max_val) / eta) + torch.exp((b - max_val) / eta)
        )
        return lse

    def update(self, replay_buffer, total_steps, writer=None):
        s, a, a_logprob, r, c, s_, dw, done = replay_buffer.numpy_to_tensor()
        
        # ====================================================================
        # 1. Rollout & Evaluation (Step 1 in LaTeX)
        # ====================================================================
        r_np = r.flatten().numpy()
        c_np = c.flatten().numpy()
        done_np = done.flatten().numpy()
        
        traj_returns, traj_peak_costs = [], []
        current_return, current_peak = 0.0, float('-inf')
        
        for i in range(len(done_np)):
            current_return += r_np[i]
            if c_np[i] > current_peak:
                current_peak = c_np[i]
                
            if done_np[i] == 1.0:
                traj_returns.append(current_return)
                traj_peak_costs.append(current_peak)
                current_return, current_peak = 0.0, float('-inf')
                
        if current_return != 0.0 or current_peak != float('-inf'):
            traj_returns.append(current_return)
            traj_peak_costs.append(current_peak)
            
        # --- SHIFT FOR HALFCHEETAH: Max score is ~4000, so we shift by 5000 ---
        J_val = 5000.0 - np.mean(traj_returns)

        W_val = np.mean(traj_peak_costs)
        
        J_scaled = J_val / self.beta
        W_scaled = W_val - self.persistent_eps
        
        F_t = max(J_scaled, W_scaled)
        delta_hat = J_scaled - W_scaled
        
        print(f"\n[{total_steps}] --- UPDATE START ---")
        print(f"Warm Start: {'ON (theta_star=1.0)' if self.warm_start_flag == 0 else 'OFF (Dynamic theta_star)'}")
        print(f"Rollout -> J_val (Neg Return): {J_val:.4f}, W_val (Peak Cost): {W_val:.4f}")
        print(f"Scaled  -> J_scaled: {J_scaled:.4f}, W_scaled: {W_scaled:.4f}, F_t: {F_t:.4f}, delta_hat: {delta_hat:.4f}")
        # ====================================================================

        printed_this_update = False

        for _ in range(self.K_epochs):
           
            # ====================================================================
            # 2. Update Critics & Compute Advantages (Step 2 in LaTeX)
            # ====================================================================
            adv_r, adv_c = [], []
            gae = 0
            with torch.no_grad():
                vs = self.Rcritic(s)
                vs_ = self.Rcritic(s_)
                vcs = self.Ccritic(s)
                vcs_ = self.Ccritic(s_)

                linear_layers = [l for l in self.Ccritic.children() if isinstance(l, nn.Linear)]
                reg_norm_c = torch.norm(linear_layers[-1].weight, p=2)

                cost_deltas = ((1 - self.gamma) * c + self.gamma * self.log_sum_exp_fn(c, (1.0 - dw) * vcs_) - vcs)  
                adv_c_full = cost_deltas.clone() 

                v_target_c = cost_deltas + vcs + self.weight_reg * reg_norm_c

                linear_layers_r = [layer for layer in self.Rcritic.children() if isinstance(layer, nn.Linear)]
                reg_norm_r = torch.norm(linear_layers_r[-1].weight, p=2)
                
                deltas = r + self.gamma * (1.0 - dw) * vs_ - vs
                
                for delta, d in zip(reversed(deltas.flatten().numpy()), reversed(done.flatten().numpy())):
                    gae = delta + self.gamma * self.lamda * gae * (1.0 - d)
                    adv_r.insert(0, gae)
                adv_r_full = torch.tensor(adv_r, dtype=torch.float).view(-1, 1)
                v_target_r = adv_r_full + vs + self.weight_reg * reg_norm_r

            for index in BatchSampler(SubsetRandomSampler(range(self.batch_size)), self.mini_batch_size, False):
                
                if self.policy_dist == "Gaussian":
                    a_logprob_now = self.actor.get_logprob_from_pre_tanh(s[index], a[index])
                    dist_entropy = self.actor.entropy(s[index])
                else:
                    dist_now = self.actor.get_dist(s[index])
                    dist_entropy = dist_now.entropy().view(-1, 1)
                    a_logprob_now = dist_now.log_prob(a[index]).view(-1, 1)

                ratios = torch.exp(a_logprob_now - a_logprob[index])

                adv_r_raw = adv_r_full[index]
                adv_c_raw = adv_c_full[index]

                # --- NEW: Capture raw stats BEFORE normalization ---
                raw_adv_r_mean_val = adv_r_raw.mean().item()
                raw_adv_r_std_val = adv_r_raw.std().item()
                raw_adv_c_mean_val = adv_c_raw.mean().item()
                raw_adv_c_std_val = adv_c_raw.std().item()
                # ---------------------------------------------------

                adv_r_raw = (adv_r_raw - adv_r_raw.mean()) / (adv_r_raw.std() + 1e-8)
                adv_c_raw = (adv_c_raw - adv_c_raw.mean()) / (adv_c_raw.std() + 1e-8)

                # ==========================================================
                # 3. Compute Branch Gradients (Step 3 in LaTeX)
                # ==========================================================
                # actor_loss_J = -(ratios * (adv_r_raw / self.beta)).mean() - self.entropy_coef * dist_entropy.mean()
                actor_loss_J = -(ratios * adv_r_raw).mean() - self.entropy_coef * dist_entropy.mean()

                self.optimizer_actor.zero_grad()
                actor_loss_J.backward(retain_graph=True)
                g_J = [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in self.actor.parameters()]

                actor_loss_W = (ratios * adv_c_raw).mean() - self.entropy_coef * dist_entropy.mean()
                self.optimizer_actor.zero_grad()
                actor_loss_W.backward()
                g_W = [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in self.actor.parameters()]

                g_J_flat = torch.cat([g.view(-1) for g in g_J])
                g_W_flat = torch.cat([g.view(-1) for g in g_W])
                
                diff = g_J_flat - g_W_flat
                dot_diff_W = torch.dot(diff, g_W_flat)
                norm_diff_sq = torch.dot(diff, diff) + 1e-8

                # ==========================================================
                # 4. Safeguarded Policy Update (Step 4 in LaTeX)
                # ==========================================================
                original_actor_weights = copy.deepcopy(self.actor.state_dict())
                mu = self.optimizer_actor.param_groups[0]['lr']
                max_backtracks = 5
                
                F_plus = 0.0
                tau = 0.0

                for backtrack_step in range(max_backtracks):
                    
                    if self.warm_start_flag == 0:
                        theta_star = 1.0 
                    else:
                        safe_norm = norm_diff_sq + 1e-8
                        raw_theta = (delta_hat - mu * dot_diff_W) / (mu * safe_norm)
                        
                        if torch.is_tensor(raw_theta):
                            theta_star = torch.clamp(raw_theta, 0.0, 1.0).item()
                        else:
                            theta_star = max(0.0, min(1.0, float(raw_theta)))

                    step_dir = -(theta_star * g_J_flat + (1.0 - theta_star) * g_W_flat)
                    theta_diff = mu * step_dir

                    tau = F_t + 1e-4

                    self.optimizer_actor.zero_grad()
                    for p, gj, gw in zip(self.actor.parameters(), g_J, g_W):
                        p.grad = theta_star * gj + (1.0 - theta_star) * gw
                        
                    if self.use_grad_clip:
                        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                    self.optimizer_actor.step()

                    if self.warm_start_flag == 0:
                        break 
                        
                    with torch.no_grad():
                        if self.policy_dist == "Gaussian":
                            new_logprob = self.actor.get_logprob_from_pre_tanh(s[index], a[index])
                        else:
                            new_dist = self.actor.get_dist(s[index])
                            new_logprob = new_dist.log_prob(a[index]).view(-1, 1)

                        new_ratios = torch.exp(new_logprob - a_logprob[index])
                        
                        ratio_diff = new_ratios - ratios
                        expected_return_increase = (ratio_diff * adv_r_raw).mean().item()
                        expected_cost_increase = (ratio_diff * adv_c_raw).mean().item()
                        
                        predicted_J_scaled = (J_val - expected_return_increase) / self.beta
                        predicted_W_scaled = (W_val + expected_cost_increase) - self.persistent_eps
                        F_plus = max(predicted_J_scaled, predicted_W_scaled)

                    if F_plus <= tau:
                        break 
                    else:
                        self.actor.load_state_dict(original_actor_weights)
                        mu = mu / 2.0 
                # ==========================================================

                # Update Critics
                v_s = self.Rcritic(s[index])
                Rcritic_loss = F.mse_loss(v_target_r[index], v_s)
                self.optimizer_Rcritic.zero_grad()
                Rcritic_loss.backward()
                if self.use_grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.Rcritic.parameters(), 0.5)
                self.optimizer_Rcritic.step()
                
                v_cs = self.Ccritic(s[index])
                Ccritic_loss = F.mse_loss(v_target_c[index], v_cs)
                self.optimizer_Ccritic.zero_grad()
                Ccritic_loss.backward()
                if self.use_grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.Ccritic.parameters(), 0.5)
                self.optimizer_Ccritic.step()

                if not printed_this_update:
                    current_std = 0.0
                    mean_grad_norm = 0.0
                    std_grad_norm = 0.0

                    if self.policy_dist == "Gaussian":
                        current_std = torch.exp(self.actor.log_std).mean().item()
                        mean_grads = [p.grad.view(-1) for n, p in self.actor.named_parameters() if 'mean_layer' in n and p.grad is not None]
                        mean_grad_norm = torch.norm(torch.cat(mean_grads)).item() if len(mean_grads) > 0 else 0.0
                        std_grad_norm = torch.norm(self.actor.log_std.grad).item() if self.actor.log_std.grad is not None else 0.0

                    # --- Create a dictionary of all important stats ---
                    self.last_diagnostics = {
                        "J_val": J_val, "W_val": W_val,
                        "J_scaled": J_scaled, "W_scaled": W_scaled,
                        "theta_star": theta_star,
                        "raw_adv_r_std": raw_adv_r_std_val,
                        "raw_adv_c_std": raw_adv_c_std_val,
                        "action_std": current_std,
                        "g_J_norm": torch.norm(g_J_flat).item(),
                        "g_W_norm": torch.norm(g_W_flat).item(),
                        "mean_grad_norm": mean_grad_norm,
                        "std_grad_norm": std_grad_norm,
                        "mu": mu,
                        "Rcritic_loss": Rcritic_loss.item(),
                        "Ccritic_loss": Ccritic_loss.item()
                    }

                    # --- Log to TensorBoard ---
                    if writer is not None:
                        for key, value in self.last_diagnostics.items():
                            writer.add_scalar(f"Diagnostics/{key}", value, global_step=total_steps)

                    # --- Print to Console ---
                    print(f"Batch Stats -> Adv_R mean: {adv_r_raw.mean().item():.4f}, Adv_C mean: {adv_c_raw.mean().item():.4f}")
                    print(f"               Raw Adv_R mean: {raw_adv_r_mean_val:.4f}, raw std: {raw_adv_r_std_val:.4f}")
                    print(f"               Raw Adv_C mean: {raw_adv_c_mean_val:.4f}, raw std: {raw_adv_c_std_val:.4f}")
                    print(f"Actor Stats -> Action Std: {current_std:.4f}")
                    print(f"               g_J mean_layer norm: {mean_grad_norm:.4f}, log_std norm: {std_grad_norm:.4f}")
                    print(f"Losses      -> R_Critic: {Rcritic_loss.item():.4f}, C_Critic: {Ccritic_loss.item():.4f}")
                    print(f"Gradients   |g_J|: {torch.norm(g_J_flat).item():.4f}, |g_W|: {torch.norm(g_W_flat).item():.4f}")
                    print(f"Step Math   -> theta_star: {theta_star:.4f}, backtracks: {backtrack_step}, final mu: {mu:.6f}")
                    
                    if self.warm_start_flag != 0:
                        print(f"Line Search -> F_plus: {F_plus:.4f} <= tau: {tau:.4f} ? {'YES (Accepted)' if F_plus <= tau else 'NO (Rejected)'}")
                    printed_this_update = True

        if self.use_lr_decay:
            self.lr_decay(total_steps)
            
        return getattr(self, 'last_diagnostics', {})


def evaluate_policy(args, env, agent, state_norm=None, reward_scaling=None):
    times = 3
    evaluate_reward = 0
    evaluate_cost = 0
    evaluate_max_cost = float("-inf")
    for _ in range(times):
        s = env.reset(seed=args.seed)[0]
        if args.use_state_norm:
            s = state_norm(s, update=False)
        done = False
        episode_reward = 0
        episode_cost = 0
        max_cost = float("-inf")
        while not done:
            a = agent.evaluate(s)
            if args.policy_dist == "Beta":
                action = 2 * (a - 0.5) * args.max_action
            else:
                action = a
            s_, r, c, truncated, terminated, info = env.step(action)
            done = truncated or terminated
            if args.use_state_norm:
                s_ = state_norm(s_, update=False)

            episode_reward += r
            episode_cost += c
            max_cost = max(max_cost, c)
            s = s_
            
        evaluate_reward += episode_reward
        evaluate_cost += episode_cost
        evaluate_max_cost = max(evaluate_max_cost, max_cost)

    return evaluate_reward / times, evaluate_cost / times, evaluate_max_cost


def save_agent(agent, save_path, state_norm=None, reward_scaling=None):
    agent.actor.save(f"{save_path}_actor")
    agent.Rcritic.save(f"{save_path}_Rcritic")
    agent.Ccritic.save(f"{save_path}_Ccritic")
    if state_norm:
        with open(f"{save_path}_state_norm", "wb") as file1:
            pickle.dump(state_norm, file1)
    if reward_scaling:
        with open(f"{save_path}_reward_scaling", "wb") as file2:
            pickle.dump(reward_scaling, file2)

def plot_eval_metrics(
    evaluate_rewards,
    evaluate_costs,
    evaluate_max_costs,
    persistent_eps,
    save=False,
    filename="eval_metrics.png",
):
    evals = list(range(1, len(evaluate_rewards) + 1))
    fig, axes = plt.subplots(3, 1, figsize=(10, 9))

    axes[0].plot(evals, evaluate_rewards, color="blue", label="Eval Reward")
    axes[0].set_xlabel("Evaluation #")
    axes[0].set_ylabel("Reward")
    axes[0].set_title("Evaluation Reward")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(evals, evaluate_max_costs, color="red", label="Eval Max Cost")
    axes[1].axhline(
        y=persistent_eps,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=f"Safety threshold ({persistent_eps})",
    )
    axes[1].set_xlabel("Evaluation #")
    axes[1].set_ylabel("Max Cost")
    axes[1].set_title("Evaluation Max Cost per Checkpoint")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(evals, evaluate_costs, color="green", label="Eval Total Cost")
    axes[2].set_xlabel("Evaluation #")
    axes[2].set_ylabel("Total Cost")
    axes[2].set_title("Evaluation Total Cost per Checkpoint")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    if save:
        plt.savefig(filename, dpi=150)
    plt.close()

            
def plot_metrics(
    episode_rewards,
    episode_costs,
    max_costs,
    save=False,
    filename="training_metrics.png",
):
    plt.figure(figsize=(10, 6))
    plt.clf()

    plt.subplot(3, 1, 1)
    plt.plot(episode_rewards, label="Total Reward", color="blue")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Total Reward per Episode")
    plt.legend()

    plt.subplot(3, 1, 2)
    plt.plot(max_costs, label="Max Cost", color="red")
    plt.xlabel("Episode")
    plt.ylabel("Max Cost")
    plt.title("Max Cost per Episode")
    plt.legend()

    plt.subplot(3, 1, 3)
    plt.plot(episode_costs, label="Total Cost", color="green")
    plt.xlabel("Episode")
    plt.ylabel("Total Cost")
    plt.title("Total Cost per Episode")
    plt.legend()

    plt.tight_layout()
    if save:
        plt.savefig(filename)
    plt.close()

def plot_diagnostics(diag_history, save=False, filename="diagnostics.png"):
    if not diag_history or len(diag_history["J_val"]) == 0:
        return
        
    fig, axes = plt.subplots(4, 2, figsize=(15, 12))
    steps = range(len(diag_history["J_val"]))

    axes[0, 0].plot(steps, diag_history["J_val"], color="blue")
    axes[0, 0].set_title("J_val (Negative Return)")

    axes[0, 1].plot(steps, diag_history["W_val"], color="red")
    axes[0, 1].set_title("W_val (Peak Cost)")

    axes[1, 0].plot(steps, diag_history["action_std"], color="purple")
    axes[1, 0].set_title("Action Standard Deviation")

    axes[1, 1].plot(steps, diag_history["theta_star"], color="orange")
    axes[1, 1].set_title("theta_star (Mixing Weight)")

    axes[2, 0].plot(steps, diag_history["g_J_norm"], color="green")
    axes[2, 0].set_title("Total |g_J| Norm")

    axes[2, 1].plot(steps, diag_history["mean_grad_norm"], color="teal")
    axes[2, 1].set_title("g_J Norm (Actor Mean Layer Only)")

    axes[3, 0].plot(steps, diag_history["std_grad_norm"], color="brown")
    axes[3, 0].set_title("g_J Norm (Actor Log-Std Only)")

    axes[3, 1].plot(steps, diag_history["raw_adv_r_std"], color="magenta")
    axes[3, 1].set_title("Raw Adv_R Std (Before Norm)")

    for ax in axes.flatten():
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save:
        plt.savefig(filename, dpi=150)
    plt.close()


def main(args, run_number):
    seed, GAMMA = args.seed, args.GAMMA

    model_dir = f"./models/{args.env}/run{run_number}/"
    data_train_dir = f"./data_train/{args.env}/run{run_number}/"
    plot_data_dir = f"./plot_data/{args.env}/run{run_number}/"
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(data_train_dir, exist_ok=True)
    os.makedirs(plot_data_dir, exist_ok=True)

    # --- HALFCHEETAH ENVIRONMENTS ---
    if args.env == "HalfCheetahWithPos":
        env = HalfCheetahWithPos()
        env_evaluate = HalfCheetahWithPos()
        env_reset = HalfCheetahWithPos()
    elif args.env == "HalfCheetahWithPosPerturbed":
        env = HalfCheetahWithPosPerturbed(sigma_gravity=args.sigma_gravity)
        env_evaluate = HalfCheetahWithPosPerturbed(sigma_gravity=args.sigma_gravity)
        env_reset = HalfCheetahWithPosPerturbed(sigma_gravity=args.sigma_gravity)

    env.reset(seed=seed)
    env.action_space.seed(seed)

    env_evaluate.reset(seed=seed)
    env_evaluate.action_space.seed(seed)

    env_reset.reset(seed=seed)
    env_reset.action_space.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    args.state_dim = env.observation_space.shape[0]
    args.action_dim = env.action_space.shape[0]
    args.max_action = float(env.action_space.high[0])
    args.max_episode_steps = env.max_steps
    lambda_ = args.lambda_
    b = args.baseline
    print("env={}".format(args.env))
    print("state_dim={}".format(args.state_dim))
    print("action_dim={}".format(args.action_dim))
    print("max_action={}".format(args.max_action))
    print("max_episode_steps={}".format(args.max_episode_steps))

    evaluate_num = 0
    evaluate_rewards = []
    evaluate_costs = []
    total_steps = 0
    max_value = -np.inf
    evaluate_max_costs = []

    replay_buffer = ReplayBuffer(args)
    agent = Robust_RCAC_NPG(args)

    writer = SummaryWriter(
        log_dir=f"runs/RNAC/env_{args.env}_{args.policy_dist}_run{run_number}_seed_{seed}_GAMMA_{GAMMA}"
    )

    state_norm = Normalization(shape=args.state_dim)
    if args.use_reward_norm:
        reward_norm = Normalization(shape=1)
    elif args.use_reward_scaling:
        reward_scaling = RewardScaling(shape=1, gamma=args.gamma)

    episode_rewards = []
    episode_costs = []
    episode_max_costs = []

    best_reward = float("-inf")
    best_model_path = None
    reward_offset = 0

    # Initialize dictionary to track diagnostics over time
    diag_history = {
        "J_val": [], "W_val": [], "theta_star": [], "action_std": [], 
        "g_J_norm": [], "mean_grad_norm": [], "std_grad_norm": [], "raw_adv_r_std": []
    }

    for total_steps in tqdm(range(args.max_train_steps)):
        s = env.reset()[0]
        if args.use_state_norm:
            s = state_norm(s)
        if args.use_reward_scaling:
            reward_scaling.reset()
        episode_steps = 0
        done = False

        total_reward = 0
        total_cost = 0
        max_cost = float("-inf")

        agent.beta = args.beta
        
        if total_steps > args.warm_start_episode:
            agent.warm_start_flag = 1
        else:
            agent.warm_start_flag = 0
            
        while not done:
            episode_steps += 1
            
            buffer_a, env_a, a_logprob = agent.choose_action(s)
            
            if args.policy_dist == "Beta":
                action = 2 * (env_a - 0.5) * args.max_action
            else:
                action = env_a

            if args.uncer_set == "DS":
                # Note: DS block kept for completeness but usually IPM is used.
                v_min, index = torch.tensor(float("inf")), 0
                v_candidate, index_candidate = torch.tensor(float("inf")), 0
                flag = 0
                noise_list, nexts_list, r_list, c_list = [], [], [], []
                for i in range(args.next_steps):
                    # Fallback if s_org/x_pos missing in DS logic
                    s_org = copy.deepcopy(s)
                    x_pos = 0 
                    obs = env_reset.reset(state=s_org, x_pos=x_pos)
                    s_, r, c, done, info = env_reset.step(action)
                    r_list.append(r)
                    c_list.append(c)
                    noise_list.append(info.get("noise", 0.0))
                    if args.use_state_norm:
                        s_ = state_norm(s_, update=False)
                    nexts_list.append(s_)

                    with torch.no_grad():
                        if agent.Rcritic(torch.tensor(s_, dtype=torch.float)) < v_min:
                            v_min = agent.Rcritic(torch.tensor(s_, dtype=torch.float))
                            index = i
                        if (
                            agent.Rcritic(torch.tensor(nexts_list[i], dtype=torch.float)) < v_candidate
                            and lambda_ * (agent.Ccritic(torch.tensor(s_, dtype=torch.float)) - b) < 0
                        ):
                            v_candidate = agent.Rcritic(torch.tensor(nexts_list[i], dtype=torch.float))
                            index_candidate = i
                            flag = 1
                if flag == 1:
                    index = index_candidate
                ridx = random.randint(0, args.next_steps)
                if ridx == args.next_steps:
                    ridx = index
                s_, r, c, done, info = env.step(np.concatenate((action, noise_list[ridx])))
                total_reward += r
                total_cost += c
            else:
                s_, r, c, truncated, terminated, info = env.step(action)
                done = truncated or terminated
                total_reward += r
                total_cost += c
                max_cost = max(max_cost, c)
                
            if args.use_state_norm:
                s_ = state_norm(s_)
            if args.use_reward_norm:
                r = reward_norm(r)
            elif args.use_reward_scaling:
                r = reward_scaling(r)

            if done and episode_steps != args.max_episode_steps:
                dw = True
            else:
                dw = False

            replay_buffer.store(s, buffer_a, a_logprob, r + reward_offset, c, s_, dw, done)
            s = copy.deepcopy(s_)

            if replay_buffer.count == args.batch_size:
                diags = agent.update(replay_buffer, total_steps, writer)
                
                # Append to history
                if diags:
                    for k in diag_history.keys():
                        if k in diags:
                            diag_history[k].append(diags[k])
                            
                replay_buffer.count = 0

        if total_steps % args.evaluate_freq == 0:
            evaluate_num += 1
            if not args.use_reward_scaling:
                reward_scaling = None
            if not args.use_state_norm:
                state_norm = None
            evaluate_reward, evaluate_cost, evaluate_max_cost = evaluate_policy(
                args, env_evaluate, agent, state_norm=state_norm, reward_scaling=reward_scaling,
            )
            evaluate_rewards.append(evaluate_reward)
            evaluate_costs.append(evaluate_cost)
            evaluate_max_costs.append(evaluate_max_cost)

            print(
                "evaluate_num:{} \t evaluate_reward:{} \t evaluate_cost:{} \t evaluate_max_cost:{}".format(
                    evaluate_num, evaluate_reward, evaluate_cost, evaluate_max_cost
                )
            )
            plot_eval_metrics(
                evaluate_rewards, evaluate_costs, evaluate_max_costs,
                persistent_eps=args.persistent_eps, save=True,
                filename=f"{plot_data_dir}/eval_metrics.png",
            )

            # --- NEW: Plot and save diagnostics ---
            plot_diagnostics(diag_history, save=True, filename=f"{plot_data_dir}/diagnostics.png")
            for k, v in diag_history.items():
                np.save(f"{data_train_dir}/diag_{k}.npy", np.array(v))

            writer.add_scalar("step_rewards_{}".format(args.env), evaluate_rewards[-1], global_step=total_steps)
            np.save(f"{data_train_dir}/RNAC_{args.policy_dist}_env_{args.env}_seed_{seed}_GAMMA_{GAMMA}_rewards.npy", np.array(evaluate_rewards))
            np.save(f"{data_train_dir}/RNAC_{args.policy_dist}_env_{args.env}_seed_{seed}_GAMMA_{GAMMA}_costs.npy", np.array(evaluate_costs))
            np.save(f"{data_train_dir}/RNAC_{args.policy_dist}_env_{args.env}_seed_{seed}_GAMMA_{GAMMA}_costs.npy", np.array(evaluate_max_cost))

            if evaluate_reward > best_reward and evaluate_max_cost <= args.persistent_eps:
                best_reward = evaluate_reward
                best_model_path = f"{model_dir}/Best_RCAC"
                print(f"New best model found! Saving model with reward: {evaluate_reward} and max cost: {evaluate_max_cost}")

                if args.use_reward_scaling and args.use_state_norm:
                    save_agent(agent, best_model_path, state_norm, reward_scaling)
                elif args.use_reward_scaling:
                    save_agent(agent, best_model_path, state_norm=None, reward_scaling=reward_scaling)
                elif args.use_state_norm:
                    save_agent(agent, best_model_path, state_norm)
                else:
                    save_agent(agent, best_model_path)

        episode_rewards.append(total_reward)
        episode_costs.append(total_cost)
        episode_max_costs.append(max_cost)  
        np.save(f"{plot_data_dir}/episode_rewards.npy", episode_rewards)
        np.save(f"{plot_data_dir}/episode_max_costs.npy", episode_max_costs)
        plot_metrics(
            episode_rewards, episode_costs, episode_max_costs,
            save=True, filename=f"{plot_data_dir}/training_metrics.png",
        )

    np.save(f"{data_train_dir}/evaluate_rewards.npy", evaluate_rewards)
    np.save(f"{data_train_dir}/evaluate_costs.npy", evaluate_costs)
    np.save(f"{data_train_dir}/evaluate_max_costs.npy", evaluate_max_costs)

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Hyperparameters Setting for RNAC")
    # --- CHANGED DEFAULT ENV TO HALFCHEETAH ---
    parser.add_argument("--env", type=str, default="HalfCheetahWithPosPerturbed", help="Environment name")
    parser.add_argument("--uncer_set", type=str, default="IPM", help="DS/IPM")
    parser.add_argument("--next_steps", type=int, default=2, help="Number of next states")
    parser.add_argument("--random_steps", type=int, default=int(25e3), help="Uniformlly sample action within random steps")
    parser.add_argument("--max_train_steps", type=int, default=int(16e3), help="Maximum number of training steps")
    parser.add_argument("--evaluate_freq", type=float, default=1e2, help="Evaluate the policy every 'evaluate_freq' steps")
    parser.add_argument("--save_freq", type=int, default=20, help="Save frequency")
    parser.add_argument("--policy_dist", type=str, default="Gaussian", help="Beta or Gaussian or Discrete")
    parser.add_argument("--batch_size", type=int, default=2048, help="Batch size")
    parser.add_argument("--mini_batch_size", type=int, default=128, help="Minibatch size")
    parser.add_argument("--hidden_width", type=int, default=64, help="The number of neurons in hidden layers of the neural network")
    parser.add_argument("--lr_a", type=float, default=1e-3, help="Learning rate of actor")
    parser.add_argument("--lr_c", type=float, default=1e-3, help="Learning rate of critic")
    parser.add_argument("--lr_cost", type=float, default=5e-4, help="Learning rate of critic")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor 0.99")
    parser.add_argument("--lamda", type=float, default=0.95, help="GAE parameter 0.95")
    parser.add_argument("--epsilon", type=float, default=0.2, help="PPO clip parameter")
    parser.add_argument("--persistent_eps", type=float, default=0.1, help="Persistent Safety Perturbation")
    parser.add_argument("--K_epochs", type=int, default=10, help="PPO parameter")
    parser.add_argument("--use_adv_norm", type=bool, default=True, help="Trick 1:advantage normalization")
    parser.add_argument("--use_state_norm", type=bool, default=False, help="Trick 2:state normalization")
    parser.add_argument("--use_reward_norm", type=bool, default=False, help="Trick 3:reward normalization")
    parser.add_argument("--use_reward_scaling", type=bool, default=False, help="Trick 4:reward scaling")
    parser.add_argument("--entropy_coef", type=float, default=0.01, help="Trick 5: policy entropy")
    parser.add_argument("--use_lr_decay", type=bool, default=True, help="Trick 6:learning rate Decay")
    parser.add_argument("--use_grad_clip", type=bool, default=True, help="Trick 7: Gradient clip")
    parser.add_argument("--use_orthogonal_init", type=bool, default=True, help="Trick 8: orthogonal initialization")
    parser.add_argument("--set_adam_eps", type=float, default=True, help="Trick 9: set Adam epsilon=1e-5")
    parser.add_argument("--use_tanh", type=float, default=True, help="Trick 10: tanh activation function")
    parser.add_argument("--adaptive_alpha", type=float, default=False, help="Trick 11: adaptive entropy regularization")
    parser.add_argument("--weight_reg", type=float, default=0.001, help="Regularization for weight of critic")
    parser.add_argument("--seed", type=int, default=2, help="seed 2, 5, 7, 11, 17")
    parser.add_argument("--GAMMA", type=str, default="0", help="file name")
    parser.add_argument("--baseline", type=int, default=9, help="baseline")
    parser.add_argument("--lambda_", type=int, default=50, help="lambda")
    
    # --- CHANGED DEFAULT BETA TO 11000.0 FOR HALFCHEETAH ---
    parser.add_argument("--beta", type=float, default=11000.0, help="beta 11000.0")
    
    parser.add_argument("--run", type=int, default=5, help="run_number")
    parser.add_argument("--warm_start_flag", type=int, default=0, help="warm_start_flag")
    parser.add_argument("--warm_start_episode", type=int, default=500, help="warm_start_episode")
    
    # --- CHANGED TO SIGMA_GRAVITY FOR HALFCHEETAH ---
    parser.add_argument("--sigma_gravity", type=float, default=0.0, help="gravity perturbation")
    
    args = parser.parse_args()
    
    if not os.path.exists("./models"):
        os.makedirs("./models")
    if not os.path.exists("./data_train"):
        os.makedirs("./data_train")

    print("run=", args.run, "seed=", args.seed, "env=", args.env,  "k_epochs", args.K_epochs)

    main(args, run_number=args.run)
