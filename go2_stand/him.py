"""HIMLoco hybrid internal model for rsl_rl 5.x.

Ports ``HIMEstimator`` and the estimator update of ``HIMPPO`` from HIMLoco
(Long et al., "Hybrid Internal Model", ICLR 2024). The actor observation group
holds frame-major history ``(N, history, frame_dim)``, oldest frame first. The
estimator maps the whole history to a velocity estimate and a unit-norm latent.
The policy MLP sees the current frame, the velocity and the latent. PPO
gradients never reach the estimator, which trains on velocity regression plus
a SwAV-style swapped prototype loss against the next frame.
"""
from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn

from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP
from rsl_rl.utils import resolve_optimizer

VELOCITY_GROUP = "him_velocity"


@torch.no_grad()
def sinkhorn(scores, eps=.05, iters=3):
    q = torch.exp(scores / eps).T
    k, b = q.shape
    q /= q.sum()
    for _ in range(iters):
        q /= q.sum(1, keepdim=True)
        q /= k
        q /= q.sum(0, keepdim=True)
        q /= b
    return (q * b).T


class HIMEstimator(nn.Module):
    def __init__(self, history, frame_dim, num_latent=16, enc_hidden_dims=(128, 64),
                 tar_hidden_dims=(128, 64), num_prototype=32, temperature=3., activation="elu"):
        super().__init__()
        self.num_latent, self.temperature = num_latent, temperature
        self.encoder = MLP(history * frame_dim, 3 + num_latent, enc_hidden_dims, activation)
        self.target = MLP(frame_dim, num_latent, tar_hidden_dims, activation)
        self.proto = nn.Embedding(num_prototype, num_latent)

    def encode(self, history):
        parts = self.encoder(history)
        return parts[..., :3], F.normalize(parts[..., 3:], dim=-1)

    def forward(self, history):
        vel, z = self.encode(history.detach())
        return vel.detach(), z.detach()

    def loss(self, history, next_frame, velocity):
        pred, z_s = self.encode(history)
        z_t = F.normalize(self.target(next_frame), dim=-1)
        with torch.no_grad():
            self.proto.weight.copy_(F.normalize(self.proto.weight, dim=-1))
        score_s, score_t = z_s @ self.proto.weight.T, z_t @ self.proto.weight.T
        q_s, q_t = sinkhorn(score_s), sinkhorn(score_t)
        log_p_s = F.log_softmax(score_s / self.temperature, dim=-1)
        log_p_t = F.log_softmax(score_t / self.temperature, dim=-1)
        swap = -.5 * (q_s * log_p_t + q_t * log_p_s).mean()
        return F.mse_loss(pred, velocity), swap


class HIMActor(MLPModel):
    """Stochastic actor over ``[o_t, v_hat, z]`` with an embedded HIM estimator."""

    def __init__(self, obs, obs_groups, obs_set, output_dim, num_latent=16, **kwargs):
        self.num_latent = num_latent
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        self.estimator = HIMEstimator(self.history, self.frame_dim, num_latent)

    def _get_obs_dim(self, obs, obs_groups, obs_set):
        groups = obs_groups[obs_set]
        if len(groups) != 1 or obs[groups[0]].dim() != 3:
            raise ValueError(f"HIMActor expects one (N, history, dim) group, got {groups}")
        _, self.history, self.frame_dim = obs[groups[0]].shape
        return groups, self.frame_dim

    def _get_latent_dim(self):
        return self.frame_dim + 3 + self.num_latent

    def normalized_history(self, obs):
        return self.obs_normalizer(obs[self.obs_groups[0]])

    def get_latent(self, obs, masks=None, hidden_state=None):
        history = self.normalized_history(obs)
        vel, z = self.estimator(history.flatten(1))
        return torch.cat((history[:, -1], vel, z), dim=-1)

    def update_normalization(self, obs):
        if self.obs_normalization:
            self.obs_normalizer.update(obs[self.obs_groups[0]][:, -1])

    def as_jit(self):
        return _HIMExport(self)

    def as_onnx(self, verbose):
        return _HIMExport(self)


class _HIMExport(nn.Module):
    """Deterministic policy on the flattened history ``(B, history * frame_dim)``."""

    is_recurrent = False

    def __init__(self, model):
        super().__init__()
        self.history, self.frame_dim = model.history, model.frame_dim
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.encoder = copy.deepcopy(model.estimator.encoder)
        self.mlp = copy.deepcopy(model.mlp)
        self.deterministic_output = model.distribution.as_deterministic_output_module()

    def forward(self, x):
        history = self.obs_normalizer(x.reshape(-1, self.history, self.frame_dim))
        parts = self.encoder(history.flatten(1))
        z = F.normalize(parts[:, 3:], dim=-1)
        return self.deterministic_output(self.mlp(torch.cat((history[:, -1], parts[:, :3], z), -1)))

    @torch.jit.export
    def reset(self):
        pass

    def get_dummy_inputs(self):
        return (torch.zeros(1, self.history * self.frame_dim),)

    @property
    def input_names(self):
        return ["obs"]

    @property
    def output_names(self):
        return ["actions"]


class HIMPPO(PPO):
    def __init__(self, actor, critic, storage, him_learning_rate=1e-3, him_max_grad_norm=10.,
                 optimizer="adam", **kwargs):
        super().__init__(actor, critic, storage, optimizer=optimizer, **kwargs)
        estimator = self.actor.estimator
        own = {id(p) for p in estimator.parameters()}
        # PPO must not step the estimator, even with stale gradients.
        params = [p for p in self.actor.parameters() if id(p) not in own]
        self.optimizer = resolve_optimizer(optimizer)(
            params + list(self.critic.parameters()), lr=self.learning_rate)
        self.him_optimizer = torch.optim.Adam(estimator.parameters(), lr=him_learning_rate)
        self.him_max_grad_norm = him_max_grad_norm
        t, n = storage.num_transitions_per_env, storage.num_envs
        self.next_frame = torch.zeros(t, n, actor.frame_dim, device=self.device)
        self.next_velocity = torch.zeros(t, n, 3, device=self.device)
        self.valid = torch.zeros(t, n, dtype=torch.bool, device=self.device)

    def process_env_step(self, obs, rewards, dones, extras):
        step = self.storage.step
        self.next_frame[step] = obs[self.actor.obs_groups[0]][:, -1]
        self.next_velocity[step] = obs[VELOCITY_GROUP]
        # After a reset the next frame belongs to a new episode.
        self.valid[step] = ~dones.bool()
        super().process_env_step(obs, rewards, dones, extras)

    def update_estimator(self):
        actor, estimator = self.actor, self.actor.estimator
        history = self.storage.observations[actor.obs_groups[0]].flatten(0, 1)
        frames, velocity = self.next_frame.flatten(0, 1), self.next_velocity.flatten(0, 1)
        valid = self.valid.flatten().nonzero().squeeze(1)
        size = len(valid) // self.num_mini_batches
        totals = torch.zeros(2, device=self.device)
        if size == 0:
            return {"him_estimation": 0., "him_swap": 0.}
        for _ in range(self.num_learning_epochs):
            order = valid[torch.randperm(len(valid), device=self.device)]
            for i in range(self.num_mini_batches):
                idx = order[i * size:(i + 1) * size]
                with torch.no_grad():
                    h = actor.obs_normalizer(history[idx]).flatten(1)
                    f = actor.obs_normalizer(frames[idx])
                estimation, swap = estimator.loss(h, f, velocity[idx])
                self.him_optimizer.zero_grad()
                (estimation + swap).backward()
                nn.utils.clip_grad_norm_(estimator.parameters(), self.him_max_grad_norm)
                self.him_optimizer.step()
                totals += torch.stack((estimation.detach(), swap.detach()))
        totals /= self.num_learning_epochs * self.num_mini_batches
        return {"him_estimation": totals[0].item(), "him_swap": totals[1].item()}

    def update(self):
        # PPO first: the rollout's old log-probs used this estimator. Updating
        # it before PPO shifts actor inputs, inflates KL and starves the
        # adaptive learning rate. clear() only rewinds the step, data remains.
        ppo = super().update()
        return {**ppo, **self.update_estimator()}

    def save(self):
        return {**super().save(), "him_optimizer_state_dict": self.him_optimizer.state_dict()}

    def load(self, loaded_dict, load_cfg, strict):
        iteration = super().load(loaded_dict, load_cfg, strict)
        if (load_cfg is None or load_cfg.get("optimizer")) and "him_optimizer_state_dict" in loaded_dict:
            self.him_optimizer.load_state_dict(loaded_dict["him_optimizer_state_dict"])
        return iteration


def export_onnx(state, output):
    """Export a HIM checkpoint actor state to ONNX with input ``obs`` = flat history."""
    from pathlib import Path

    policy = deterministic_policy(state)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(policy, policy.get_dummy_inputs(), str(output), input_names=["obs"],
                      output_names=["actions"], opset_version=17,
                      dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}}, dynamo=False)
    return policy


def deterministic_policy(state):
    """Rebuild the mean action on flat history ``(B, history * frame_dim)`` from actor state."""
    encoder_in = state["estimator.encoder.0.weight"].shape[1]
    frame_dim = state["obs_normalizer._mean"].shape[-1]
    model = nn.Module()
    model.history, model.frame_dim = encoder_in // frame_dim, frame_dim
    model.obs_normalizer = _Normalizer(state["obs_normalizer._mean"], state["obs_normalizer._std"])
    num_latent = state["estimator.target.4.weight"].shape[0]
    model.estimator = nn.Module()
    model.estimator.encoder = MLP(encoder_in, 3 + num_latent, (128, 64))
    model.estimator.encoder.load_state_dict(
        {k[len("estimator.encoder."):]: v for k, v in state.items() if k.startswith("estimator.encoder.")})
    widths = [state[f"mlp.{i}.weight"].shape[0] for i in range(0, 100, 2) if f"mlp.{i}.weight" in state]
    model.mlp = MLP(frame_dim + 3 + num_latent, widths[-1], widths[:-1])
    model.mlp.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("mlp.")})
    model.distribution = _Identity()
    return _HIMExport(model).eval()


class _Normalizer(nn.Module):
    def __init__(self, mean, std, eps=1e-2):
        super().__init__()
        self.register_buffer("mean", mean.float())
        self.register_buffer("std", std.float())
        self.eps = eps

    def forward(self, x):
        return (x - self.mean) / (self.std + self.eps)


class _Identity:
    @staticmethod
    def as_deterministic_output_module():
        return nn.Identity()
