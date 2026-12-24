"""Supervised adaptation from actor history, with no privileged input at inference."""
from pathlib import Path
import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP, EmpiricalNormalization
from rsl_rl.algorithms import PPO
from mjlab.rl import MjlabOnPolicyRunner
from . import HISTORY, FRAME


class Actor(MLPModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.obs_dim == HISTORY * FRAME
        self.estimator = MLP(self.obs_dim, 4, [256, 128], "elu")

    def _get_latent_dim(self):
        return self.obs_dim + 4

    def get_latent(self, obs, masks=None, hidden_state=None):
        history = obs["actor"]
        return torch.cat((history, self.estimator(history).detach()), dim=-1)


class AdaptivePPO(PPO):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.est_optimizer = torch.optim.Adam(self.actor.estimator.parameters(), lr=3e-4)

        self.returns = torch.zeros(self.storage.num_envs, device=self.device)
        self.return_stats = EmpiricalNormalization(1).to(self.device)

    def process_env_step(self, obs, rewards, dones, extras):
        self.returns.mul_(self.gamma).add_(rewards)
        self.return_stats.update(self.returns[:, None])
        self.returns.masked_fill_(dones.bool(), 0.)
        scale = self.return_stats.std.reshape(()).clamp_min(.01)
        super().process_env_step(obs, rewards / scale, dones, extras)

    def update(self):
        # Fit *after* PPO to keep the latent fixed during importance sampling.
        obs = self.storage.observations
        history = obs["actor"].flatten(0, 1)
        target = obs["critic"].flatten(0, 1)[:, -4:]
        losses = super().update()
        errors = []
        for ids in torch.randperm(len(target), device=target.device).chunk(4):
            err = (self.actor.estimator(history[ids])-target[ids]).square().mean(0)
            self.est_optimizer.zero_grad()
            err.mean().backward()
            torch.nn.utils.clip_grad_norm_(self.actor.estimator.parameters(), 1.)
            self.est_optimizer.step()
            errors.append(err.detach())
        mse = torch.stack(errors).mean(0)
        losses["velocity_rmse"] = mse[:3].mean().sqrt().item()
        losses["friction_rmse"] = mse[3].sqrt().item()
        return losses

    def save(self):
        return {**super().save(), "returns": self.return_stats.state_dict(),
                "est_optimizer": self.est_optimizer.state_dict()}

    def load(self, loaded_dict, load_cfg=None, strict=True):
        resumed = super().load(loaded_dict, load_cfg, strict)
        if load_cfg is None or load_cfg.get("optimizer"):
            if "returns" in loaded_dict:
                self.return_stats.load_state_dict(loaded_dict["returns"])
            self.est_optimizer.load_state_dict(loaded_dict["est_optimizer"])
        return resumed


class Runner(MjlabOnPolicyRunner):
    @property
    def grid(self):
        return self.env.unwrapped.command_manager.get_term("mob").grid.weights

    def save(self, path, infos=None):
        temp = Path(path).with_suffix(".partial")
        super().save(str(temp), {**(infos or {}), "grid": self.grid.cpu()})
        temp.replace(path)

    def load(self, *args, **kwargs):
        infos = super().load(*args, **kwargs)
        self.grid.copy_(infos["grid"])
        return infos
