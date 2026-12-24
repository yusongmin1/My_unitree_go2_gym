"""Least-squares AMP on consecutive proprioceptive frames, trained alongside PPO."""
import torch
from torch import nn
from rsl_rl.algorithms import PPO
from .agile_data import expert_pairs, STYLE_DIM
from .objectives import cmd


class AgilePPO(PPO):
    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        alg = PPO.construct_algorithm(obs, env, cfg, device)
        if alg.is_multi_gpu:
            raise ValueError("Use a single GPU for the Go2 AMP discriminator")
        term = cmd(env.unwrapped)
        alg.skill = term.cfg.skill
        alg.guided = term.cfg.guided
        alg.dt = env.unwrapped.step_dt
        alg.expert = expert_pairs(alg.skill, device)
        alg.disc = nn.Sequential(nn.Linear(2*STYLE_DIM, 256), nn.ELU(), nn.Linear(256, 128),
                                 nn.ELU(), nn.Linear(128, 1)).to(device)
        alg.disc_opt = torch.optim.AdamW(alg.disc.parameters(), lr=2e-4)
        alg.scale = torch.tensor(([.15]*3 + [1.]*15 + [.1]*12 + [3.]*12)*2, device=device)
        alg.samples = []
        return alg

    def process_env_step(self, obs, rewards, dones, extras):
        before = self.transition.observations["critic"][:, :STYLE_DIM]
        after = obs["critic"][:, :STYLE_DIM]
        pair = torch.cat((before, after), 1) * self.scale
        score = self.disc(pair).squeeze(1)
        valid = ~dones.bool()
        style = (1 - .25*(score - 1).square()).clamp_min(0.) * valid
        self.samples.append((pair, valid, style))
        super().process_env_step(obs, rewards + 8*self.dt*style, dones, extras)

    def update(self):
        stats = super().update()
        samples, valid, rewards = (torch.cat(xs) for xs in zip(*self.samples))
        self.samples.clear()
        samples = samples[valid]
        if not len(samples):
            return stats
        losses = []
        for _ in range(4):
            def sample(bank, size):
                return bank[torch.randint(len(bank), (size,), device=self.device)]
            n = min(len(samples), 4096)
            fake = sample(samples, n)
            demo = torch.cat([sample(bank, max(n//2, 1)) for bank in self.expert])
            real = (demo * self.scale).requires_grad_()
            pos, neg = self.disc(real), self.disc(fake)
            grad = torch.autograd.grad(pos.sum(), real, create_graph=True)[0]
            loss = .5*((pos-1).square().mean() + (neg+1).square().mean())
            loss = loss + 5*grad.square().sum(1).mean()
            self.disc_opt.zero_grad()
            loss.backward()
            self.disc_opt.step()
            losses.append(loss.detach())
        stats.update(amp_loss=torch.stack(losses).mean().item(), style=rewards.mean().item())
        return stats

    def save(self):
        return dict(super().save(), version=3, skill=self.skill, guided=self.guided,
                    discriminator=self.disc.state_dict(), disc_optimizer=self.disc_opt.state_dict())

    def load(self, loaded_dict, load_cfg, strict):
        contract = (loaded_dict.get("version"), loaded_dict.get("skill"), loaded_dict.get("guided"))
        if contract != (3, self.skill, self.guided):
            raise ValueError("Checkpoint skill or reference mode does not match this Go2 task")
        if load_cfg is None or load_cfg.get("optimizer"):
            self.disc.load_state_dict(loaded_dict["discriminator"])
            self.disc_opt.load_state_dict(loaded_dict["disc_optimizer"])
        return super().load(loaded_dict, load_cfg, strict)
