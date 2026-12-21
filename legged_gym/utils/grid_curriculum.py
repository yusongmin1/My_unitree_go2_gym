"""Grid Adaptive Curriculum from Rapid Locomotion via RL (Improbable-AI / RLvRL).

Source: https://github.com/Improbable-AI/rapid-locomotion-rl
(mini_gym/envs/base/curriculum.py)
"""

import numpy as np


def is_met(scale, l2_err, threshold):
    return (l2_err / scale) < threshold


def key_is_met(metric_cache, config, ep_len, target_key, env_id, threshold):
    # metric_cache[target_key][env_id] / ep_len
    scale = 1
    l2_err = 0
    return is_met(scale, l2_err, threshold)


class Curriculum:
    def set_to(self, low, high, value=1.0):
        inds = np.logical_and(
            self.grid >= low[:, None],
            self.grid <= high[:, None]
        ).all(axis=0)

        self.weights[inds] = value

    def __init__(self, seed, **key_ranges):
        self.rng = np.random.RandomState(seed)

        self.cfg = cfg = {}
        for key, v_range in key_ranges.items():
            cfg[key] = np.linspace(*v_range)

        self.bin_sizes = {key: arr[1] - arr[0] for key, arr in cfg.items()}

        self._raw_grid = np.stack(np.meshgrid(*cfg.values(), indexing='ij'))
        self.keys = [*key_ranges.keys()]
        self.grid = self._raw_grid.reshape([len(self.keys), -1])
        # self.grid = np.stack([params.flatten() for params in raw_grid])

        self._l = l = len(self.grid[0])
        self.ls = {key: len(self.cfg[key]) for key in self.cfg.keys()}

        self.weights = np.zeros(l)
        self.indices = np.arange(l)

    def __len__(self):
        return self._l

    def __getitem__(self, *keys):
        pass

    def update(self, **kwargs):
        # bump the envelop if
        pass

    def sample_bins(self, batch_size):
        """default to uniform over positive-weight cells"""
        wsum = float(self.weights.sum())
        if wsum <= 0:
            inds = self.rng.choice(self.indices, batch_size)
        else:
            inds = self.rng.choice(self.indices, batch_size, p=self.weights / wsum)
        return self.grid.T[inds], inds

    def sample_uniform_from_cell(self, centroids):
        bin_sizes = np.asarray([*self.bin_sizes.values()], dtype=np.float64)
        half = bin_sizes / 2
        return self.rng.uniform(centroids - half, centroids + half)

    def sample(self, batch_size):
        """Vectorized cell-uniform sample (avoids Python per-row loop)."""
        centroids, inds = self.sample_bins(batch_size)
        bin_sizes = np.asarray([*self.bin_sizes.values()], dtype=np.float64)
        half = bin_sizes / 2
        samples = self.rng.uniform(centroids - half, centroids + half)
        return samples, inds


class SumCurriculum(Curriculum):
    def __init__(self, seed, **kwargs):
        super().__init__(seed, **kwargs)

        self.success = np.zeros(len(self))
        self.trials = np.zeros(len(self))

    def update(self, bin_inds, l1_error, threshold):
        is_success = l1_error < threshold
        self.success[bin_inds[is_success]] += 1
        self.trials[bin_inds] += 1

    def success_rates(self, *keys):
        s_rate = self.success / (self.trials + 1e-6)
        s_rate = s_rate.reshape(list(self.ls.values()))
        marginals = tuple(i for i, key in enumerate(self.keys) if key not in keys)
        if marginals:
            return s_rate.mean(axis=marginals)
        return s_rate


class RewardThresholdCurriculum(Curriculum):
    def __init__(self, seed, **kwargs):
        super().__init__(seed, **kwargs)

        self.episode_reward_lin = np.zeros(len(self))
        self.episode_reward_ang = np.zeros(len(self))
        self.episode_lin_vel_raw = np.zeros(len(self))
        self.episode_ang_vel_raw = np.zeros(len(self))
        self.episode_duration = np.zeros(len(self))

    def get_local_bins(self, bin_inds, range=0.1):
        """Return (K, L) adjacency mask without materializing ``.repeat`` copies.

        Original RLvRL used ``grid.repeat`` which for 8k envs × 54k bins allocates
        multi-GB temporaries and tanks collection FPS.
        """
        if len(bin_inds) == 0:
            return np.zeros((0, self._l), dtype=bool)
        # self.grid: (D, L); bin centers: (D, K) → broadcast to (D, K, L)
        centers = self.grid[:, bin_inds, None]  # (D, K, 1)
        g = self.grid[:, None, :]              # (D, 1, L)
        return ((g >= centers - range) & (g <= centers + range)).all(axis=0)

    def update(self, bin_inds, lin_vel_rewards, ang_vel_rewards, lin_vel_threshold, ang_vel_threshold, local_range=0.5):
        self.episode_reward_lin[bin_inds] = lin_vel_rewards
        self.episode_reward_ang[bin_inds] = ang_vel_rewards

        is_success = (lin_vel_rewards > lin_vel_threshold) & (ang_vel_rewards > ang_vel_threshold)
        success_bins = np.unique(bin_inds[is_success])
        if len(success_bins) == 0:
            return
        self.weights[success_bins] = np.clip(self.weights[success_bins] + 0.2, 0, 1)
        # OR-reduce adjacency over unique successes (one (K,L) pass, K ≪ batch)
        adj = self.get_local_bins(success_bins, range=local_range)
        neighbor = np.any(adj, axis=0)
        self.weights[neighbor] = np.clip(self.weights[neighbor] + 0.2, 0, 1)

    def log(self, bin_inds, lin_vel_raw=None, ang_vel_raw=None, episode_duration=None):
        self.episode_lin_vel_raw[bin_inds] = lin_vel_raw.cpu().numpy()
        self.episode_ang_vel_raw[bin_inds] = ang_vel_raw.cpu().numpy()
        self.episode_duration[bin_inds] = episode_duration.cpu().numpy()


