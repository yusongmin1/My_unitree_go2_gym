"""Left/right symmetry data augmentation for Go2 CTS (ported from go2_rl_lab ``Go2Symmetry``).

Mirrors observations / actions across the robot sagittal plane and appends the mirrored
samples to each PPO mini-batch. Layouts follow ``Go2_Cts.compute_observations``:

- obs (45): command(3) | ang_vel(3) | gravity(3) | dof_pos(12) | dof_vel(12) | actions(12)
- privileged (226): lin_vel(3) | dof_acc(12) | torques(12) | foot_force_xyz(4x3) | heights(nx*ny)
- critic (271): obs | privileged
- history: num_obs_hist x obs
"""

import torch

# Joint order FL, FR, RL, RR x (hip, thigh, calf)
JOINT_PERM = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
JOINT_SIGN = [-1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1]
FOOT_PERM = [1, 0, 3, 2]


class _Mirror:
    """Mirror a flat feature vector with an index permutation and per-index signs."""

    def __init__(self, segments, device):
        perm, sign = [], []
        for seg_perm, seg_sign in segments:
            offset = len(perm)
            perm.extend(offset + p for p in seg_perm)
            sign.extend(seg_sign)
        self.dim = len(perm)
        self.perm = torch.tensor(perm, dtype=torch.long, device=device)
        self.sign = torch.tensor(sign, dtype=torch.float, device=device)

    def __call__(self, x):
        return x.index_select(-1, self.perm) * self.sign


def _vector(signs):
    return list(range(len(signs))), list(signs)


def _joints():
    return JOINT_PERM, JOINT_SIGN


def _feet_xyz():
    perm, sign = [], []
    for foot in FOOT_PERM:
        perm.extend(foot * 3 + k for k in range(3))
        sign.extend([1, -1, 1])
    return perm, sign


def _height_grid(nx, ny):
    # meshgrid(x, y) 'ij' flatten: index = i * ny + j, y mirrored -> j' = ny - 1 - j
    perm = [i * ny + (ny - 1 - j) for i in range(nx) for j in range(ny)]
    return perm, [1] * (nx * ny)


def _concat(*segments):
    perm, sign = [], []
    for seg_perm, seg_sign in segments:
        offset = len(perm)
        perm.extend(offset + p for p in seg_perm)
        sign.extend(seg_sign)
    return perm, sign


class Go2CtsSymmetry:
    """Append mirrored teacher/student samples to CTS mini-batches."""

    num_aug = 2

    def __init__(self, num_obs, num_privileged_obs, num_critic_obs, num_history_obs,
                 height_grid=(17, 11), device="cpu"):
        obs_seg = _concat(
            _vector([1, -1, -1]),   # command: vx, vy, wz
            _vector([-1, 1, -1]),   # base ang vel
            _vector([1, -1, 1]),    # projected gravity
            _joints(),              # dof_pos
            _joints(),              # dof_vel
            _joints(),              # actions
        )
        priv_seg = _concat(
            _vector([1, -1, 1]),    # base lin vel
            _joints(),              # dof_acc
            _joints(),              # torques
            _feet_xyz(),            # foot contact force xyz
            _height_grid(*height_grid),
        )
        if len(obs_seg[0]) != num_obs:
            raise ValueError(f"Symmetry obs layout has {len(obs_seg[0])} dims, env has {num_obs}.")
        if len(priv_seg[0]) != num_privileged_obs:
            raise ValueError(
                f"Symmetry privileged layout has {len(priv_seg[0])} dims, env has {num_privileged_obs}."
            )
        if num_critic_obs != num_obs + num_privileged_obs:
            raise ValueError("Symmetry expects critic obs = obs + privileged obs.")
        if num_history_obs % num_obs != 0:
            raise ValueError("Symmetry expects history obs to be stacked obs frames.")

        self.mirror_obs = _Mirror([obs_seg], device)
        self.mirror_priv = _Mirror([priv_seg], device)
        self.mirror_critic = _Mirror([obs_seg, priv_seg], device)
        self.mirror_hist = _Mirror([obs_seg] * (num_history_obs // num_obs), device)
        self.mirror_act = _Mirror([_joints()], device)
        self.act_perm = self.mirror_act.perm

    def _augment_segment(self, obs, priv, critic, actions, history, old_mu, old_sigma):
        return (
            torch.cat([obs, self.mirror_obs(obs)], dim=0),
            torch.cat([priv, self.mirror_priv(priv)], dim=0),
            torch.cat([critic, self.mirror_critic(critic)], dim=0),
            torch.cat([actions, self.mirror_act(actions)], dim=0),
            torch.cat([history, self.mirror_hist(history)], dim=0),
            torch.cat([old_mu, self.mirror_act(old_mu)], dim=0),
            torch.cat([old_sigma, old_sigma.index_select(-1, self.act_perm)], dim=0),
        )

    @staticmethod
    def _repeat_segment(value):
        return torch.cat([value, value], dim=0)

    def augment_batch(self, sample, teacher_samples):
        """Return a CTS sample tuple ordered [teacher, teacher_mirror, student, student_mirror]."""
        (
            obs, priv, critic, actions, history,
            target_values, advantages, returns,
            old_log_prob, old_mu, old_sigma,
            hid_states, masks,
        ) = sample
        t = slice(0, teacher_samples)
        s = slice(teacher_samples, None)

        mirrored = [
            self._augment_segment(obs[seg], priv[seg], critic[seg], actions[seg], history[seg],
                                  old_mu[seg], old_sigma[seg])
            for seg in (t, s)
        ]
        repeated = [
            torch.cat([self._repeat_segment(v[t]), self._repeat_segment(v[s])], dim=0)
            for v in (target_values, advantages, returns, old_log_prob)
        ]
        obs, priv, critic, actions, history, old_mu, old_sigma = (
            torch.cat([teacher_part, student_part], dim=0)
            for teacher_part, student_part in zip(*mirrored)
        )
        target_values, advantages, returns, old_log_prob = repeated
        return (
            obs, priv, critic, actions, history,
            target_values, advantages, returns,
            old_log_prob, old_mu, old_sigma,
            hid_states, masks,
        )

    def original_mask(self, teacher_samples, student_samples, device):
        """True for non-mirrored samples in an augmented batch."""
        mask = torch.zeros((teacher_samples + student_samples) * self.num_aug, dtype=torch.bool, device=device)
        mask[:teacher_samples] = True
        start = teacher_samples * self.num_aug
        mask[start:start + student_samples] = True
        return mask
