# On-policy runner for Go2_PIE (parkour_mjlab PIE logic).

import time
import os
from collections import deque
import statistics

from torch.utils.tensorboard import SummaryWriter
import torch

from rsl_rl.algorithms import PPO_PIE
from rsl_rl.modules import ActorCriticPIE
from rsl_rl.env import VecEnv

# terrain.idx → 文件名（与 Go2_PIE_Config 注释一致）
_TERRAIN_NAMES = {
    0: "smooth_slope",
    1: "rough_slope",
    2: "stairs_down",
    3: "stairs_up",
    4: "discrete",
    5: "gap",
    6: "step_stone",
    7: "dual_step_stone",
    8: "single_step_stone",
    9: "bridge",
    10: "hurdle",
    11: "ramp",
    12: "half_stairs_025",
    13: "half_stairs_030",
    14: "rough",
    15: "corridor",
}

# 固定机位：就在出生点旁边，看向出生点（不跟拍、不拉远）
_CAM_FOV_DEG = 70.0
_CAM_OFFSET = (-2.5, -2.5, 1.8)


class PIERunner:
    def __init__(self, env: VecEnv, train_cfg, log_dir=None, device="cpu"):
        self.cfg = train_cfg["runner"]
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env

        if self.env.num_privileged_obs is not None:
            num_critic_obs = self.env.num_privileged_obs
        else:
            num_critic_obs = self.env.num_obs

        depth_shape = tuple(self.env.cfg.camera.output_hw)
        # (C, H, W) with C = image_nums
        depth_chw = (
            int(self.env.cfg.camera.image_nums or 1),
            int(depth_shape[0]),
            int(depth_shape[1]),
        )
        history_dim = self.env.cfg.env.num_history_obs
        height_map_dim = int(self.env.cfg.env.num_height_map)
        foot_dim = int(self.env.cfg.env.num_foot_clearance)
        if num_critic_obs != self.env.num_obs + 3 + height_map_dim:
            print(
                f"[PIERunner] critic dim={num_critic_obs}, expected "
                f"{self.env.num_obs}+3+{height_map_dim}="
                f"{self.env.num_obs + 3 + height_map_dim}"
            )

        actor_critic = ActorCriticPIE(
            self.env.num_obs,
            num_critic_obs,
            self.env.num_actions,
            history_dim=history_dim,
            depth_shape=depth_chw,
            velocity_dim=3,
            height_map_dim=height_map_dim,
            foot_dim=foot_dim,
            **self.policy_cfg,
        ).to(self.device)
        actor_critic.init_hidden(self.env.num_envs, self.device)

        self.alg = PPO_PIE(actor_critic, device=self.device, **self.alg_cfg)
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]
        self.record_interval = int(self.cfg.get("record_interval", 0) or 0)
        self.record_width = int(self.cfg.get("record_width", 1280))
        self.record_height = int(self.cfg.get("record_height", 720))
        # 录制用 viewer（训练仍 --headless）。env camera 实测画不出其它 env 的机器人。
        self._record_cam = None
        self._record_cam_env = 0
        self._use_viewer_record = True

        depth_flat = depth_chw[0] * depth_chw[1] * depth_chw[2]
        self.alg.init_storage(
            self.env.num_envs,
            self.num_steps_per_env,
            [self.env.num_obs],
            [num_critic_obs],
            [history_dim],
            [depth_flat],
            [3],
            [height_map_dim],
            [foot_dim],
            [self.env.num_obs],
            [self.env.num_actions],
        )

        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0

        self.env.reset()

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if self.log_dir is not None and self.writer is None:
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        obs, obs_hist, depth = self.env.get_observations()
        privileged_obs, pie_targets = self.env.get_privileged_observations()
        critic_obs = privileged_obs if privileged_obs is not None else obs
        obs = obs.to(self.device)
        critic_obs = critic_obs.to(self.device)
        obs_hist = obs_hist.to(self.device)
        depth = depth.to(self.device)
        velocity_target = pie_targets["velocity"].to(self.device)
        height_target = pie_targets["height"].to(self.device)
        foot_target = pie_targets["foot"].to(self.device)
        self.alg.actor_critic.train()

        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(
            self.env.num_envs, dtype=torch.float, device=self.device
        )
        cur_episode_length = torch.zeros(
            self.env.num_envs, dtype=torch.float, device=self.device
        )

        tot_iter = self.current_learning_iteration + num_learning_iterations
        for it in range(self.current_learning_iteration, tot_iter):
            start = time.time()
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    actions = self.alg.act(
                        obs,
                        critic_obs,
                        obs_hist,
                        depth,
                        velocity_target,
                        height_target,
                        foot_target,
                    )
                    (
                        obs,
                        privileged_obs,
                        obs_hist,
                        depth,
                        pie_targets,
                        rewards,
                        dones,
                        infos,
                    ) = self.env.step(actions)
                    critic_obs = privileged_obs if privileged_obs is not None else obs
                    obs = obs.to(self.device)
                    critic_obs = critic_obs.to(self.device)
                    obs_hist = obs_hist.to(self.device)
                    depth = depth.to(self.device)
                    velocity_target = pie_targets["velocity"].to(self.device)
                    height_target = pie_targets["height"].to(self.device)
                    foot_target = pie_targets["foot"].to(self.device)
                    successor = pie_targets["successor"].to(self.device)
                    rewards = rewards.to(self.device)
                    dones = dones.to(self.device)
                    self.alg.process_env_step(rewards, dones, infos, successor)

                    if self.log_dir is not None:
                        if "episode" in infos:
                            ep_infos.append(infos["episode"])
                        cur_reward_sum += rewards
                        cur_episode_length += 1
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(
                            cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist()
                        )
                        lenbuffer.extend(
                            cur_episode_length[new_ids][:, 0].cpu().numpy().tolist()
                        )
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0

                stop = time.time()
                collection_time = stop - start
                start = stop
                self.alg.compute_returns(critic_obs)

            (
                mean_value_loss,
                mean_surrogate_loss,
                mean_entropy_loss,
                mean_auxiliary,
            ) = self.alg.update()
            stop = time.time()
            learn_time = stop - start
            if self.log_dir is not None:
                self.log(locals())
            self.current_learning_iteration = it
            if it % self.save_interval == 0:
                self.save(os.path.join(self.log_dir, "model_{}.pt".format(it)))
            # 训练现场录制：全量并行机器人，每种地形一个回合
            if (
                self.record_interval > 0
                and self.log_dir is not None
                and it % self.record_interval == 0
            ):
                try:
                    self._record_terrain_videos(it)
                except Exception as e:
                    print(f"[PIERunner] record failed at iter {it}: {e}")
                # 录制会推进 env；刷新观测，继续下一轮采集
                obs, obs_hist, depth = self.env.get_observations()
                privileged_obs, pie_targets = self.env.get_privileged_observations()
                critic_obs = privileged_obs if privileged_obs is not None else obs
                obs = obs.to(self.device)
                critic_obs = critic_obs.to(self.device)
                obs_hist = obs_hist.to(self.device)
                depth = depth.to(self.device)
                velocity_target = pie_targets["velocity"].to(self.device)
                height_target = pie_targets["height"].to(self.device)
                foot_target = pie_targets["foot"].to(self.device)
                self.alg.actor_critic.train()
            ep_infos.clear()

        self.current_learning_iteration = tot_iter
        self.save(
            os.path.join(
                self.log_dir, "model_{}.pt".format(self.current_learning_iteration)
            )
        )

    # ------------------------------------------------------------------
    # 训练中按地形录视频
    # 训练保持 --headless；录制时临时 create_viewer（否则拍不到其它 env 的机器人）
    # ------------------------------------------------------------------
    def _ensure_record_camera(self):
        try:
            from isaacgym import gymapi
        except ImportError:
            print("[PIERunner] isaacgym 不可用，跳过录制")
            return False
        env = self.env
        if getattr(env, "graphics_device_id", -1) < 0:
            print(
                "[PIERunner] graphics_device_id<0，无法录屏。"
                "请保持 env.keep_graphics_in_headless=True"
            )
            return False
        if self._use_viewer_record:
            if env.viewer is None:
                props = gymapi.CameraProperties()
                props.width = self.record_width
                props.height = self.record_height
                props.horizontal_fov = float(_CAM_FOV_DEG)
                env.viewer = env.gym.create_viewer(env.sim, props)
                if env.viewer is None:
                    print("[PIERunner] create_viewer 失败，需要 DISPLAY")
                    return False
                print(
                    f"[PIERunner] 录制用临时 viewer {self.record_width}x{self.record_height} "
                    f"(训练仍 headless={env.headless})",
                    flush=True,
                )
            return True
        if self._record_cam is not None:
            return True
        if not hasattr(env, "envs") or len(env.envs) == 0:
            return False
        props = gymapi.CameraProperties()
        props.width = self.record_width
        props.height = self.record_height
        props.horizontal_fov = float(_CAM_FOV_DEG)
        props.enable_tensors = False
        self._record_cam_env = 0
        cam = env.gym.create_camera_sensor(env.envs[0], props)
        if cam is None or (isinstance(cam, int) and cam < 0):
            print(f"[PIERunner] create_camera_sensor 失败 handle={cam!r}")
            return False
        self._record_cam = cam
        return True

    def _set_record_camera_lookat(self, target_world, cam_world):
        """世界坐标对准出生点。"""
        from isaacgym import gymapi
        import numpy as np

        env = self.env
        target = np.asarray(target_world, dtype=np.float64).reshape(3)
        cam = np.asarray(cam_world, dtype=np.float64).reshape(3)
        if self._use_viewer_record:
            env.gym.viewer_camera_look_at(
                env.viewer,
                None,
                gymapi.Vec3(float(cam[0]), float(cam[1]), float(cam[2])),
                gymapi.Vec3(float(target[0]), float(target[1]), float(target[2])),
            )
        else:
            env.gym.set_camera_location(
                self._record_cam,
                env.envs[self._record_cam_env],
                gymapi.Vec3(float(cam[0]), float(cam[1]), float(cam[2])),
                gymapi.Vec3(float(target[0]), float(target[1]), float(target[2])),
            )

    def _terrain_fixed_camera(self, terrain_origin):
        """机位钉在出生点旁，看向出生点。"""
        import numpy as np

        origin = np.asarray(terrain_origin, dtype=np.float64).reshape(3)
        look = origin + np.array([0.0, 0.0, 0.35], dtype=np.float64)
        cam = origin + np.array([-0.5, -2.8, 3.2], dtype=np.float64)
        return look, cam

    def _grab_record_frame(self, tmp_png=None):
        """抓帧 → BGR。"""
        from isaacgym import gymapi
        import numpy as np
        import cv2

        env = self.env
        if env.device != "cpu":
            env.gym.fetch_results(env.sim, True)
        env.gym.step_graphics(env.sim)
        if self._use_viewer_record:
            env.gym.draw_viewer(env.viewer, env.sim, True)
            if tmp_png is None:
                return None
            env.gym.write_viewer_image_to_file(env.viewer, tmp_png)
            return cv2.imread(tmp_png)
        env.gym.render_all_camera_sensors(env.sim)
        rgba = env.gym.get_camera_image(
            env.sim,
            env.envs[self._record_cam_env],
            self._record_cam,
            gymapi.IMAGE_COLOR,
        )
        if rgba is None:
            return None
        img = np.frombuffer(rgba, dtype=np.uint8).reshape(
            self.record_height, self.record_width, 4
        )
        return img[:, :, :3][:, :, ::-1].copy()

    def _active_terrain_ids(self):
        props = list(getattr(self.env.cfg.terrain, "terrain_proportions", []) or [])
        active = [i for i, p in enumerate(props) if p > 0]
        if not active:
            return []
        if hasattr(self.env, "env_class"):
            present = set(int(x) for x in self.env.env_class.unique().tolist())
            return [i for i in active if i in present]
        return active

    def _pack_swarm_on_terrain(self, terrain_idx: int):
        """1024 只全部堆到该地形同一出生点（几乎重合），一起开爬。

        Returns:
            (env_ids, terrain_origin_xyz) 或 (空tensor, None)
        """
        import numpy as np
        from isaacgym import gymtorch

        env = self.env
        tt = env.terrain.terrain_type  # [rows, cols]
        cols = [int(c) for c in np.unique(np.where(tt == int(terrain_idx))[1])]
        if not cols:
            empty = torch.zeros(0, device=env.device, dtype=torch.long)
            return empty, None
        mid_level = int(tt.shape[0] // 2)
        col = cols[len(cols) // 2]
        ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
        env.terrain_levels[ids] = mid_level
        env.terrain_types[ids] = col
        env.env_origins[ids] = env.terrain_origins[mid_level, col]
        if hasattr(env, "env_class"):
            env.env_class[ids] = int(terrain_idx)
        env.reset_idx(ids)

        origin = env.terrain_origins[mid_level, col].detach().cpu().numpy()
        # 全部堆在同一出生点附近（半径 ~0.6m 一坨），镜头能看见成群机器人
        n = int(ids.numel())
        ang = torch.rand(n, device=env.device) * (2.0 * 3.14159265)
        rad = torch.sqrt(torch.rand(n, device=env.device)) * 0.6
        env.root_states[ids, 0] = env.env_origins[ids, 0] + rad * torch.cos(ang)
        env.root_states[ids, 1] = env.env_origins[ids, 1] + rad * torch.sin(ang)
        env.root_states[ids, 2] = env.env_origins[ids, 2] + 0.35
        env.root_states[ids, 7:13] = 0.0
        env.gym.set_actor_root_state_tensor(
            env.sim, gymtorch.unwrap_tensor(env.root_states)
        )
        return ids, origin

    def _record_terrain_videos(self, it: int):
        import cv2
        import numpy as np

        if not self._ensure_record_camera():
            return
        out_root = os.path.join(self.log_dir, "videos", f"iter{it:05d}")
        os.makedirs(out_root, exist_ok=True)
        tmp_png = os.path.join(out_root, "_frame.png")
        terrain_ids = self._active_terrain_ids()
        if not terrain_ids:
            print("[PIERunner] 无激活地形可录，跳过")
            return

        env = self.env
        fps = max(1, int(round(1.0 / env.dt)))
        ep_len = min(int(env.max_episode_length), 400)
        print(
            f"[PIERunner] 录制 iter={it} viewer={self._use_viewer_record} | "
            f"terrains={[_TERRAIN_NAMES.get(t, t) for t in terrain_ids]} | "
            f"num_envs={env.num_envs} | ep_len={ep_len}",
            flush=True,
        )

        ac = self.alg.actor_critic
        if ac.memory_hidden is not None:
            ac.memory_hidden = ac.memory_hidden.detach().clone()
        hidden_backup = (
            ac.memory_hidden.detach().clone() if ac.memory_hidden is not None else None
        )
        was_training = ac.training
        ac.eval()

        _orig_render = env.render

        def _safe_render(sync_frame_time=True):
            # 避免临时 viewer 被关时 step()->render 直接 sys.exit
            if env.viewer is not None:
                if env.device != "cpu":
                    env.gym.fetch_results(env.sim, True)
                env.gym.poll_viewer_events(env.viewer)

        if self._use_viewer_record:
            env.render = _safe_render

        try:
            with torch.inference_mode():
                for tid in terrain_ids:
                    name = _TERRAIN_NAMES.get(tid, f"type{tid}")
                    out_mp4 = os.path.join(out_root, f"{name}.mp4")

                    swarm_ids, terrain_origin = self._pack_swarm_on_terrain(tid)
                    if swarm_ids.numel() == 0 or terrain_origin is None:
                        print(
                            f"[PIERunner] skip {name}: 当前无机器人在此地形",
                            flush=True,
                        )
                        continue
                    if hasattr(ac, "reset"):
                        mask = torch.zeros(env.num_envs, device=self.device)
                        mask[swarm_ids] = 1.0
                        ac.reset(mask)

                    n_swarm = int(swarm_ids.numel())
                    look, cam_pos = self._terrain_fixed_camera(terrain_origin)
                    self._set_record_camera_lookat(look, cam_pos)

                    pos_xy = env.root_states[:, :2]
                    oxy = env.env_origins[swarm_ids[0], :2]
                    dist = torch.norm(pos_xy - oxy.unsqueeze(0), dim=1)
                    n_near = int((dist < 1.5).sum().item())
                    print(
                        f"[PIERunner] >>> {name}: swarm={n_swarm} "
                        f"near_spawn(<1.5m)={n_near} "
                        f"look=({look[0]:.1f},{look[1]:.1f},{look[2]:.1f}) "
                        f"cam=({cam_pos[0]:.1f},{cam_pos[1]:.1f},{cam_pos[2]:.1f})",
                        flush=True,
                    )

                    writer = None
                    n_frames = 0
                    try:
                        frame0 = self._grab_record_frame(tmp_png)
                        if frame0 is not None:
                            h, w = frame0.shape[:2]
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            writer = cv2.VideoWriter(out_mp4, fourcc, fps, (w, h))
                            if not writer.isOpened():
                                raise RuntimeError(f"VideoWriter 打开失败: {out_mp4}")
                            writer.write(frame0)
                            n_frames += 1
                            cv2.imwrite(
                                os.path.join(out_root, f"{name}_spawn.png"), frame0
                            )

                        for step in range(ep_len):
                            obs, obs_hist, depth = env.get_observations()
                            actions, new_h = ac.act_inference(
                                obs.to(self.device),
                                obs_hist.to(self.device),
                                depth.to(self.device),
                            )
                            if ac.memory_hidden is not None:
                                ac.memory_hidden.copy_(new_h)
                            (
                                obs,
                                privileged_obs,
                                obs_hist,
                                depth,
                                pie_targets,
                                rewards,
                                dones,
                                infos,
                            ) = env.step(actions)
                            if hasattr(ac, "reset"):
                                ac.reset(dones.to(self.device))

                            frame = self._grab_record_frame(tmp_png)
                            if frame is not None:
                                if writer is None:
                                    h, w = frame.shape[:2]
                                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                                    writer = cv2.VideoWriter(
                                        out_mp4, fourcc, fps, (w, h)
                                    )
                                    if not writer.isOpened():
                                        raise RuntimeError(
                                            f"VideoWriter 打开失败: {out_mp4}"
                                        )
                                writer.write(frame)
                                n_frames += 1
                    finally:
                        if writer is not None:
                            writer.release()

                    print(
                        f"[PIERunner] 已保存 {out_mp4} ({n_frames} frames, swarm={n_swarm})",
                        flush=True,
                    )
        finally:
            env.render = _orig_render
            if hidden_backup is not None:
                ac.memory_hidden = hidden_backup
            if was_training:
                ac.train()
            if os.path.isfile(tmp_png):
                try:
                    os.remove(tmp_png)
                except OSError:
                    pass

    def log(self, locs, width=80, pad=35):
        self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]

        ep_string = ""
        if locs["ep_infos"]:
            for key in locs["ep_infos"][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs["ep_infos"]:
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                if "terrain" in key:
                    self.writer.add_scalar("Terrain/" + key, value, locs["it"])
                else:
                    self.writer.add_scalar("Episode/" + key, value, locs["it"])
                ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""

        mean_std = self.alg.actor_critic.std.mean()
        fps = int(
            self.num_steps_per_env
            * self.env.num_envs
            / (locs["collection_time"] + locs["learn_time"])
        )

        self.writer.add_scalar("Loss/value_function", locs["mean_value_loss"], locs["it"])
        self.writer.add_scalar("Loss/surrogate", locs["mean_surrogate_loss"], locs["it"])
        self.writer.add_scalar("Loss/entropy", locs["mean_entropy_loss"], locs["it"])
        for name, value in locs["mean_auxiliary"].items():
            self.writer.add_scalar(f"Loss/pie_{name}", value, locs["it"])
        self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, locs["it"])
        self.writer.add_scalar("Policy/mean_noise_std", mean_std.item(), locs["it"])
        self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
        self.writer.add_scalar("Perf/collection time", locs["collection_time"], locs["it"])
        self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])
        if len(locs["rewbuffer"]) > 0:
            self.writer.add_scalar(
                "Train/mean_reward", statistics.mean(locs["rewbuffer"]), locs["it"]
            )
            self.writer.add_scalar(
                "Train/mean_episode_length",
                statistics.mean(locs["lenbuffer"]),
                locs["it"],
            )

        aux = locs["mean_auxiliary"]
        aux_str = " ".join("{}={:.4f}".format(k, v) for k, v in aux.items())
        title = " Learning iteration {}/{} ".format(
            locs["it"],
            self.current_learning_iteration + locs["num_learning_iterations"],
        )
        log_string = (
            f"{'#' * width}\n"
            f"{title:=^{width}}\n"
            f"{'Computation:':>{pad}} {fps:.0f} steps/s "
            f"(collection: {locs['collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"
            f"{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"
            f"{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"
            f"{'Entropy:':>{pad}} {locs['mean_entropy_loss']:.4f}\n"
            f"{'PIE aux:':>{pad}} {aux_str}\n"
            f"{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"
        )
        if len(locs["rewbuffer"]) > 0:
            log_string += (
                f"{'Mean reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"
                f"{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n"
            )
        log_string += ep_string
        log_string += (
            f"{'-' * width}\n"
            f"{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"
            f"{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"
            f"{'Total time:':>{pad}} {self.tot_time:.2f}s\n"
        )
        print(log_string)

    def save(self, path, infos=None):
        torch.save(
            {
                "model_state_dict": self.alg.actor_critic.state_dict(),
                "optimizer_state_dict": self.alg.optimizer.state_dict(),
                "iter": self.current_learning_iteration,
                "infos": infos,
            },
            path,
        )

    def load(self, path, load_optimizer=True):
        loaded = torch.load(path, map_location=self.device)
        self.alg.actor_critic.load_state_dict(loaded["model_state_dict"])
        if load_optimizer:
            self.alg.optimizer.load_state_dict(loaded["optimizer_state_dict"])
        # 文件名 model_XXXX.pt 优先；旧 ckpt 里 iter 字段可能一直是 0
        import re

        m = re.search(r"model_(\d+)\.pt$", os.path.basename(path))
        file_iter = int(m.group(1)) if m else None
        ckpt_iter = int(loaded.get("iter", 0) or 0)
        self.current_learning_iteration = (
            file_iter if file_iter is not None and file_iter >= ckpt_iter else ckpt_iter
        )
        return loaded.get("infos")

    def get_inference_policy(self, device=None):
        self.alg.actor_critic.eval()
        if device is not None:
            self.alg.actor_critic.to(device)

        def policy(obs, obs_hist, depth):
            actions, _ = self.alg.actor_critic.act_inference(obs, obs_hist, depth)
            return actions

        return policy
