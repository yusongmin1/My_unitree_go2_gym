from copy import deepcopy
import torch
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg as Event, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg as Obs
from mjlab.managers.reward_manager import RewardTermCfg as Reward
from mjlab.managers.termination_manager import TerminationTermCfg as End
from mjlab.scene import SceneCfg
from mjlab.sim import SimulationCfg, MujocoCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig
from . import EXPERIMENT, LEGS
from .robot import robot, sensors


def base_env(play=False):
    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            entities={"robot": robot(play)}, sensors=sensors(),
            terrain=TerrainEntityCfg(terrain_type="plane"), num_envs=2048, extent=2.0),
        sim=SimulationCfg(
            nconmax=40, njmax=320, contact_sensor_maxmatch=128,
            mujoco=MujocoCfg(timestep=.005, iterations=10, ls_iterations=20,
                             cone="elliptic", impratio=5.)),
        decimation=4, episode_length_s=20.,
        viewer=ViewerConfig(origin_type=ViewerConfig.OriginType.ASSET_BODY,
                            entity_name="robot", body_name="trunk", distance=2.2),
    )


@requires_model_fields("actuator_gainprm", "actuator_biasprm", "actuator_forcerange")
def randomize_motors(env, env_ids, kp_range, kd_range, torque_multiplier):
    """Apply motor strength after PD saturation for Go2 position actuators."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    dr.pd_gains(env, env_ids, kp_range=kp_range, kd_range=kd_range,
                distribution="log_uniform", operation="scale")
    model = env.sim.model
    limits = env.sim.get_default_field("actuator_forcerange")
    for actuator in env.scene["robot"].actuators:
        ctrl = actuator.global_ctrl_ids
        rows = env_ids[:, None]
        strength = torch.empty((len(env_ids), len(ctrl)), device=env.device).uniform_(
            *torque_multiplier)
        # s * clip(PD, -L, L) == clip(s * PD, -sL, sL) for positive s.
        model.actuator_gainprm[rows, ctrl, 0] *= strength
        model.actuator_biasprm[rows, ctrl, 1:3] *= strength[..., None]
        model.actuator_forcerange[rows, ctrl] = limits[ctrl] * strength[..., None]


def training_events():
    feet = SceneEntityCfg("robot", geom_names=tuple(f"{leg}_foot_collision" for leg in LEGS))
    return {
        "motors": Event(func=randomize_motors, mode="startup", params={
            "kp_range": (.9, 1.1), "kd_range": (.9, 1.1), "torque_multiplier": (.9, 1.1)}),
        "trunk_mass": Event(func=dr.body_mass, mode="startup", params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk",)),
            "operation": "add", "ranges": (-1., 1.)}),
        "link_mass": Event(func=dr.body_mass, mode="startup", params={
            "asset_cfg": SceneEntityCfg("robot", body_names=(".*_(hip|thigh|calf)",)),
            "operation": "scale", "ranges": (.9, 1.1)}),
        "foot_friction": Event(func=dr.geom_friction, mode="startup", params={
            "asset_cfg": feet, "operation": "abs", "ranges": (.3, 1.2), "shared_random": True}),
        "encoder_bias": Event(func=dr.encoder_bias, mode="startup", params={
            "asset_cfg": SceneEntityCfg("robot"), "bias_range": (-.01, .01)}),
        "trunk_com": Event(func=dr.body_com_offset, mode="startup", params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk",)), "operation": "add",
            "ranges": {0: (-.025, .025), 1: (-.025, .025), 2: (-.025, .025)}}),
        "joint_reset": Event(func=mdp.reset_joints_by_offset, mode="reset", params={
            "position_range": (-.1, .1), "velocity_range": (0., 0.)}),
        "push": Event(func=mdp.push_by_setting_velocity, mode="interval",
                      interval_range_s=(4., 6.), params={"velocity_range": {
                          "x": (-.5, .5), "y": (-.5, .5), "z": (-.2, .2),
                          "roll": (-.52, .52), "pitch": (-.52, .52), "yaw": (-.78, .78)}}),
    }


def make_env(play=False, him=False):
    from mjlab.managers.metrics_manager import MetricsTermCfg
    from .command import ResidualActionCfg, SwitchCfg
    from . import objectives as obj

    cfg = base_env(play)
    if not play:
        cfg.events.update(training_events())
    cfg.commands = {"cmd": SwitchCfg(resampling_time_range=(3.2, 4.8),
                                     ramp_steps=0 if play else 48000)}
    cfg.actions = {"residual": ResidualActionCfg(
        entity_name="robot", actuator_names=(".*",), use_default_offset=False,
        scale={".*hip_joint": .055, ".*thigh_joint": .38, ".*calf_joint": .35})}
    actor = {
        "cmd": Obs(func=mdp.generated_commands, params={"command_name": "cmd"}),
        "gyro": Obs(func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"}),
        "gravity": Obs(func=mdp.projected_gravity),
        "joint_pos": Obs(func=mdp.joint_pos_rel),
        "joint_vel": Obs(func=mdp.joint_vel_rel, scale=.05),
        "last_action": Obs(func=mdp.last_action),
    }
    # Only the critic receives world-derived velocities and contact state.
    critic = {
        **deepcopy(actor),
        "velocity": Obs(func=obj.twist),
        "contact": Obs(func=obj.contacts),
        "clearance": Obs(func=obj.clearance),
    }
    for name, amplitude in (("gyro", .2), ("gravity", .05), ("joint_pos", .01),
                            ("joint_vel", .5)):
        actor[name].noise = UniformNoiseCfg(n_min=-amplitude, n_max=amplitude)
    cfg.observations = {
        "actor": ObservationGroupCfg(terms=actor, enable_corruption=not play, concatenate_terms=True),
        "critic": ObservationGroupCfg(terms=critic, enable_corruption=False, concatenate_terms=True),
    }
    if him:
        from . import HIM_HISTORY
        from .him import VELOCITY_GROUP
        # Frame-major (N, history, 51), oldest first, for the HIM estimator.
        cfg.observations["actor"].history_length = HIM_HISTORY
        cfg.observations["actor"].flatten_history_dim = False
        cfg.observations[VELOCITY_GROUP] = ObservationGroupCfg(
            terms={"velocity": Obs(func=obj.him_velocity)}, enable_corruption=False,
            concatenate_terms=True)
    cfg.terminations = {"time": End(func=mdp.time_out, time_out=True),
                        "fall": End(func=obj.fallen)}
    cfg.rewards = {
        "attitude": Reward(func=obj.pose, weight=5.),
        "height": Reward(func=obj.height, weight=1.5),
        "support": Reward(func=obj.support, weight=2.),
        "steps": Reward(func=obj.stepping, weight=3.),
        "linear": Reward(func=obj.tracking, weight=2.5, params={"angular": False}),
        "yaw": Reward(func=obj.tracking, weight=1.5, params={"angular": True}),
        "free_legs": Reward(func=obj.free_legs, weight=1.),
        "slip": Reward(func=obj.slip, weight=-.25),
        "wobble": Reward(func=obj.wobble, weight=-.045),
        "lin_vel_z": Reward(func=obj.lin_vel_z, weight=-2., params={"ramp_s": .2}),
        "action_rate": Reward(func=mdp.action_rate_l2, weight=-.025),
        "torque": Reward(func=mdp.joint_torques_l2, weight=-.00012),
        "speed": Reward(func=mdp.joint_vel_l2, weight=-.0006),
        "dof_acc": Reward(func=obj.DofAcceleration, weight=-2.5e-7),
        "hip_action_limit": Reward(func=obj.hip_action_limit, weight=-.25),
        "hip_neutral": Reward(func=obj.hip_deviation, weight=-20.),
        "stand_still": Reward(func=obj.stand_still, weight=-1.),
        "limits": Reward(func=mdp.joint_pos_limits, weight=-2.),
        "fall": Reward(func=mdp.is_terminated, weight=-35.),
    }
    cfg.metrics = {
        f"{pair}_support_steps": MetricsTermCfg(
            func=obj.achieved, params={"rear": pair == "rear"}, reduce="sum")
        for pair in ("rear", "front")
    }
    cfg.metrics["error_vel_xy"] = MetricsTermCfg(func=obj.error_vel_xy)
    cfg.metrics["error_vel_yaw"] = MetricsTermCfg(func=obj.error_vel_yaw)
    cfg.metrics["hip_clip_fraction"] = MetricsTermCfg(func=obj.hip_clip_fraction)
    cfg.metrics["hip_abs_deg"] = MetricsTermCfg(func=obj.hip_abs_deg)
    cfg.metrics["hip_peak_deg"] = MetricsTermCfg(func=obj.hip_peak_deg, reduce="max")
    if play:
        cfg.scene.num_envs = 1
    return cfg


def make_runner(him=False):
    from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
    from . import HIM_EXPERIMENT
    model = dict(hidden_dims=(256, 256, 128), activation="elu", obs_normalization=True)
    actor_class = "go2_stand.him:HIMActor" if him else "MLPModel"
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(**model, class_name=actor_class, distribution_cfg={
            "class_name": "GaussianDistribution", "init_std": .45, "std_type": "log",
            "std_range": (.08, .55)}),
        critic=RslRlModelCfg(**model),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1., use_clipped_value_loss=True, clip_param=.2,
            entropy_coef=.001, num_learning_epochs=5, num_mini_batches=4,
            learning_rate=.0008, schedule="adaptive", gamma=.99, lam=.95,
            desired_kl=.01, max_grad_norm=1.,
            class_name="go2_stand.him:HIMPPO" if him else "PPO"),
        experiment_name=HIM_EXPERIMENT if him else EXPERIMENT, logger="tensorboard", upload_model=False,
        clip_actions=3., save_interval=50, num_steps_per_env=24, max_iterations=10000,
    )
