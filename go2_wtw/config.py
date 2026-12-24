from mjlab.managers.metrics_manager import MetricsTermCfg
import torch
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg as Event, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg as Obs
from mjlab.managers.reward_manager import RewardTermCfg as Reward
from mjlab.managers.termination_manager import TerminationTermCfg as End
from mjlab.scene import SceneCfg
from mjlab.sim import SimulationCfg, MujocoCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig
from . import EXPERIMENT, LEGS, HISTORY
from .robot import robot, sensors


def base_env(play=False):
    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            entities={"robot": robot(play)}, sensors=sensors(),
            terrain=TerrainEntityCfg(terrain_type="plane"), num_envs=1 if play else 4096, extent=2.0),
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


def gravity_offset(env, env_ids):
    # MuJoCo-Warp shares the gravity vector across parallel worlds.
    g = env.sim.model.opt.gravity[0]
    g.uniform_(-1., 1.)
    g[2] -= 9.81


@requires_model_fields("geom_solref")
def foot_damping(env, env_ids, asset_cfg):
    # Vary contact damping ratio as a proxy for restitution in MuJoCo.
    ids = env.scene["robot"].data.indexing.geom_ids[asset_cfg.geom_ids]
    ratio = torch.empty(env.num_envs, 1, device=env.device).uniform_(.7, 1.)
    env.sim.model.geom_solref[:, ids, 1] = ratio


def training_events():
    feet = SceneEntityCfg("robot", geom_names=tuple(f"{leg}_foot_collision" for leg in LEGS))
    return {
        "gravity": Event(func=gravity_offset, mode="interval", is_global_time=True,
                         interval_range_s=(4., 4.)),
        "foot_damping": Event(func=foot_damping, mode="startup", params={"asset_cfg": feet}),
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


def make_env(play=False):
    from .command import MoBCfg
    from . import objectives as obj
    cfg = base_env(play)
    if not play:
        cfg.events.update(training_events())
    cfg.commands = {"mob": MoBCfg(resampling_time_range=(4., 4.), training=not play)}
    cfg.actions = {"position": JointPositionActionCfg(
        entity_name="robot", actuator_names=(".*",), use_default_offset=True,
        scale={".*hip_joint": .125, ".*thigh_joint": .25, ".*calf_joint": .25})}
    cfg.observations = {
        "actor": ObservationGroupCfg(terms={"history": Obs(
            func=obj.frame, params={"noise": not play}, history_length=HISTORY)}),
        "critic": ObservationGroupCfg(terms={"state": Obs(func=obj.critic)}),
    }
    cfg.terminations = {"time": End(func=mdp.time_out, time_out=True),
                        "fall": End(func=obj.fallen)}
    cfg.rewards = {"mob": Reward(func=obj.MoBReward, weight=1.)}
    cfg.metrics = {name: MetricsTermCfg(func=obj.metric, params={"index": i})
                   for i, name in enumerate(("linear", "yaw", "swing_force", "stance_vel"))}
    cfg.metrics["grid_coverage"] = MetricsTermCfg(func=obj.coverage)
    return cfg


def make_runner():
    from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(class_name="go2_wtw.learning:Actor", hidden_dims=(512, 256, 128),
            activation="elu", obs_normalization=False, distribution_cfg={
                "class_name": "GaussianDistribution", "init_std": .65,
                "std_type": "log", "std_range": (.05, 1.)}),
        critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(class_name="go2_wtw.learning:AdaptivePPO",
            value_loss_coef=1., use_clipped_value_loss=True, clip_param=.2,
            entropy_coef=.01, num_learning_epochs=5, num_mini_batches=4,
            learning_rate=.001, schedule="adaptive", gamma=.99, lam=.95,
            desired_kl=.01, max_grad_norm=1.),
        experiment_name=EXPERIMENT, logger="tensorboard", upload_model=False,
        clip_actions=5., save_interval=250, num_steps_per_env=21, max_iterations=30000,
    )
