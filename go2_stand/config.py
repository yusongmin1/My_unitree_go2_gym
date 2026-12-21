from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg as Obs
from mjlab.managers.reward_manager import RewardTermCfg as Reward
from mjlab.managers.termination_manager import TerminationTermCfg as End
from mjlab.scene import SceneCfg
from mjlab.sim import SimulationCfg, MujocoCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig
from . import EXPERIMENT
from .robot import robot, sensors


def base_env():
    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            entities={"robot": robot()}, sensors=sensors(),
            terrain=TerrainEntityCfg(terrain_type="plane"), num_envs=2048, extent=2.0),
        sim=SimulationCfg(
            nconmax=40, njmax=320, contact_sensor_maxmatch=128,
            mujoco=MujocoCfg(timestep=.005, iterations=10, ls_iterations=20,
                             cone="elliptic", impratio=5.)),
        decimation=4, episode_length_s=16.,
        viewer=ViewerConfig(origin_type=ViewerConfig.OriginType.ASSET_BODY,
                            entity_name="robot", body_name="base_link", distance=2.2),
    )


def make_env(play=False):
    from mjlab.managers.metrics_manager import MetricsTermCfg
    from .command import ResidualActionCfg, SwitchCfg
    from . import objectives as obj

    cfg = base_env()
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
        **actor,
        "velocity": Obs(func=obj.twist),
        "contact": Obs(func=obj.contacts),
        "clearance": Obs(func=obj.clearance),
    }
    cfg.observations = {
        "actor": ObservationGroupCfg(terms=actor, concatenate_terms=True),
        "critic": ObservationGroupCfg(terms=critic, concatenate_terms=True),
    }
    cfg.terminations = {"time": End(func=mdp.time_out, time_out=True),
                        "fall": End(func=obj.fallen)}
    cfg.rewards = {
        "attitude": Reward(func=obj.pose, weight=5.),
        "height": Reward(func=obj.height, weight=1.5),
        "support": Reward(func=obj.support, weight=2.),
        "steps": Reward(func=obj.stepping, weight=3.),
        "linear": Reward(func=obj.tracking, weight=2.5, params={"angular": False}),
        "yaw": Reward(func=obj.tracking, weight=1.5, params={"angular": True}),
        "slip": Reward(func=obj.slip, weight=-.25),
        "wobble": Reward(func=obj.wobble, weight=-.045),
        "action_rate": Reward(func=mdp.action_rate_l2, weight=-.025),
        "torque": Reward(func=mdp.joint_torques_l2, weight=-.00012),
        "speed": Reward(func=mdp.joint_vel_l2, weight=-.0006),
        "hip_neutral": Reward(func=obj.hip_deviation, weight=-20.),
        "limits": Reward(func=mdp.joint_pos_limits, weight=-2.),
        "fall": Reward(func=mdp.is_terminated, weight=-35.),
    }
    cfg.metrics = {
        f"{pair}_support_steps": MetricsTermCfg(
            func=obj.achieved, params={"rear": pair == "rear"}, reduce="sum")
        for pair in ("rear", "front")
    }
    cfg.metrics["hip_abs_deg"] = MetricsTermCfg(func=obj.hip_abs_deg)
    cfg.metrics["hip_peak_deg"] = MetricsTermCfg(func=obj.hip_peak_deg, reduce="max")
    if play:
        cfg.scene.num_envs = 1
    return cfg


def make_runner():
    from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
    model = dict(hidden_dims=(256, 256, 128), activation="elu", obs_normalization=True)
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(**model, distribution_cfg={
            "class_name": "GaussianDistribution", "init_std": .55, "std_type": "log"}),
        critic=RslRlModelCfg(**model),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1., use_clipped_value_loss=True, clip_param=.2,
            entropy_coef=.004, num_learning_epochs=5, num_mini_batches=4,
            learning_rate=.0008, schedule="adaptive", gamma=.99, lam=.95,
            desired_kl=.01, max_grad_norm=1.),
        experiment_name=EXPERIMENT, logger="tensorboard", upload_model=False,
        clip_actions=3., save_interval=50, num_steps_per_env=24, max_iterations=10000,
    )
