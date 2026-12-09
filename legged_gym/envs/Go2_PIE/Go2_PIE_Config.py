from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

class Go2_PIE_Cfg_Yu( LeggedRobotCfg ):
    class env:
        # PIE: 45 proprio + 10-frame history + depth depth; critic uses clean proprio+vel+height
        frame_stack = 1
        num_envs = 4096
        num_single_obs = 45
        num_observations = int(frame_stack * num_single_obs)
        # critic: clean_obs(45) + lin_vel(3) + height_map(198) = 246 (mjlab PIE)
        num_height_map = 198
        num_foot_clearance = 4
        single_num_privileged_obs = 45 + 3 + 198  # 246
        num_privileged_obs = single_num_privileged_obs
        num_obs_hist = 10  # PIE paper / mjlab
        num_history_obs = num_obs_hist * num_single_obs
        num_actions = 12
        episode_length_s = 20
        env_spacing = 3.
        send_timeouts = True
        # headless 训练仍保留 GPU graphics，供 runner 里 camera 录屏（record_interval>0）
        keep_graphics_in_headless = True
        # PIE aux target scales
        foot_clearance_max = 0.6
        height_scan_max_distance = 5.0  # scale height target like mjlab (1/max_distance)

    class terrain:
        mesh_type = 'trimesh'
        horizontal_scale = 0.05
        vertical_scale = 0.005
        border_size = 10
        curriculum = True
        static_friction = 1.0
        dynamic_friction = 1.0
        restitution = 0.
        measure_heights = True
        measured_points_x = [-0.85, -0.75, -0.65, -0.55, -0.45, -0.35, -0.25, -0.15, -0.05,
                             0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
        measured_points_y = [-0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5]
        selected = False
        terrain_kwargs = None
        max_init_terrain_level = 5
        terrain_length = 10.
        terrain_width = 4.
        num_rows = 10
        num_cols = 10
        # 只保留: 5 gap / 10 hurdle / 11 ramp / 12~13 上下楼梯 / 14 rough
        # rough=0.10，其余五类平分 0.90 → 各 0.18
        terrain_proportions = [0.0, 0.0, 0.0, 0.0, 0.0,
                               0.18, 0.0, 0.0, 0.0, 0.0, 0.18, 0.18,
                               0.18, 0.18,
                               0.10]
        add_roughness = True
        height = [0.01, 0.04]
        downsampled_scale = 0.2
        slope_treshold = 0.75

    class commands:
        curriculum = True
        max_curriculum = 1.0
        num_commands = 4
        resampling_time = 10.
        heading_command = True
        rough_terrain_id = 14
        class ranges:
            lin_vel_x = [0.0, 1.0]
            lin_vel_y = [0.0, 0.0]
            ang_vel_yaw = [-1.0, 1.0]
            heading = [-3.14, 3.14]

    class init_state( LeggedRobotCfg.init_state ):
        pos = [0.0, 0.0, 0.35] # x,y,z [m]
        rot = [0.0, 0.0, 0.0, 1.0] # x,y,z,w [quat]
        lin_vel = [0.0, 0.0, 0.0]  # x,y,z [m/s]
        ang_vel = [0.0, 0.0, 0.0]  # x,y,z [rad/s]
        default_joint_angles = { # = target angles [rad] when action = 0.0

            'FL_hip_joint': 0.1,   # [rad]
            'RL_hip_joint': 0.1,   # [rad]
            'FR_hip_joint': -0.1 ,  # [rad]
            'RR_hip_joint': -0.1,   # [rad]

            'FL_thigh_joint': 0.8,     # [rad]
            'RL_thigh_joint': 1.0,#1.,   # [rad]
            'FR_thigh_joint': 0.8,     # [rad]
            'RR_thigh_joint': 1.0,#1.,   # [rad]

            'FL_calf_joint': -1.5,   # [rad]
            'RL_calf_joint': -1.5,    # [rad]
            'FR_calf_joint': -1.5,  # [rad]
            'RR_calf_joint': -1.5,    # [rad]
        }

    class control( LeggedRobotCfg.control ):
        # PD Drive parameters:
        control_type = 'P'
        stiffness = {'joint': 20.}  # [N*m/rad]
        damping = {'joint': 0.5}     # [N*m*s/rad]
        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = 0.25
        # decimation: Number of control action updates @ sim DT per policy DT
        decimation = 4
    class asset:
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/go2/urdf/go2.urdf'
        name = "go2"
        foot_name = "foot"
        penalize_contacts_on = ["thigh", "calf","base","Head"]  # base 已 terminate，勿再叠加重罚
        terminate_after_contacts_on = ["base"]
        disable_gravity = False
        collapse_fixed_joints = True
        fix_base_link = False
        default_dof_drive_mode = 3
        self_collisions = 0
        replace_cylinder_with_capsule = True
        flip_visual_attachments = True
        density = 0.001
        angular_damping = 0.
        linear_damping = 0.
        max_angular_velocity = 1000.
        max_linear_velocity = 1000.
        armature = 0.0
        armature_hip = 0.0044813859138
        armature_calf = 0.01
        thickness = 0.01

    class domain_rand:
        randomize_friction = True
        friction_range = [0.2, 1.25]
        randomize_restitution = True
        restitution_range = [0.0, 0.5]
        push_robots = True
        push_interval_s = 8  # mjlab 6~8s
        max_push_vel_xy = 0.4
        max_push_ang_vel = 0.6
        randomize_base_mass = True
        added_base_mass_range = [-1, 2]
        randomize_link_mass = True
        multiplied_link_mass_range = [0.9, 1.1]
        randomize_base_com = True
        added_base_com_range = [-0.03, 0.03]
        randomize_pd_gains = True
        stiffness_multiplier_range = [0.9, 1.1]
        damping_multiplier_range = [0.9, 1.1]
        torque_multiplier_range = [0.8, 1.2]
        randomize_motor_zero_offset = True
        motor_zero_offset_range = [-0.015, 0.015]
        disturbance = False
        disturbance_range = [-30.0, 30.0]
        disturbance_interval = 8
        delay = True

    class rewards:
        soft_dof_pos_limit = 0.9
        soft_dof_vel_limit = 0.95
        soft_torque_limit = 0.95
        class scales:
            tracking_lin_vel = 1.5
            tracking_ang_vel = 0.5
            lin_vel_z = -2.0
            ang_vel_xy = -0.05
            orientation = -0.2         # 与 DreamWaQ 同：奖励直立（见 _reward_orientation）
            dof_acc = -2.5e-7
            joint_power = -2.0e-5
            collision = -1.0           # 原 -10 导致不敢迈步
            action_rate = -0.01
            dof_pos_limits = -2.0
            hip_pos = -0.05
            base_height = -2.0         # 原 -0.2 太弱，趴着几乎不亏
        only_positive_rewards = False
        tracking_sigma = 0.25
        base_height_target = 0.38      # 原 0.27 过低，会鼓励蹲/趴
        max_contact_force = 120.
        clearance_height_target = -0.20

    class normalization:
        class obs_scales:
            lin_vel = 2.0
            ang_vel = 0.25
            dof_pos = 1.0
            dof_vel = 0.05
            height_measurements = 5.0
        clip_observations = 100.
        clip_actions = 100.
        contact_force_range = [0.0, 50.0]

    class noise:
        add_noise = True
        noise_level = 1.0
        class noise_scales:
            # Obs layout (mjlab PIE): ang_vel, gravity, cmd, dof_pos, dof_vel, actions
            ang_vel = 0.2
            gravity = 0.05
            dof_pos = 0.01
            dof_vel = 1.5
            lin_vel = 0.1
            height_measurements = 0.1

    class camera:
        # proof-loco vision: render 48x27, crop 2px 四边 → 23x44, 2 帧深度栈
        camera_type = 'warp'
        use_camera = True
        use_lidar = False
        image_nums = 2
        crop_left = 2
        crop_right = 2
        crop_top = 2
        crop_bottom = 2
        output_hw = [23, 44]  # H, W after crop
        noise_gaussian = 0.03
        noise_dropout = 0.1
        normalize = True
        near_clip = 0.1
        far_clip = 2.0  # proof-loco depth_range
        update_interval = 5
        width = 48
        height = 27
        horizontal_fov_deg = 87.0
        calculate_depth = True
        # proof-loco D435-ish mount (~30 deg pitch)
        offset_translation = [0.335, 0.015, 0.088]
        offset_rotation_deg = [0.0, 30.0, 0.0]
        offset_trans_rand = [[-0.01, -0.01, -0.01], [0.01, 0.01, 0.01]]
        offset_rot_rand = [[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]]

    class viewer:
        ref_env = 0
        pos = [10, 0, 6]
        lookat = [11., 5, 3.]

    class sim:
        dt = 0.005
        substeps = 1
        gravity = [0., 0., -9.81]
        up_axis = 1
        class physx:
            num_threads = 10
            solver_type = 1
            num_position_iterations = 4
            num_velocity_iterations = 0
            contact_offset = 0.01
            rest_offset = 0.0
            bounce_threshold_velocity = 0.5
            max_depenetration_velocity = 1.0
            max_gpu_contact_pairs = 2**24
            default_buffer_size_multiplier = 10
            contact_collection = 2


class Go2_PIE_PPO_Yu(LeggedRobotCfgPPO):
    seed = 1
    runner_class_name = 'PIERunner'

    class policy:
        init_noise_std = 1.0
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
        activation = 'elu'
        # Estimator (proof-loco style): prop MLP + depth CNN → concat → GRU
        prop_latent_dim = 32
        prop_encoder_dims = [128, 64]
        cnn_latent_dim = 32
        cnn_projection_dims = [128]
        map_latent_dim = 16
        vae_latent_dim = 16
        memory_hidden_dim = 128
        memory_num_layers = 1
        successor_decoder_dims = [64, 128]
        height_decoder_dims = [64, 128]
        # proof-loco CNN: channels [4,1], k=3,s=1, pad=0, LayerNorm, ReLU, flatten
        output_channels = [4, 1]
        kernel_size = [3, 3]
        stride = [1, 1]
        padding = 0
        cnn_activation = 'relu'

    class algorithm:
        value_loss_coef = 1.0
        use_clipped_value_loss = True
        clip_param = 0.2
        entropy_coef = 0.01
        num_learning_epochs = 5
        num_mini_batches = 4
        learning_rate = 1.e-3
        schedule = 'adaptive'
        gamma = 0.99
        lam = 0.95
        desired_kl = 0.01
        max_grad_norm = 1.0
        # PIE aux (mjlab rl_cfg)
        auxiliary_loss_coef = 1.0
        velocity_loss_coef = 1.0
        foot_clearance_loss_coef = 1.0
        height_reconstruction_loss_coef = 1.0
        successor_loss_coef = 1.0
        kl_loss_coef = 4.0

    class runner:
        policy_class_name = "ActorCriticPIE"
        algorithm_class_name = "PPO_PIE"
        num_steps_per_env = 24
        run_name = ''
        experiment_name = 'go2_pie'
        save_interval = 50
        max_iterations = 1000000
        resume = False
        load_run = -1
        checkpoint = -1
        resume_path = None
        # 训练中按地形录视频：每隔 N iter，对每种激活地形录 1 个 episode（全量并行机器人场景）
        # 0 = 关闭。headless 下用 gym camera sensor，无需 play。
        record_interval = 0
        record_width = 1280
        record_height = 720
