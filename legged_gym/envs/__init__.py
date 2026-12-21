from legged_gym import LEGGED_GYM_ROOT_DIR, LEGGED_GYM_ENVS_DIR

from legged_gym.envs.Go2_MoB.Go2_Jump.Go2_Jump import Go2_Jump_Robot
from legged_gym.envs.Go2_MoB.Go2_Jump.Go2_Jump_Config import Go2_Jump_Cfg_Yu,Go2_Jump_PPO_Yu


from legged_gym.envs.Go2_MoB.Go2_Trot.Go2_Trot import Go2_Trot_Robot
from legged_gym.envs.Go2_MoB.Go2_Trot.Go2_Trot_Config import Go2_Trot_Cfg_Yu,Go2_Trot_PPO_Yu

from legged_gym.envs.Go2_Stand.Go2_Stand import Go2_Stand_Robot
from legged_gym.envs.Go2_Stand.Go2_Stand_Config import Go2_Stand_Cfg_Yu, Go2_Stand_PPO_Yu

# ========== DreamwaQ 任务（纯 DreamwaQ 算法）==========
from legged_gym.envs.Go2_DreamWaQ.Go2_DreamWaQ import Go2_DreamWaQ_Robot
from legged_gym.envs.Go2_DreamWaQ.Go2_DreamWaQ_Config import Go2_DreamWaQ_Cfg_Yu, Go2_DreamWaQ_PPO_Yu

# ========== Unitree A2 DreamwaQ / CTS ==========
from legged_gym.envs.A2_DreamWaQ.A2_DreamWaQ import A2_DreamWaQ_Robot
from legged_gym.envs.A2_DreamWaQ.A2_DreamWaQ_Config import A2_DreamWaQ_Cfg_Yu, A2_DreamWaQ_PPO_Yu
from legged_gym.envs.A2_Cts.A2_Cts import A2_Cts_Robot
from legged_gym.envs.A2_Cts.A2_Cts_Config import A2_Cts_Cfg_Yu, A2_Cts_PPO_Yu

# ========== PIE 任务（从 DreamwaQ 复制，后续改造为 parkour PIE）==========
from legged_gym.envs.Go2_PIE.Go2_PIE import Go2_PIE_Robot
from legged_gym.envs.Go2_PIE.Go2_PIE_Config import Go2_PIE_Cfg_Yu, Go2_PIE_PPO_Yu

# ========== AMP + DreamwaQ 任务（AMP 判别器 + DreamwaQ 算法）==========
from legged_gym.envs.Go2_AMP_DreamWaQ.Go2_AMP_DreamWaQ import Go2_AMP_DreamWaQ_Robot
from legged_gym.envs.Go2_AMP_DreamWaQ.Go2_AMP_DreamWaQ_Config import Go2_AMP_DreamWaQ_Cfg_Yu, Go2_AMP_DreamWaQ_PPO_Yu

# ========== CTS 任务（Concurrent Teacher-Student 算法）==========
from legged_gym.envs.Go2_Cts.Go2_Cts import Go2_Cts_Robot
from legged_gym.envs.Go2_Cts.Go2_Cts_Config import Go2_Cts_Cfg_Yu, Go2_Cts_PPO_Yu

# ========== AMP + CTS 任务（AMP 判别器 + CTS 算法）==========
from legged_gym.envs.Go2_AMP_Cts.Go2_AMP_Cts import Go2_AMP_Cts_Robot
from legged_gym.envs.Go2_AMP_Cts.Go2_AMP_Cts_Config import Go2_AMP_Cts_Cfg_Yu, Go2_AMP_Cts_PPO_Yu

# ========== AMP + CTS 高速跑步（RLvRL 网格速度课程 + 粗糙 ±3cm）==========
from legged_gym.envs.Go2_AMP_Cts_Run.Go2_AMP_Cts_Run import Go2_AMP_Cts_Run_Robot
from legged_gym.envs.Go2_AMP_Cts_Run.Go2_AMP_Cts_Run_Config import (
    Go2_AMP_Cts_Run_Cfg_Yu,
    Go2_AMP_Cts_Run_PPO_Yu,
)

from legged_gym.utils.task_registry import task_registry


# ===== 标准 PPO 任务（main 原有特技任务）=====
task_registry.register( "go2_trot", Go2_Trot_Robot, Go2_Trot_Cfg_Yu(), Go2_Trot_PPO_Yu())
task_registry.register( "go2_jump", Go2_Jump_Robot, Go2_Jump_Cfg_Yu(), Go2_Jump_PPO_Yu())
task_registry.register( "go2_stand", Go2_Stand_Robot, Go2_Stand_Cfg_Yu(), Go2_Stand_PPO_Yu())

# ===== DreamwaQ 任务 =====
task_registry.register( "go2_dreamwaq", Go2_DreamWaQ_Robot, Go2_DreamWaQ_Cfg_Yu(), Go2_DreamWaQ_PPO_Yu())
task_registry.register( "a2_dreamwaq", A2_DreamWaQ_Robot, A2_DreamWaQ_Cfg_Yu(), A2_DreamWaQ_PPO_Yu())

# ===== PIE 任务（从 DreamwaQ 复制）=====
task_registry.register( "go2_pie", Go2_PIE_Robot, Go2_PIE_Cfg_Yu(), Go2_PIE_PPO_Yu())

# ===== AMP + DreamwaQ 任务 =====
task_registry.register( "go2_amp_dreamwaq", Go2_AMP_DreamWaQ_Robot, Go2_AMP_DreamWaQ_Cfg_Yu(), Go2_AMP_DreamWaQ_PPO_Yu())

# ===== CTS 任务 =====
task_registry.register( "go2_cts", Go2_Cts_Robot, Go2_Cts_Cfg_Yu(), Go2_Cts_PPO_Yu())
task_registry.register( "a2_cts", A2_Cts_Robot, A2_Cts_Cfg_Yu(), A2_Cts_PPO_Yu())

# ===== AMP + CTS 任务 =====
task_registry.register( "go2_amp_cts", Go2_AMP_Cts_Robot, Go2_AMP_Cts_Cfg_Yu(), Go2_AMP_Cts_PPO_Yu())
task_registry.register(
    "go2_amp_cts_run",
    Go2_AMP_Cts_Run_Robot,
    Go2_AMP_Cts_Run_Cfg_Yu(),
    Go2_AMP_Cts_Run_PPO_Yu(),
)

print("注册的任务:  ",task_registry.task_classes)
