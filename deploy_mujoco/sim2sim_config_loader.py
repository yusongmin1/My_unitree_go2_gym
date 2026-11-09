"""
Sim2Sim 配置加载器：直接从文件路径加载配置类，绕过 legged_gym/envs/__init__.py，
避免在 sim2sim 推理时加载 isaacgym（sim2sim 只需 mujoco + torch + 配置参数）。

用法（在 sim2sim 脚本里）：
    from sim2sim_config_loader import load_cfg
    Go2_Trot_Cfg_Yu = load_cfg(
        "legged_gym/envs/Go2_MoB/Go2_Trot/Go2_Trot_Config.py",
        "Go2_Trot_Cfg_Yu",
    )
"""
import importlib.util
import sys
import os
import types
from legged_gym import LEGGED_GYM_ROOT_DIR


def _install_envs_stub():
    """给 legged_gym.envs 装一个空壳包，避免执行 envs/__init__.py。

    配置文件会 `from legged_gym.envs.base.legged_robot_config import ...`，
    Python 导入子模块前必先执行父包 __init__，而 envs/__init__.py 会
    导入全部机器人类 → isaacgym → 编译 gymtorch。sim2sim 完全不需要。
    用带 __path__ 的空模块顶替后，base 这类(命名空间)子包照常可导入，
    但 envs/__init__.py 不再执行。仅在 envs 尚未加载时生效（训练进程不受影响）。
    """
    import legged_gym  # noqa: F401 — 轻量：只定义 LEGGED_GYM_ROOT_DIR
    if 'legged_gym.envs' in sys.modules:
        return False
    stub = types.ModuleType('legged_gym.envs')
    stub.__path__ = [os.path.join(LEGGED_GYM_ROOT_DIR, 'legged_gym', 'envs')]
    stub.__package__ = 'legged_gym.envs'
    sys.modules['legged_gym.envs'] = stub
    return True


def load_cfg(config_rel_path, class_name):
    """从相对仓库根的路径加载配置类，不触发 envs/__init__.py（不导入 isaacgym）。

    Args:
        config_rel_path: 配置文件相对仓库根的路径，如 "legged_gym/envs/.../xxx_config.py"。
        class_name: 要加载的配置类名，如 "Go2_Trot_Cfg_Yu"。

    Returns:
        配置类（未实例化）。
    """
    config_abs_path = os.path.join(LEGGED_GYM_ROOT_DIR, config_rel_path)
    if not os.path.exists(config_abs_path):
        raise FileNotFoundError(f"配置文件不存在: {config_abs_path}")

    # 生成唯一模块名，避免冲突
    module_name = f"_sim2sim_cfg_{os.path.basename(config_rel_path).replace('.py', '')}"

    _install_envs_stub()

    # 直接从文件加载模块（不走包导入，不触发 envs/__init__.py）
    spec = importlib.util.spec_from_file_location(module_name, config_abs_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    if not hasattr(module, class_name):
        raise AttributeError(f"配置文件 {config_rel_path} 中没有类 {class_name}")

    return getattr(module, class_name)
