from mjlab.tasks.registry import register_mjlab_task
from . import TASK
from .config import make_env, make_runner
from .learning import Runner

register_mjlab_task(task_id=TASK, env_cfg=make_env(), play_env_cfg=make_env(play=True),
                    rl_cfg=make_runner(), runner_cls=Runner)
