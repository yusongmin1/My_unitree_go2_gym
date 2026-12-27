from mjlab.tasks.registry import register_mjlab_task
from . import HIM_TASK, NOREF_HIM_TASK, NOREF_TASK, TASK
from .agile import agile_env, agile_runner
from .agile_data import TASKS
from .config import make_env, make_runner
from .noref import make_noref, noref_runner
from .runner import StandRunner

register_mjlab_task(task_id=TASK, env_cfg=make_env(), play_env_cfg=make_env(play=True),
                    rl_cfg=make_runner(), runner_cls=StandRunner)
register_mjlab_task(task_id=HIM_TASK, env_cfg=make_env(him=True),
                    play_env_cfg=make_env(play=True, him=True),
                    rl_cfg=make_runner(him=True), runner_cls=StandRunner)
for him, task_id in ((False, NOREF_TASK), (True, NOREF_HIM_TASK)):
    register_mjlab_task(task_id=task_id, env_cfg=make_noref(him=him),
                        play_env_cfg=make_noref(play=True, him=him),
                        rl_cfg=noref_runner(him), runner_cls=StandRunner)

for skill, task_id in TASKS.items():
    register_mjlab_task(task_id=task_id, env_cfg=agile_env(skill),
                        play_env_cfg=agile_env(skill, play=True),
                        rl_cfg=agile_runner(skill), runner_cls=StandRunner)
