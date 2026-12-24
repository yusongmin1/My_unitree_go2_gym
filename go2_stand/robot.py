from .motion import HIP_ARMATURE, CALF_ARMATURE, OMEGA
from pathlib import Path
import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from . import LEGS


def spec():
    model = mujoco.MjSpec.from_file(str(Path(__file__).with_name("xmls") / "go2.xml"))
    # Scene attachment ignores child solver options. MujocoCfg owns them.
    defaults = mujoco.MjOption()
    model.option.cone = defaults.cone
    model.option.impratio = defaults.impratio
    return model


def robot(play=False):
    delay = 0 if play else 3
    foot = "[FR][LR]_foot_collision"
    return EntityCfg(
        spec_fn=spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0., 0., .3141),
            joint_pos={".*hip_joint": 0., ".*thigh_joint": .82, ".*calf_joint": -1.64},
            joint_vel={".*": 0.},
        ),
        collisions=(CollisionCfg(
            geom_names_expr=(".*_collision",), contype=1, conaffinity=0,
            condim={foot: 3, ".*_collision": 1}, priority={foot: 1, ".*": 0},
            friction={foot: (.6,)}, solimp={foot: (.9, .95, .023)},
        ),),
        articulation=EntityArticulationInfoCfg(
            soft_joint_pos_limit_factor=.9,
            actuators=(
                BuiltinPositionActuatorCfg(
                    target_names_expr=(".*hip_joint", ".*thigh_joint"),
                    stiffness=HIP_ARMATURE * OMEGA**2, damping=4 * HIP_ARMATURE * OMEGA, effort_limit=23.7,
                    armature=HIP_ARMATURE, delay_max_lag=delay),
                BuiltinPositionActuatorCfg(
                    target_names_expr=(".*calf_joint",),
                    stiffness=CALF_ARMATURE * OMEGA**2, damping=4 * CALF_ARMATURE * OMEGA, effort_limit=35.5,
                    armature=CALF_ARMATURE, delay_max_lag=delay),
            ),
        ),
    )


def sensors():
    def contact(name, patterns):
        return ContactSensorCfg(
            name=name,
            primary=ContactMatch(mode="geom", pattern=patterns, entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"), reduce="netforce", num_slots=1,
        )
    return (
        contact("feet", tuple(f"{leg}_foot_collision" for leg in LEGS)),
        contact("body_ground", ("(trunk|head|lidar)_collision", ".*_(hip|thigh)_collision",
                                ".*_calf_collision[12]")),
    )
