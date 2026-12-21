from pathlib import Path
import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from . import LEGS


def spec():
    return mujoco.MjSpec.from_file(str(Path(__file__).with_name("xmls") / "go2.xml"))


def robot():
    foot = "[FR][LR]_foot_collision"
    return EntityCfg(
        spec_fn=spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0., 0., .313),
            joint_pos={".*hip_joint": 0., ".*thigh_joint": .82, ".*calf_joint": -1.64},
            joint_vel={".*": 0.},
        ),
        collisions=(CollisionCfg(
            geom_names_expr=(".*_collision",), contype=1, conaffinity=1,
            condim={foot: 3, ".*_collision": 1}, priority={foot: 1, ".*": 0},
            friction={foot: (.85,)}, solref=(.01, 1.),
        ),),
        articulation=EntityArticulationInfoCfg(
            soft_joint_pos_limit_factor=.94,
            actuators=(
                BuiltinPositionActuatorCfg(
                    target_names_expr=(".*hip_joint", ".*thigh_joint"),
                    stiffness=45., damping=1.5, effort_limit=23.5, armature=.01),
                BuiltinPositionActuatorCfg(
                    target_names_expr=(".*calf_joint",),
                    stiffness=55., damping=2., effort_limit=45., armature=.02),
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
        contact("body_ground", ("base.*_collision", ".*_(hip|thigh|calf[12])_collision")),
    )
