TASK = "Mjlab-Stand-Switch-Unitree-Go2"
LEGS = ("FL", "FR", "RL", "RR")
EXPERIMENT = "go2_stand_proprio"
ACTOR_DIM = 51
HIM_TASK = "Mjlab-Stand-Switch-HIM-Unitree-Go2"
HIM_EXPERIMENT = "go2_stand_him"
NOREF_TASK = "Mjlab-Stand-Switch-NoRef-Unitree-Go2"
NOREF_EXPERIMENT = "go2_stand_noref"
NOREF_HIM_TASK = "Mjlab-Stand-Switch-NoRef-HIM-Unitree-Go2"
NOREF_HIM_EXPERIMENT = "go2_stand_noref_him"
# Joint target = default pose + scale * action in the no-reference tasks.
NOREF_ACTION_SCALE = {".*hip_joint": .15, ".*thigh_joint": .6, ".*calf_joint": .45}
# HIMLoco history: five past frames plus the current one.
HIM_HISTORY = 6
