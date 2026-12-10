# Unitree A2

Assets vendored from [unitreerobotics/unitree_ros](https://github.com/unitreerobotics/unitree_ros) `robots/a2_description/` (BSD-3-Clause).

```
urdf/a2.urdf      # Isaac Gym asset
meshes/*.STL
a2.xml            # MuJoCo robot; actuators = Isaac order FL,FR,RL,RR (qpos body-tree is FL,RL,FR,RR)
scene.xml         # flat ground
scene_stairs.xml  # short up/down stairs for sim2sim
```

PD / default pose in `A2_DreamWaQ` / `A2_Cts` follow `unitree_rl_mjlab` A2 actuators.

Sim2Sim:

```bash
python deploy_mujoco/sim2sim_a2_dreamwaq.py
python deploy_mujoco/sim2sim_a2_cts.py --terrain
```
