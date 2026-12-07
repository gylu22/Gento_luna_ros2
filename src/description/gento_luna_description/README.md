# Gento Luna description

This package contains the robot model and visualization assets for
`Gento Luna_V3.0_M6SLite_750_D405GA_Gripper`.

## Contents

- `urdf/gento_luna.urdf`: kinematic and visual robot description
- `meshes/`: STL visual and collision geometry
- `rviz/gento_luna.rviz`: RViz display configuration
- `launch/display.launch.py`: standalone model visualization
- `MJCF/Gento_Luna_V3_0_M6SLite_750_D405GA_Gripper.xml`: source model for
  MuJoCo-based workflows
- `config/world_scene.yml`: shared `base_Link` world geometry; CuRobo uses the
  cuboid collision projection and MuJoCo additionally uses dynamics/rendering
  fields

## Build and visualize

From the workspace root:

```bash
source /opt/ros/humble/setup.bash
colcon build --packages-select gento_luna_description --symlink-install
source install/setup.bash
ros2 launch gento_luna_description display.launch.py
```

For a headless description publisher (without Qt or RViz):

```bash
ros2 launch gento_luna_description display.launch.py use_gui:=false use_rviz:=false
```

## Model scope

The current URDF preserves the mass, inertia, joint limits, and geometry exported
from CAD. Hardware interfaces, `ros2_control`, simulator plugins, and sensor noise
models should be added only after their real parameters and driver contracts are
known. The high-detail STL files are currently also used for collision geometry;
simplified collision meshes are recommended before motion planning or simulation.

The world scene uses full cuboid dimensions in metres and poses in
`[x, y, z, qw, qx, qy, qz]` order. It currently defines mirrored side tables
with 1.0 m support surfaces, a front open bin, and two 60 mm test cubes resting
inside the bin.
Do not pass this neutral YAML directly to CuRobo: its extra physics fields and
list-form cuboids are converted by `gento_luna_curobo` at runtime.

The package license still needs to be selected by the project owner in
`package.xml`; it is intentionally not inferred from the CAD export.
