# Car Description

## Overview

This package contains a simple four-wheeled car with steerable front wheels, built as an
articulated body: a chassis, two front steering links, and four wheels. It was converted from
the `racecar.xacro` model of the MIT RACECAR simulator
([mit-racecar/racecar_simulator](https://github.com/mit-racecar/racecar_simulator)).

- `car.mochi_prefab` - the articulated car, its joints, and a pose controller for the two
  front steering joints.
- `individual_meshes/` - one collision mesh per link.

## Modifications

The following modifications were made to adapt the original model:

- Converted the model into the SuperDex Physics asset format.
- Re-authored the link geometry as simple primitives: a box chassis and cylinder wheels.
- Restructured the kinematic tree, renamed links and joints, and adjusted kinematic parameters
  (track width, joint axes and steering limits) for SuperDex Physics conventions.
- Removed the sensors and the ROS transmissions.
- Added a pose controller for the front steering joints.

## License

The original MIT RACECAR model is provided under the [MIT License](https://opensource.org/licenses/MIT).
The derived assets in this directory are distributed under the same [MIT License](./LICENSE).

**You are responsible for ensuring your use is compatible with all third-party licenses.**
