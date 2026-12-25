# Cube planner

Plans how a hand solves a puzzle cube, one step at a time. It needs neither the simulator nor a lab,
so a robot's program can link it as it is.

- **In:** how each piece is turned relative to the cube, and how the cube is held.
- **Out:** the next step, a turn of one side or of the whole cube, and how many are left. Or that the
  cube is solved, or that the planner has no plan from there.

Look at the cube again after each step and ask for the next one. Then a step that went wrong needs
nothing special.

```cpp
#include <superdex_lab/tasks/cube_plan.h>
#include <superdex_lab/tasks/cube_planner.h>

using namespace superdex::lab;

// The corners' rotations as you see them, all in the hand's frame: x and z in the palm's plane, y
// its normal.
std::array<cube::Mat3, 8> corners = LookAtTheCube();
cube::Reading reading = cube::Read(corners, /*reference*/ 0, cube::plan::kDiagonal);
if (reading.maxLatticeError > 0.2) {
  return; // A side is still turning.
}
cube::CubeStep step = planner->Next(
    {.pieces = {reading.state.orientation.begin(), reading.state.orientation.end()},
     .rotation = corners[0]});
```

Make the planner once, with the reading of the solved cube, whose pieces' frames may point anywhere:

```cpp
std::unique_ptr<cube::CubePlanner> planner = cube::MakeCube2Planner(
    {solved.state.orientation.begin(), solved.state.orientation.end()}, /*arms*/ 63);
```

`arms` says which turns the hand can make: a bit for each of +90 and -90 degrees about y (1, 2),
x (4, 8) and z (16, 32). The planner finds the fewest steps. The first one in a process builds its
tables for a few seconds, which takes a few hundred MB.

Files: `cube_planner.h` is the interface, `cube_plan.h` the 2x2's tables, and `cube_math.h` reads a
cube from its corners.
