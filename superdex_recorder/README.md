# SuperDex Recorder

Records [SuperDex Physics](https://facebookresearch.github.io/project_superdex/physics/)
simulations as episodes in the [Rerun](https://rerun.io/) RRD format.

The `superdex.recorder` package writes transactional episodes with rigid, articulated, soft and
rod state, robot controllers, step durations, body parameters, and optional contact forces.
`EpisodeReader` reads selected frames back, and `EpisodeRestorer` restores a scene to a
recorded frame. Robot and keypoint shadows add visualization without changing the simulation.

## Recording an episode

Create a `Recorder`, begin an episode, and attach a `PhysicsRecorder` to the scene and a
`RoboticsRecorder` to each robot. Then record every step of your simulation loop and commit the
episode:

```python
import numpy as np
import superdex.physics as sdp
import superdex.recorder as sdrec
import superdex.robotics as sdr

sdp.initialize(num_worker_threads=0)
scene = sdp.create_scene("Recorded example")
robotics_context = sdr.create_context()
bot = sdr.create_bot(scene, sdr.load_bot_prefab_from_file(bot_path), robotics_context)
bot_actor = bot.get_articulated_actor()
all_dofs = np.arange(bot_actor.get_num_dofs(), dtype=np.int32)
time_step = 1.0 / 200.0

recorder = sdrec.Recorder(sdrec.RecorderConfig("recordings"))
metadata = sdrec.EpisodeMetadata(properties={"task": "my_task"})
with recorder.begin_episode(metadata) as episode:
    physics = sdrec.PhysicsRecorder(episode, scene)
    controls = sdrec.RoboticsRecorder(episode, bot)
    physics.record(0, scene.get_total_simulation_time())

    for frame in range(num_steps):
        t = scene.get_total_simulation_time()
        effort = ...  # This step's controller output, one value per DOF.
        bot_actor.set_external_forces_on_dofs(dof_indices=all_dofs, force_values=effort)
        controls.record(frame, t)
        scene.step(time_step)
        physics.record(frame + 1, scene.get_total_simulation_time())

    episode.commit_sync()
```

- Create the recorders after you add every actor to the scene.
- Record frame 0 before the first step, and frame `N + 1` right after step `N`.
- Record each robot at the frame its step starts from: after you apply the step's effort and
  before you call `step`. `EpisodeRestorer` uses this pairing when it resumes from a frame.
- Call `record` from your simulation loop, or from a scene post-step callback in C++.
- Keep the episode, the scene and the robotics context alive while the recorders exist.
- Record consecutive episodes with one `Recorder`: their series continue in the buffers of
  earlier episodes instead of growing new ones while recording. The recorder keeps those buffers
  while it or any of its episodes exists. A zero `chunkMaxBytes` disables this reuse.
- To show a commanded pose or tracked hand keypoints, add a `RobotShadow` or a `SkeletonShadow`
  and record it each step too.
- To record the bodies' motion at the physics rate, call `RecordTransforms` after each physics
  step between two frames, at the next frame and the step's simulation time (C++).
- A replay draws each body with its render model: the `PhysicsRecorder` records the model of every
  actor and link that has one (`mochi::Actor::GetRenderModel`), and a `RoboticsRecorder` records its
  robot's skin model and the links that draw nothing. `render_models.h` describes what they write.

[`example_osc_jsc_recording.py`](../superdex_robotics/examples/control/example_osc_jsc_recording.py)
is the complete version: it drives an arm with OSC and a hand with JSC, and records a shadow of
the commanded pose.

## Timelines

Every sample is on the `frame` and `sim_time` timelines. `frame` is the caller's record step: a
physics step in the loop above, a decision in SuperDex Lab, which also records the bodies'
transforms at the physics steps in between. Rows that share a frame are those physics steps,
ordered by `sim_time`. The Rerun viewer shows each entity's latest sample at the time cursor,
without interpolation. On `sim_time`, "next event" (the time panel's step button, or Ctrl/⌘+→)
moves to the next recorded physics step; a plain → moves a fixed 0.1 s. Each recorder's `Record`
takes each frame once, in increasing order.

## Videos

[`tools/rrd_video`](tools/rrd_video/README.md) renders recorded episodes to real-time videos
with Rerun.

## Installing

```bash
pip install superdex-recorder
```

installs `superdex.recorder` with its native extension, `superdex-physics`, `superdex-robotics`,
and the Rerun Python SDK that `EpisodeReader` reads with. For FP64, install
`'superdex-recorder[fp64]'` and set `SUPERDEX_PRECISION=fp64`. The umbrella `superdex` package
includes the recorder at both precisions.

## Building

`uv sync --extra core` builds and installs `superdex.recorder` from source, and `--extra fp64`
adds its FP64 extension; see the
[Python build instructions](https://github.com/facebookresearch/project_superdex/blob/main/README.md#building-from-source-python).

CMake source builds include the recorder by default; configure with
`-DSUPERDEX_BUILD_RECORDER=OFF` to leave it out. Its Python bindings also need `MOCHI_USE_PYBIND`
and `SUPERDEX_BUILD_ROBOTICS`, which are on by default. The build downloads
[LZ4](https://github.com/lz4/lz4) 1.9.4 and the [Rerun C++ SDK](https://github.com/rerun-io/rerun),
which in turn builds [Apache Arrow](https://github.com/apache/arrow), and links all three into the
recorder.

## License

The first-party code in this directory is licensed Apache-2.0; see
[LICENSE](https://github.com/facebookresearch/project_superdex/blob/main/LICENSE).
The recorder incorporates Rerun, Apache Arrow, LZ4, and components they bundle; see
[`thirdparty_licenses`](thirdparty_licenses/NOTICE.md) for their licenses and license texts.
All other third-party code and dependencies keep their own licenses.
