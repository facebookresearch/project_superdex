# Sensor graphs

SensorGraph provides synchronous numeric CPU observations with separate capture and
publication timestamps. Each sensor publishes one Float32 tensor; scene pose lists can change
shape when actor membership changes.
C++ callers can construct and step a graph directly; BotScene assembles declared sensors and
steps them after physics.

[`SensorBase`](./sensor_base.h) is the common interface for numeric observation sources and nodes
that transform other sensor outputs. [`SensorGraph`](./sensor_graph.h) connects them into a directed
acyclic graph and steps them in dependency order. Sources and transforms are both called sensors.

A graph can model the path from SuperDex physics to the observations a policy receives. For example:

```text
surface forces → noise model → selected output
```

Some measurement models acquire physics data themselves; they do not need a separate source node.
Other sensors aggregate surface forces, map them to a spatial tensor, or transform an upstream
sample. Inputs are bound during initialization; explicit graph operations can extend or prune the
topology while preserving surviving sensor state.

- Each sensor publishes a `SensorSample`: a borrowed view of a flat Float32 payload, with capture
  timestamps. `SensorFormat` describes its tensor shape, units and labels.
- Select the outputs you need. The graph activates those nodes and their upstream dependencies;
  other nodes remain inactive.
- Call `graph.Step(now, error)` after advancing physics. Each active sensor can publish a sample
  or return `NoUpdate`, for example when its sampling period is not due.
- Read `sensor.Latest()` to obtain the most recently published sample without triggering another
  acquisition. Policy reads and sensor acquisitions can run at different rates.

## Quick start

This example reads the total contact force on a supported rigid actor or articulated link.
It assumes an existing `Scene& scene`, `Actor* linkActor` and `Error& error`. Keep the actor and
scene alive until the sensor is destroyed; declare the graph after its sensors.

```cpp
#include <superdex_robotics/sensors/sensor_link_contact_force.h>
#include <superdex_robotics/sensors/sensor_graph.h>

using namespace superdex::robotics;

SensorLinkContactForce::Params params;
params.sampleRateHz = 60;
SensorLinkContactForce forces(linkActor, params, error);
if (error) {
  return;
}
SensorGraph graph;
graph.Add("link_force", &forces, error);
graph.SetOutputEnabled("link_force", true, error);
graph.Build({.scene = &scene}, error);
graph.Reset(error);
if (error) {
  return;
}
for (int64_t step = 1; step <= 20; ++step) {
  scene.Step(0.005);
  graph.Step({.t = step * 0.005, .dt = 0.005, .step = step}, error);
  if (error) {
    return;
  }
  SensorSample const sample = forces.Latest();
  if (sample.captureStep < 0) {
    continue;
  }
  Span<float const> const values = sample.Floats();
  // Consume values before the next publication, or copy them into owning storage.
}
```

The output is `[Fx, Fy, Fz]` in newtons, expressed in the sensor frame. The force acts from the
environment onto the queried actor. It includes all contacts on that actor, including contacts
whose sampling points lie on the other body. It does not isolate a sensitive patch, provide a
pressure map or include joint loads. A contact-free acquisition publishes a zero force.

The source registers Mochi's `TotalContactForce` query. The actor must support that query, and the
integration method must end its step at the last integration stage so the force and pose used for
frame conversion describe the same state. `sampleRateHz = 0` captures on every positive-duration
graph step; a positive rate is sampled on the available graph steps, without a separate clock or
interpolation. Read `Latest()` between captures to obtain the held sample.

Use `SensorLinkVertexForce` when contact location or spatial distribution is required, for example
as the input to a `SensorSeedRectMap`.

## Available sensors

The headers linked below specify constructor parameters, frames and metadata requirements. `N`
denotes the source's vertex or joint count; `H` and `W` are map dimensions.
Matching shape alone does not establish compatible units, frames or row identities.

### Public sensors

| Sensor | Purpose | Output shape |
|--------|---------|--------------|
| [`SensorLinkContactForce`](./sensor_link_contact_force.h) | Whole-actor contact force in the sensor frame | `[3]` |
| [`SensorLinkVertexForce`](./sensor_link_vertex_force.h) | Surface contact forces, with vertex positions and normals in metadata | `[N, 3]` |
| [`SensorArticulatedJointWrench`](./sensor_articulated_joint_wrench.h) | Solver-backed joint forces and torques, with row-to-joint metadata | `[N, 6]` |
| [`SensorJointEncoder`](./sensor_joint_encoder.h) | The owning bot's one-DOF joint positions (plus calibration offsets) and velocities | `[2, N]` |
| [`SensorSeedV1MLP`](./sensor_seed_v1_mlp.h) | Contact acquisition and an optional MLP response model | `[3]` |
| [`SensorAggregateForce`](./sensor_aggregate_force.h) | Sum a borrowed vertex-force input | `[3]` |
| [`SensorSeedRectMap`](./sensor_seed_rect_map.h) | CPU force map from a vertex-force input and its spatial metadata | `[H, W, 3]` |
| [`SensorDelayLine`](./sensor_delay_line.h) | Fixed delay measured from upstream publication | Same as input |
| [`SensorTemporalWindow`](./sensor_temporal_window.h) | Oldest-first history of upstream publications | `[historyLength, ...input shape]` |
| [`SensorSceneState`](./sensor_scene_state.h) | World poses of a scene's actors at a periodic trigger | `[N, 7]` |

Joint wrench rows omit joints whose child link is welded to the world through an entirely static
ancestry. Check the source headers for these restrictions before choosing an observation layout.

SEED V1 uses raw contact force when the model is bypassed or no weights are loaded. Supply the
weights to obtain the learned response; an output sample alone does not confirm that inference ran.

## Samples, formats and capture identity

[`SensorFormat`](./sensor_format.h) describes one sensor's current output layout:

```cpp
struct SensorAxis {
  DynamicString name;
  DynamicArray<DynamicString> labels;
  DynamicArray<DynamicString> units;
};

struct SensorFormat {
  DynamicString kind;
  DynamicArray<int32_t> shape;
  SensorDType dtype = SensorDType::Float32;
  DynamicArray<SensorAxis> axes;
};
```

`shape` gives the row-major tensor dimensions. `axes` has the same length and order as `shape`.
Labels are either empty or contain one entry per element of that axis. Units are empty, contain one
broadcast unit, or contain one unit per element; at most one axis declares units.

`kind` describes the output independently of the sensor class. For example, `Wrench6D` is one
force/torque vector `[6]`; `Wrench6DList` is an ordered list `[N, 6]`, with metadata identifying
each row. Different implementations can produce the same format.

`SensorTensor` is an owning flat `DynamicArray<float>` for copying and serialization boundaries.
Its flat storage does not restrict the tensor rank.

### Capture identity

`StepTime` supplies simulation or hardware time: `t` and `dt` in seconds, and an integer `step`.
Capture and publication have separate identities:

```cpp
// Excerpt from SensorSample.
int64_t captureStep;
double captureTime;
int64_t publishedStep;
double publishedTime;
void const* data;
int64_t elementCount;

// SensorSample::Floats() returns the bounded Float32 view.
```

`captureStep` and `captureTime` identify the acquisition. A transform passes its source sample to
`PublishSample()` to preserve that identity. In the quick start, the surface-force sample and
its derived force map retain the same capture timestamp. Reading the map again does not acquire
new data or recompute it.

`captureStep == -1` means no sample has been published. Check it before consuming values;
allocated output storage alone does not establish a valid observation. `publishedStep` and
`publishedTime` identify when this sensor made that capture available. For example, a capture at
1.000 s passed through a 50 ms delay retains `captureTime = 1.000` and receives
`publishedTime = 1.050` on the first graph step at or after its due time.

`SensorDelayLine` measures its configured `delayMs` from the upstream publication, preserving the
original capture identity. Configure `bufferMs` to cover the delay; storage is sized once from the
input's publication-frequency estimate, or `bufferAssumedFrequencyHzEstimate` when unavailable.
An underestimated capacity reports an error rather than discarding a sample silently.

`SensorTemporalWindow` prepends an oldest-first history axis. During startup or after reset, some
rows are empty; their row capture/publication steps are `-1`. Use the row timestamp getters when
interpreting a partially filled window or samples with different acquisition times.

An environment can advance physics to settle its initial state during reset. Its policy step
counter can therefore still be zero when the sensor graph has already published samples. Policy
steps, graph steps and source acquisition rates are distinct.

### Ownership and metadata

`SensorSample` borrows producer-owned storage. Its view remains valid until that sensor publishes
again, resets, changes output layout, is initialized again or is destroyed. Graph mutation, stepping
and borrowed reads must be serialized by the caller. Read `Latest()` again after advancing the
graph. Copy `Floats()` into owning storage, or use `CopyLatestValues()`, when the values must outlive
that view. Use `GetFormatRevision()` to invalidate C++ caches derived from the current layout.

Some formats need immutable information beyond shape and axis labels, such as vertex positions
or joint-row identities. Use the typed helper to retrieve it:

```cpp
auto const* metadata = TryGetSensorMetadata<VertexListMeta>(sensor);
```

`SensorMetadataKey<T>` supplies a stable library-owned key. The helper checks byte size and
alignment; unsupported metadata returns `nullptr`. The returned object remains producer-owned
and is valid only while that initialization remains live. The raw bytes returned by
`TryGetMetadata()` are an object view, not a serialization format.

## Enablement and lifecycle

### Construct and build

`SensorGraph` borrows sensor instances. Loaded bot/scene sensors are owned by `RoboticsContext`;
standalone callers may own sensors themselves. Sensors must outlive the graph's use of them.
Programmatic construction supplies an explicit graph-unique name and the names of upstream inputs
to `Add()`. A standalone node can be named `source` or `map`; bot-attached callers can use
`bot/link/sensor-instance`. Programmatic names have no attachment-based enforcement.

`AddNode(name, inputs, error)` can instead declare a node without constructing its sensor.
`Build()` with no outputs selected validates that topology before sensors are available. `BindNode(node, error)` later
attaches a live sensor with matching input names; another `Build()` initializes newly active,
ready nodes without resetting existing sensor state. See [Loading sensors](./SENSOR_LOADING.md)
for the BotScene workflow.

`Add()` rejects empty or duplicate names and null sensors. `Build()` rejects missing inputs,
duplicate nonzero handles, reuse of a sensor under multiple names and dependency cycles. It resolves
names to a topological execution order and initializes newly active sensors with the supplied
`SensorScope`. Select outputs by name before building; forward references are validated at build.

**Enabled nodes** are explicitly selected outputs. **Active nodes** also include their transitive
upstream dependencies. With no requested outputs, no nodes run.

### Reset, step and read

1. `SensorBase::Init()` binds inputs, calls `InitSensor()` and allocates an output buffer from the
   returned format.
2. `Reset()` clears the published sample and calls `ResetSensor()` to clear episode state. Reset
   itself publishes no sample.
3. `Step()` performs acquisition or transformation. It returns `Published` after successful
   publication or `NoUpdate` when no new observation is available. A non-OK `Error` always means
   failure, regardless of the returned result.
4. `Latest()` reads the already-published sample without acquisition, allocation or recomputation.

`SensorGraph::Step()` reports execution success. Repeating the same step and time is idempotent;
inconsistent repeats, regressing time, negative values and non-finite time are errors. Check
`error` after graph operations before consuming outputs.

### Change outputs or topology

The handle overload of `Add()` associates an existing `SensorHandle` with a node. After building,
`SetOutputEnabled(handle, enabled, error)` changes output selection; the new active dependency
closure takes effect on the next `Reset()`. `GetOutputEnabled()` reports output selection, even
when an unselected node is needed as a dependency.

`GetEnabledNodes()` returns a borrowed list of selected-output names, handles and sensor pointers
in dependency order. A standalone node may have an invalid handle. Fetch this list again after
changing enablement or topology; graph mutation or destruction invalidates the view. Selection
can precede activation, so the list alone does not imply that a new output has acquired a sample.
`Find(name)` returns null while the graph is unbuilt, when the name is absent, or when that node
has no bound sensor. A bound sensor need not be initialized or have published a sample.

`AddOutputs(names, error)` enables existing nodes and initializes newly active dependencies in a
built graph. An empty list does nothing; errors restore the previous output selections.
Use `Add()` or `AddNode()` followed by `Build()` to change the declarations.
`UnbindNode(handles, error)` releases those sensors and their downstream bindings and output
selections, returning owned identities for affected enabled outputs. It retains the nodes' names
and inputs so sensors can be bound again later; unrelated sensor state and the graph clock survive.
It does not destroy sensors. `Clear()` removes all nodes and output requests; changing the graph's
initialization scope requires clearing it.

BotScene uses these declared nodes to load and unload within its prepared selection. Enabling
an output requires a fully bound dependency chain. Changing the selected bots requires unloading
all loaded bots, then preparation, rebuild and reset; see [Loading sensors](./SENSOR_LOADING.md).

See [`sensor_graph.h`](./sensor_graph.h) for the complete graph interface.

### Random streams

Noise, outlier and jittered-delay nodes draw from `Derive(episodeSeed, key, step)`, where the key is
the node's `random.processKey` or, when that is empty, its graph name. A sensor takes its graph name
from `SensorGraph::Add`, and `SensorGraph::SetEpisodeSeed` seeds every such node of a graph. The
graph's seed overrides `random.episodeSeed` and survives `SetParams`. Leave `processKey` out of
scene and bot files: BotScene names nodes `<bot>/<link>/<sensor>`, so two instances of one bot draw
independently, while a shared explicit key would give them identical noise. Set an explicit key only
to name a stream across graphs or code changes.

## Recording hooks

[`SensorRecordingSink`](./sensor_recording.h) provides a backend-neutral destination for constants
and timestamped samples. `ConfigureRecording()` declares sensor metadata and additional fields;
`Record()` writes the latest sample and any sensor-specific sidecars. Storage, encoding and
persistence belong to the sink. A graph step does not itself invoke these recording hooks.

These hooks do not supply a concrete recorder or replay backend. Those integrations are separate
from the R2 sensor additions.

## Creating sensors

A synchronous concrete sensor implements `InitSensor()`, `Step()` and `ResetSensor()`, and provides
a constructor that calls the appropriate attached or unattached `SensorBase` constructor:

```cpp
class SensorExample final : public SensorBase {
 public:
  explicit SensorExample(Error& error) : SensorBase(error) {}
  std::string_view GetTypeName() const override {
    return "SENSOR_EXAMPLE";
  }
  SensorStepResult Step(StepTime const& now, Error& error) override;

 private:
  SensorFormat InitSensor(SensorScope const& scope, Error& error) override;
  void ResetSensor() override;
};
```

Sources use no inputs. Transforms validate `Inputs()` during `InitSensor()` and read already-published
upstream samples during `Step()`. Return `NoUpdate` when the upstream sample is unpublished or
when no new input needs processing. Use `PublishSample(now, values, error, &source)` to retain a
source's capture identity. `Reset()` is final; implement an explicit empty `ResetSensor()` for a
stateless sensor. Implement `GetTypeName()` from `ComponentBase` and keep construction parameters
typed on the concrete sensor.

A source computed by a C++ function needs no class of its own: [`SensorFunction`](./sensor_function.h)
publishes the values its function writes at every graph step, the reset step included. The function
returns the sample its values derive from, such as another node's `Latest()`, to keep that sample's
capture step and time, or `std::nullopt` for values captured at the step. This mirror republishes a
measurement node at every step of another graph, keeping its format and capture:

```cpp
SensorFunction mirror(
    measured.GetFormat(),
    [&measured](Span<float> out) -> std::optional<SensorSample> {
      SensorSample const sample = measured.Latest();
      std::copy_n(sample.Floats().data(), out.size(), out.data());
      return sample;
    },
    error);
```

`SensorFunction::ValuesFormat(width)` is the format of `width` plain values.

## Python and sensor graphs

### Sensors implemented in C++

The common Python workflow keeps every graph sensor in C++: built-in types, or custom types
registered from C++. Python needs no binding for a particular sensor to use it. It selects the
sensor by graph name and reads it through `SensorBase`: `latest()`, `copy_latest_values()` and
`get_format()`. The built-in sensors and their `Params` are also declared in
`superdex_robotics.mochi_gen`, which generates typed Python classes with `get_params()` and
`set_params()`. A custom C++ sensor gets typed Python access only when it is declared there or in
bindings of its own; see [Creating sensors](#creating-sensors).

The order of operations is:

1. Register custom types before loading. The loader skips an unregistered type with a warning.
2. Load the scene. Preparation reads the selected bots' prefabs and validates their declared graph
   before constructing bots. Loading binds the bot sensors and any ready scene-level sensors,
   with no outputs selected. The default loads all bots; an explicit empty initialization list
   defers selection to `prepare_bots()` and loading to `initialize_bot()`.
3. Select outputs with `add_sensor_outputs()`.
4. Step the physics scene. BotScene steps the graph after each physics step.
5. Check for graph errors, then read the selected outputs.

```python
import superdex.physics as sdp
import superdex.robotics as sdr
from superdex.physics.utils.scene_helpers import load_bot_scene

sdp.initialize(num_worker_threads=0)
bots_context = sdr.create_context()  # Must outlive the BotScene.
bot_scene = load_bot_scene("hand.superdex_scene", bots_context)
bot_scene.add_sensor_outputs(["hand/tip/noisy_force"])

scene = bot_scene.get_scene()
for _ in range(100):
    scene.step(0.005)  # Physics, then one graph step.
bot_scene.check_sensor_graph()  # Raises the first graph error since the last reset.
for output in bot_scene.get_sensor_outputs():
    sample = output.sensor.latest()
    if sample.capture_step >= 0:  # -1 means nothing has been published yet.
        values = output.sensor.copy_latest_values()  # An owning copy.
```

Points to note:

- **Python does not build or step a `SensorGraph`.** BotScene builds it from the declared sensors and
  steps it once after every `scene.step()`, with that physics step's time, so graph steps and
  physics steps are in lockstep. A source with a positive `sampleRateHz` samples more slowly than
  physics, never faster. Graph timing independent of physics requires a standalone C++ graph.
- **Graph errors do not interrupt `scene.step()`.** BotScene records the first error, stops stepping
  the graph and keeps the last published samples. `check_sensor_graph()` raises the recorded error
  until `reset_sensors()` or `rebuild_sensor_graph()` clears it, so one check before consuming
  observations covers every step since the last check. The explicit check trades streamlining for
  control: the application decides when to look, and whether to end the episode or reset the
  sensors and continue.
- **Only selected declarations join the BotScene graph.** Selected bot declarations and scene
  sensor declarations define the topology before their sensors are bound. An input referring to
  an unselected bot is invalid; a selected but unloaded dependency prevents output enablement.
  A sensor created at runtime with `create_sensor()` is owned by the context but is not added to
  this graph. `rebuild_sensor_graph()` uses the prepared declarations, not new file contents.
  See [Loading sensors](./SENSOR_LOADING.md) for deferred loading and selection changes.
- **Some interfaces are C++-only:** constructing a `SensorGraph` or a `SensorFunction`, the
  `RegisterSensor<T>()` templates (including registering `SENSOR_TEMPORAL_WINDOW`), the native
  publication timestamps (Python exposes `capture_step` and `capture_time`), and typed metadata
  such as `VertexListMeta`.

### Python-only sensors

`register_python_sensor(context, typeName, factory)` adds a Python class to the same factory table
as C++ types. Link entries in `.superdex_bot` files and `sensors` entries in `.superdex_scene` files
can then declare the type, and `RoboticsContext.create_sensor` or `Bot.create_sensor` creates it at
runtime. The factory receives the link actor, or `None` for an unattached sensor, and the params
string. Creation fails if the instance has no `reset()` method. The context owns a `PythonSensor`
adapter that holds a strong reference to the instance and is destroyed with its bot or the
context; `get_python_sensor(context, handle)` returns the instance.

The adapter is not graph-enabled. Its `InitSensor()` fails with "Python sensor is not
graph-enabled" and its `Step()` always returns `NoUpdate`. A declared Python sensor is therefore an
inactive graph node: selecting it as an output, or naming it as another node's input, fails graph
initialization. It has no `SensorFormat`, publishes no `SensorSample`, carries no capture or
publication time, and is not reached by recording hooks. The application calls the instance's own
methods to compute its signal.

`SensorGraph::Reset()` is the only framework path that resets sensors, and it resets initialized
nodes only. No framework path therefore calls a Python sensor's `reset()`; call it from the
application between episodes.

A bot or scene file that declares a Python type loads that sensor only where the type is
registered. Runtimes without it, such as the SuperDex Unreal project or a C++-only application, skip the entry
with a warning.

## Bot-relative inputs

The loader resolves an unqualified same-link input, `./force`, or `../front_pad/force` into a
complete `bot/link/sensor` graph name. A bot file therefore need not know the scene's bot instance
name. C++ callers constructing a graph directly supply the resolved names themselves.
Scene-owned sensors use complete names. Other relative path shapes are rejected; missing
inputs and cycles fail graph construction. Graph node declarations own their input-name strings.

## Release scope and integration

SensorGraph supports synchronous numeric CPU observations, including image-like tactile tensors.
Camera image samples, asynchronous graph execution and GPU processing are future work.
[`SensorCamera`](./sensor_camera.h) publishes the scene capture to render, not images; see
[Camera sensors](#camera-sensors).

Standalone C++ callers advance physics and then step their graph explicitly, as shown above.
BotScene assembles declared sensors and steps their graph after physics; Python uses this route.
All graph operations and borrowed sample reads must remain serialized by the caller.

Some sensors retain specialized `ComputeSignal()` methods for compatibility. Deriving from
`SensorBase` alone does not make an existing implementation usable in a graph; unsupported graph
initialization is rejected explicitly. Python sensors are not graph-enabled; see
[Python and sensor graphs](#python-and-sensor-graphs).

### Force aggregation

`SensorAggregateForce` sums one borrowed `[N,3]` input directly, without copying
its tensor, and preserves the input's capture identity and interaction sense.
It transforms the supplied signal; it does not query physics or recover contact
contributions absent from its input. Use a total-contact-force source when the
required signal is the link's net physical contact force.

## Scene state

[`SensorSceneState`](./sensor_scene_state.h) (`SENSOR_SCENE_STATE`) samples the world poses of a
scene's actors when a periodic trigger fires, for anything that shows the scene later, such as a
camera that renders it after a delay. Its output is a `PoseList` `[N, 7]`: one row per actor, with
position `x, y, z` [m] and rotation quaternion `x, y, z, w`, as `GetRootTransform()` gives it. The
actor axis labels the rows with the actors' names. It reads the graph's scene, so it takes no
actor or inputs.

```json
{"actors": [], "periodMs": 33.2, "randomPhase": true, "random": {"processKey": "fixed_cameras"}}
```

- `actors` names rigid actors and articulation links; an articulated actor stands for its links.
  Empty captures every rigid actor and articulation link of the scene. Loading or unloading actors
  invalidates the previous layout and its samples, not the graph clock or capture schedule. A delay
  line drops queued samples from the previous layout and delays the next scheduled capture normally.
- Triggers fall at `phaseMs + k periodMs` of graph time, which starts at zero at the graph's
  reset. The first graph step at or after a trigger (within the rounding tolerance above) samples
  the scene. The sample's `captureTime` keeps the nominal trigger time, capped at the step's time
  to allow for rounding. Its `publishedTime` is the graph step's time, and both step fields
  identify that step. With 200 Hz physics and a 33.2 ms period, an off-step trigger is sampled
  and published on the following physics step.
- `periodMs` 0 captures at every graph step. The first step after a reset always publishes the
  scene as it is.
- `randomPhase` draws each episode's phase uniformly in `[0, periodMs)` from `random.episodeSeed`
  and `random.processKey`; install the seed with `SetParams` before the graph resets.

## Camera sensors

[`SensorCamera`](./sensor_camera.h) (`SENSOR_CAMERA`) describes a rectified pinhole camera for a
renderer: its params give the image size, intrinsics and clip planes, and its `parentFromSensor`
places the camera's **optical frame** (OpenCV/ROS: +Z forward, +X right in the image, +Y down) on
its link, or in the scene root for an unattached camera.

```json
{"width": 640, "height": 480, "fx": 420, "fy": 420, "cx": 320, "cy": 240,
 "nearClip": 0.01, "farClip": 10}
```

In a bot or scene file, write these params as a nested object: `"params": {"width": 640, ...}`. A
params file path and the escaped JSON string form also load.

An optical-frame point `(x, y, z)` with `z > 0` lands at `u = fx x / z + cx`,
`v = fy y / z + cy` pixels from the image's top-left corner. Pixel `(i, j)` covers
`[i, i + 1) x [j, j + 1)`, so its center is `(i + 0.5, j + 0.5)` and a centered principal point is
`(width / 2, height / 2)`. OpenCV and ROS put pixel centers at whole numbers: add 0.5 to their `cx`
and `cy`. A crop of a larger image is the same camera with the crop's size and `cx`, `cy` less the
crop's top-left corner. `ProjectWorldPoint()` applies the pose and intrinsics to a world point.

Every field must be set, and a params file or inline JSON must name each one: `width`, `height`,
`fx` and `fy` positive, `cx` and `cy` finite and `0 < nearClip < farClip`. A camera created without
params is unconfigured; it loads, and renderers refuse it. Params in the retired form (`imageWidth`,
`fovVerticalDeg`, `lookAt`, `offsetLocal`, ...) also load as an unconfigured camera, with a verbose
log line.

### Capture clocks

In a graph, a camera takes one `PoseList` input and publishes each new input sample unchanged,
with its capture time: what to render, the scene as it was at that capture. Its images are not
graph samples; a renderer draws the camera's latest sample. A camera's pose at a capture comes
from the same sample: its link's row times `parentFromSensor` (for a bot camera, the input must
capture its link), or `parentFromSensor` for a scene camera. A camera
with no input cannot be an output; outside a graph it publishes nothing, and renderers draw the
scene as it is, from `GetWorldTransform()`.

A capture clock is the chain `SensorSceneState` -> `SensorDelayLine` -> cameras. The scene state
triggers at the camera's frame period and phase. The delay line measures the camera's latency from
when the scene state publishes, not from the nominal trigger, and delivers the capture on the first
graph step at or after it is due. The first sample after a reset passes through immediately, so the
camera shows the reset scene until the first delayed capture arrives. Cameras that share a trigger
and latency share one chain. For example, a scene camera on a 33.2 ms clock with a 67.3 ms latency:

```cpp
SensorSceneState state(
    {.periodMs = 33.2, .randomPhase = true, .random = {.processKey = "fixed_cameras"}}, error);
SensorDelayLine latency({.delayMs = 67.3, .bufferMs = 200.0}, error);
SensorCamera overhead(nullptr, overheadParams, error);

SensorGraph graph;
graph.Add("state", &state, error);
DynamicArray<DynamicString> latencyInputs{"state"};
graph.Add("latency", &latency, latencyInputs, error);
DynamicArray<DynamicString> cameraInputs{"latency"};
graph.Add("overhead", &overhead, cameraInputs, error);
graph.SetOutputEnabled("overhead", true, error);
graph.Build({.scene = &scene}, error);
```
