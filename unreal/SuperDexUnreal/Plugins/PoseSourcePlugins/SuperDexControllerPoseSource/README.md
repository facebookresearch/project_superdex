# SuperDex Controller Pose Source

Bot poses from VR controllers for the SuperDexRobotics plugin. Each hand's controller places its
bot, and the controller's inputs blend whole poses of the bot. Enable this plugin
to make `USuperDexControllerPoseSource` available to the SuperDex pose subsystem, and configure it
under **Project Settings > Plugins > SuperDex Controller Pose Source**.

The settings hold a list of **Sources**, one pose source each, named by the source's **Name**
(unique among pose sources), for example one per bot to switch between with the
`SuperDexPlayerStart`'s pose sources. A new or renamed source can be picked in the player start
at once, and exists from the next Play In Editor session, as do changes to a source's bots.

It reads controllers through Unreal's XR tracking system, so it works with any XR plugin that
reports them, and needs no XR plugin to build. See
[PoseSourcePlugins](https://github.com/facebookresearch/project_superdex/blob/main/unreal/SuperDexUnreal/Plugins/PoseSourcePlugins/README.md)
for how pose source plugins work.

## How it poses a bot

Each hand has a bot (the OpenXR or OculusXR skeleton bot, or a bot asset such as a robot hand), a
neutral pose and a list of input poses. An input pose is a set of held inputs, such as the trigger
axis, or the trigger and the grip axes together, and the whole pose the bot takes while they are
held: author the pose itself, for example by copying a posed bot's joint positions, and the source
works out what each pose adds. Each pose is a recorded pose file, or joint positions: one per DOF of
the bot [rad or m], listed by DOF name, read-only while the pose has a file. Copying a pose copies
its joint positions alone, as `(0.1,0.2,...)`, the text other joint position arrays such as a bot
component's **Initial Pose** take, and pasting such text, or a JSON array, sets them; a pose with a
file takes no paste (copy its file's path from the file row instead).

Every frame each joint position is

    neutral + sum over input poses of weight * shape

where an input pose's weight is the product of its inputs' weights, each its value mapped through
its **Input Range** (0 at X, 1 at Y, clamped) and smoothed over its **Blend Time**, and its shape is
its pose's change from the neutral pose less the shapes of the poses whose inputs are a subset of
its own. So holding exactly a pose's inputs gives its pose; partial inputs blend between the poses,
for example half a trigger with the grip held is halfway from the grip's pose to the pose of both;
and inputs held together without a pose of their own add up the poses of the sets they contain. A
new input pose starts as the neutral pose.

The bot's root is the hand's **Bot Root To Controller Root** transform times the controller root:
the controller's tracked OpenXR grip pose (**Grip Root**), or under the advanced **Controller
Root**, its aim pose (**Aim Root**) or palm pose (**Palm Root**). Its rotation turns the bot's axes
onto the controller's (a bot that faces +Z, held by a controller that reports +X forward, needs a
rotation that takes +Z to +X), and its translation moves the bot relative to the hand holding the
controller, for example to shorten the moment arm. `superdex.ControllerPoseSource.DebugDraw 1`
draws the controller root and the bot root it places.

While a controller is not tracked, its bot stays where it last was (or where
`USuperDexControllerPoseSource::SetUntrackedBotRoot` puts it), its inputs keep posing it, and its
poses stay confident, which also lets you try poses on keyboard keys without a headset. With a
source's **Pause When Tracking Lost** on, a hand whose controller the XR system loses holds its
whole pose instead, ignoring its inputs, and reports no tracking confidence, so that consumers that
hold on unconfident poses (a teleoperated robot, a recording) hold too.

## The default source

`DefaultControllerOpenXRPoseSource` poses the OpenXR skeleton bots of both hands: an open hand,
recorded from OpenXR hand tracking; for the Touch trigger, a thumb-index pinch (also recorded and
cleaned up, the other fingers staying open); for the Touch grip, the thumb pinching the middle
fingertip with the ring and little fingers lined up beside it and the index open; and for both, a
four-finger pinch, the index joining the line. With the trigger, the Touch thumbstick slides where
the thumb meets the index: right towards the index's radial side, left towards its ulnar side
(mirrored on the left hand), up onto its tip and down towards its last knuckle. Every input blends
in over 0.1 s. Its left hand's poses are its right hand's mirrored. Its **Bot Root To Controller
Root** transforms line the OpenXR hands up with hands holding Touch controllers; another bot or
controller needs its own.

## Example: record your own poses

1. Run the project with hand tracking (`SuperDexOpenXRPoseSource`) and record poses of your hand
   from the console. Each command counts down 3 seconds on screen (pass another delay as a fourth
   argument, 0 for none), then shows the file it saved:

        SuperDex.ControllerPoseSource.RecordPose Right SuperDexOpenXRPoseSource Poses/Open.json
        SuperDex.ControllerPoseSource.RecordPose Right SuperDexOpenXRPoseSource Poses/Pinch.json
        SuperDex.ControllerPoseSource.RecordPose Right SuperDexOpenXRPoseSource Poses/Curl.json
        SuperDex.ControllerPoseSource.RecordPose Right SuperDexOpenXRPoseSource Poses/PinchCurl.json

   Files are relative to the project directory. `USuperDexControllerPoseLibrary::RecordPose` does
   the same from Blueprint.
2. In a source of the settings, keep the right hand's **Bot Type** at OpenXR Skeleton (the bot hand
   tracking poses are on), set the **Neutral Pose** file to `Poses/Open.json`, and add input poses
   with these inputs and pose files: the right trigger axis with `Poses/Pinch.json`, the right grip
   axis with `Poses/Curl.json`, and both axes with `Poses/PinchCurl.json` (a pinch with the other
   fingers curled; without it, both held add up the other two).
3. Add the source's name to the pose sources of your level's `SuperDexPlayerStart`, or switch to
   it.

A pose file is an `FSuperDexPose` as JSON, the pose struct pose sources report and retargeters
read, as `FSuperDexPoseModule::SaveToJsonFile` writes it; only its joint positions are used. Its
bot is an object path, which for the pose skeleton bots (which exist only while the editor runs)
does not resolve in a later session: the joint positions are then used if the hand's bot has as
many DOFs. The settings also save the file's joint positions, which the pose uses where the file is
missing, so a packaged build needs no pose files; a pose file placed at its path in a packaged
build replaces them. To adjust a recorded pose, clear its file: its joint positions stay, now
editable.

## Notes

- Inputs are read from the first local player. Epic's OpenXR plugin reports every controller key
  when the project sets no Mappable Input Config in its OpenXR Input settings; otherwise only the
  keys that config maps. Keys are per controller type (e.g. Touch, Index), so a project shared
  across controller types needs its input poses rebound.
- A source's poses, inputs and transforms are re-read when the settings change in the editor,
  even while playing, and with `SuperDex.ControllerPoseSource.Reload`; recording a pose reloads
  too. Sources added, removed or renamed, and bots, change on restarting PIE.

## License

First-party code in this plugin is Apache-2.0 licensed; see [LICENSE](LICENSE). Its plugin icon in
`Resources/` is licensed under CC-BY-4.0; see [Resources/LICENSE](Resources/LICENSE). Third-party
code and dependencies retain their own terms.
