# Pose source plugins

Optional plugins that feed tracked hand and body poses into SuperDexRobotics. Each source lives in
its own plugin so that SuperDexRobotics does not depend on any device SDK: enable only the sources
your project uses.

| Plugin | Pose source | Needs |
| --- | --- | --- |
| SuperDexOpenXRPoseSource | `USuperDexOpenXRPoseSource`: OpenXR hand tracking (XR_EXT_hand_tracking), on the OpenXR skeleton | Epic's OpenXR and OpenXRHandTracking plugins |
| SuperDexControllerPoseSource | `USuperDexControllerPoseSource`: VR controllers place a bot, and their inputs blend whole poses of it, set under Project Settings > Plugins > SuperDex Controller Pose Source | An XR plugin that reports controllers (any `IXRTrackingSystem`) |

## How a pose source plugin works

- **Discovery.** The pose subsystem (`USuperDexPoseSubsystem`, SuperDexPose) creates one instance
  of every non-abstract `USuperDexPoseSource` class in the loaded modules. Enabling a pose source
  plugin is all it takes to make its sources available; nothing registers them.
- **Names.** Every pose source has a name, unique among pose sources: its class name, for a class
  with one instance (the default). A class that serves several configurations, such as one per bot,
  overrides `GetInstanceNames`: the subsystem creates one instance per name, each a pose source of
  its own. A `SuperDexPlayerStart`'s pose sources and pose source overrides pick pose sources by
  name (`FSuperDexPoseSourceId`, a dropdown in the editor); a class name names that class's first
  instance. A world's pose sources are created when it starts, so names that change (for example
  with the source's settings) take effect in the next world, such as the next Play In Editor
  session; the editor's dropdowns list the current names at once.
- **Skeleton.** A pose source reports poses on the bot of its skeleton (`GetBot`): a pose
  (`FSuperDexPose`) holds that bot's joint positions, built from the device's link transforms with
  `USuperDexPoseFunctionLibrary::SetSuperDexPoseFromLinkTransforms`. Sources on the OpenXR and
  OculusXR skeletons use the bots SuperDexPose builds in (`Skeletons/SuperDexSkeletonBots.h`), so
  they need no imported content.
- **Missing SDKs.** A plugin's SDK plugins are optional dependencies (`"Optional": true` in its
  `.uplugin`), and its module only uses APIs that every Unreal Engine has (or compiles the SDK code
  out), so it builds and loads without them. Its pose source then overrides
  `ShouldCreatePoseSource` to return false, so the subsystem does not create it: it does not exist
  in the world.
- **Settings.** A source that needs configuration (for example a bot skeleton and its behavior)
  keeps it in its own plugin, typically as a `UDeveloperSettings` class under Project Settings, and
  can also return false from `ShouldCreatePoseSource` until it is configured.
- **Redirects.** If you rename or move a pose source class, add CoreRedirects for its older names to
  the plugin's `Config/Default<Plugin>.ini`, so content saved against them still loads where the
  plugin is enabled.
