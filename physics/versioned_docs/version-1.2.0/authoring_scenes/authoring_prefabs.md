---
sidebar_position: 3
title: "Authoring Prefabs"
---

# Authoring Prefabs

SuperDex Physics prefabs are JSON documents (`.mochi_scene`, `.mochi_prefab`, or `.superdex_prefab`) that describe complete scenes or reusable scene fragments. This guide focuses on the authoring workflow. See [Prefabs](../concepts/prefabs.mdx) for composition and contact configuration.

For authoritative fields, defaults, units, and supported constraint types, see the generated [C++ Prefabs API reference](pathname:///generated/api/v1.2.0/cpp/group__prefabs.html).

## Start with the Top-Level Structure

Every section is optional:

```json
{
  "actors": {
    "rigid": [],
    "soft": [],
    "articulated": [],
    "softSkinned": [],
    "rod": [],
    "shell": []
  },
  "constraints": {},
  "controllers": [],
  "prefabs": [],
  "scene": {},
  "contactFilter": {},
  "contactPairParamsOverrides": []
}
```

The six actor arrays contain file-backed variants of the corresponding C++ actor parameters:

- `rigid` contains `RigidActorPrefab` entries ([C++](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1RigidActorPrefab.html), [Python](pathname:///generated/api/v1.2.0/python/api/prefab.html#superdex.physics.prefab.RigidActorPrefab)).
- `soft` contains `SoftActorPrefab` entries ([C++](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1SoftActorPrefab.html), [Python](pathname:///generated/api/v1.2.0/python/api/prefab.html#superdex.physics.prefab.SoftActorPrefab)).
- `articulated` contains `ArticulatedActorPrefab` entries ([C++](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1ArticulatedActorPrefab.html), [Python](pathname:///generated/api/v1.2.0/python/api/prefab.html#superdex.physics.prefab.ArticulatedActorPrefab)).
- `softSkinned` contains `SoftSkinnedActorPrefab` entries ([C++](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1SoftSkinnedActorPrefab.html), [Python](pathname:///generated/api/v1.2.0/python/api/prefab.html#superdex.physics.prefab.SoftSkinnedActorPrefab)). Each nested soft actor's shape and render model are placed in the skeleton's frame by its `shapeTranslation`, `shapeRotation` and `scale` and its render model fields, and the skeleton's `scale` scales them too. Its `link` only chooses what it moves with. Its `translation` and `rotation` must be identity.
- `rod` contains `RodActorPrefab` entries ([C++](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1RodActorPrefab.html), [Python](pathname:///generated/api/v1.2.0/python/api/prefab.html#superdex.physics.prefab.RodActorPrefab)). Their shapes must be polyline models. Both the rod's `scale` and prefab scale change rod geometry and the point-cloud collider `radius`, which is authored for the unscaled shape; rod material, contact, and other point-cloud collider parameters are not scaled. The `radius` cannot follow non-uniform scale, so a rod with a point-cloud collider requires a `scale` that is uniform by absolute value. An optional `pose` ([`RodPose`](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1RodPose.html)) sets the initial node displacements and element frame axes in the shape's model frame; it transforms with the rod geometry.
- `shell` contains `ShellActorPrefab` entries ([C++](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1ShellActorPrefab.html), [Python](pathname:///generated/api/v1.2.0/python/api/prefab.html#superdex.physics.prefab.ShellActorPrefab)). Their shapes must be triangle mesh models. Both the shell's `scale` and prefab scale change shell geometry and the point-cloud collider `radius`, which is authored for the unscaled shape; shell material, contact, and other point-cloud collider parameters are not scaled. The `radius` cannot follow non-uniform scale, so a shell with a point-cloud collider, the default, requires a `scale` that is uniform by absolute value. Optional `nodeDisplacements` set the initial node displacements in the shape's model frame, like those of soft actors; they transform with the shell geometry.

Rod and shell prefabs also preserve optional `renderModel`, `renderModelScale`, `renderModelRotation`, and `renderModelTranslation` metadata, with the same defaults as soft actor prefabs. Physics and SuperDex Studio ignore these fields: Studio draws a rod with its polyline model's visual mesh, else its contact skin, else its centerline, and does not draw shells yet.

## Name Actors for References

Constraints, pose controllers, actor contact filters, and contact-pair parameter overrides resolve actors by name. A local name such as `Link1` refers to an actor in the current prefab. A hierarchy path such as `Pendulum/DoublePendulumOnRail` refers to an actor inside a nested instance.

Any name or hierarchy path used by one of these features must identify exactly one actor in that prefab scope. To reference an articulated link or nested soft actor, give its parent actor or an enclosing prefab instance a non-empty name. Instance names may otherwise be empty or repeated.

Test leaf prefabs independently before composing them. This catches ambiguous paths and missing assets close to their source.

## Compose with Nested Prefabs

A prefab reference creates an instance of another prefab with a hierarchy prefix and a transform:

```json
{
  "prefabs": [
    {
      "name": "Pendulum",
      "path": "samples/articulations_double_pendulum_on_rail.mochi_scene",
      "scale": 1.0,
      "rotation": [0, 0, 0, 1],
      "translation": [0, 0, 0]
    }
  ]
}
```

[`scale`](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1PrefabReference.html) is uniform. Rotation uses quaternion order `[x, y, z, w]`. These values transform the complete nested instance and compose through deeper nesting. A reference does not provide arbitrary overrides for child actor properties; edit the child prefab, create another variant, or configure the instantiated actors at runtime.

Only the top-level prefab applies [`scene`](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1ScenePrefab.html) settings. Nested [`scene`](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1ScenePrefab.html) objects are ignored.

## Choose Paths Deliberately

Paths inside a prefab resolve as follows:

1. Absolute paths are used unchanged.
2. `./...` paths are relative to the file that contains the reference.
3. Other relative paths are relative to the asset root supplied when loading.

Each file-backed nested prefab gets its own base for `./` paths while sharing the caller-provided asset root for ordinary relative paths. For a top-level prefab loaded from a JSON string, `./` falls back to the supplied root because there is no containing file.

The root does not locate the top-level prefab. Pass the top-level file path separately, then pass the asset root against which its ordinary relative references were authored:

```python
import superdex.physics as sdp
from superdex.physics.paths import resolve_asset, resolve_asset_root

relative_path = "samples/articulations_pose_controller.mochi_scene"
sdp.prefab.add_to_scene(
    prefab_path=str(resolve_asset(relative_path)),
    root_path=str(resolve_asset_root(relative_path)),
    scene=scene,
)
```

[`resolve_asset()`](pathname:///generated/api/v1.2.0/python/api/scene_setup.html#superdex.physics.paths.resolve_asset) and [`resolve_asset_root()`](pathname:///generated/api/v1.2.0/python/api/scene_setup.html#superdex.physics.paths.resolve_asset_root) may select among multiple packaged roots. Do not assume the correct root is the prefab's parent directory. Downstream applications should ship the complete transitive prefab and asset tree, or set `SUPERDEX_ASSETS_PATH`, and preserve directory relationships used by `./` references.

Use ordinary root-relative paths when several prefabs share an asset tree. Use `./` for assets intentionally packaged beside a prefab, including exported generated assets. Avoid absolute paths in distributable content.

## Add Constraints and Controllers

The [`constraints`](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1ScenePrefab.html) object groups supported constraints by type. Actor fields use local names or hierarchy paths and must resolve unambiguously. Pose controllers are entries in [`controllers`](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1ScenePrefab.html); their [`articulatedActor`](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1PoseControllerPrefab.html) field follows the same rule.

A controller in a parent prefab can target a nested articulation by setting [`articulatedActor`](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1PoseControllerPrefab.html) to a hierarchy path such as `Pendulum/DoublePendulumOnRail`. See [`PoseControllerPrefab`](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1PoseControllerPrefab.html) for controller fields and the [Pose Controller example](../examples/articulations/pose_controller.md) for a complete form.

## Configure Contact Filters

[`contactFilter`](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1ScenePrefab.html) has four optional arrays: [`layerContactSymmetric`](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1ContactFilter.html), [`layerContactAsymmetric`](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1ContactFilter.html), [`actorContactSymmetric`](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1ContactFilter.html), and [`actorContactAsymmetric`](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1ContactFilter.html). Layer entries identify a [`layers`](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1LayerContactEntry.html) pair; actor entries identify an [`actors`](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1ActorContactEntry.html) pair and may set [`includeNestedActors`](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1ActorContactEntry.html). Each entry sets `enable`.

Symmetric entries update both directions; asymmetric entries update one ordered direction. Actor and layer tables are independent, and either can prevent contact. See [Contact Filters](../concepts/prefabs.mdx#contact-filters) for expansion, ordering, overrides, and adjacent-link behavior.

## Override Contact Parameters for Actor Pairs

Use [`contactPairParamsOverrides`](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1ScenePrefab.html) when one exact unordered actor pair needs different contact-response parameters without changing either actor's defaults:

```json
"contactPairParamsOverrides": [
  {
    "actors": ["Object", "Ground"],
    "paramsOverride": {
      "coulombFrictionCoefficient": 0.8
    }
  }
]
```

Each `ContactPairParamsOverrideEntry` ([C++](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1ContactPairParamsOverrideEntry.html), [Python](pathname:///generated/api/v1.2.0/python/api/prefab.html#superdex.physics.prefab.ContactPairParamsOverrideEntry)) must identify exactly two actors by name or hierarchy path and set at least one parameter. Omitted parameters retain their normal actor-pair combination. Unlike actor contact-filter entries, parameter overrides apply only to the actors explicitly named in the pair and never expand to nested actors. Later entries for the same pair replace earlier entries rather than merging with them.

## Load and Test

Use the public API shown in [Loading](../concepts/prefabs.mdx#loading). [`PrefabParams`](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1PrefabParams.html) ([C++](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1PrefabParams.html), [Python](pathname:///generated/api/v1.2.0/python/api/prefab.html#superdex.physics.prefab.PrefabParams)) can add an instance name and transform or disable top-level scene settings.

C++ `AddToScene` and Python [`sdp.prefab.add_to_scene()`](pathname:///generated/api/v1.2.0/python/api/prefab.html#superdex.physics.prefab.add_to_scene) are not transactional: an error can leave earlier scene-setting changes and created objects in place. Validate prefabs before adding them to long-lived scenes, or discard and recreate the destination scene after an error.

## Export Scenes

Export writes a prefab and generated shape assets:

```cpp
superdex::Error error;
superdex::prefab::ExportScene(scene, "MyScene", outputDir, error);
```

```python
import superdex.physics as sdp

sdp.prefab.export_scene(
    scene=scene,
    export_name="MyScene",
    output_dir=output_dir,
)
```

The output layout is:

```text
<outputDir>/MyScene/
+-- MyScene.mochi_scene
+-- generated_assets/
    +-- *.mochi.h5
```

Generated shape references use `./generated_assets/...`, so the export directory can be moved as a unit. Export may leave a partial directory on failure, so use a fresh output name and use the directory only after export succeeds.

### Export Limitations

Export reconstructs selected scene and creation data; it is not a lossless snapshot or authoring round trip.

C++ `ExportScene` and Python [`sdp.prefab.export_scene()`](pathname:///generated/api/v1.2.0/python/api/prefab.html#superdex.physics.prefab.export_scene) support all actor types, write the current gravity and solver settings, and record the actor and layer contact filters and contact-pair parameter overrides. They write current actor root transforms and reference geometry. By default they omit the current pose. With [`ExportParams`](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1ExportParams.html) `exportCurrentPose` (Python `export_current_pose`), they also write the current poses of deformable and articulated actors not exactly at rest.

They do not export:

- Generic scene constraints or articulated pose controllers.
- Experimental transmissions.
- Current actor poses, unless `exportCurrentPose` is set, and velocities.
- Other runtime state, including controller targets, runtime per-element material changes such as animated shape-target tensors, callbacks, queries, and recordings.
- Original authoring structure and metadata, including the nested-prefab hierarchy, paths, comments, render metadata, authoring transforms, and specialized shape-construction settings such as SDF authoring parameters.

Generated HDF5 files contain serializable runtime model data, but do not make specialized shape configurations losslessly round-trippable. Duplicate actor names may be made unique, and export may canonicalize the contact-filter JSON rather than reproduce the original entries.

Scene export omits the actor pairs whose contact is disabled when an articulated or soft-skinned actor is created, such as adjacent links, because loading the export disables them again. If contact for such a pair was enabled after creation, the export writes an `enable: true` entry for it.

C++ `ExportActor` and Python [`sdp.prefab.export_actor()`](pathname:///generated/api/v1.2.0/python/api/prefab.html#superdex.physics.prefab.export_actor) are narrower than their scene counterparts: they support standalone actors, but not soft-skinned parents or nested actors. They do not export scene contact filters or contact-pair parameter overrides.

## Examples

- [Rigid Bodies](../examples/basic/rigid_bodies.md) shows direct prefab loading, an instance name, and an instance rotation.
- [Pose Controller](../examples/articulations/pose_controller.md) shows nested composition and a controller targeting `Pendulum/DoublePendulumOnRail`.
- [Constraints](../examples/contact_constraints/constraints.md) shows rigid constraints whose actor fields resolve by name.
- [Soft-Skinned](../examples/articulations/soft_skinned_double_pendulum.md) shows the [`softSkinned`](pathname:///generated/api/v1.2.0/cpp/structsuperdex_1_1prefab_1_1ActorLists.html) actor structure and attached soft geometry.

## Best Practices

1. Build small leaf prefabs and compose them into scenes.
2. Give every referenced actor and nested instance a clear, unambiguous name.
3. Choose root-relative or `./` paths according to how the asset tree will be packaged.
4. Test leaf prefabs before testing their parents.
5. Package the complete transitive dependency tree, including nested prefabs and referenced assets.
6. Treat exported prefabs as editable reconstructions and review the limitations before relying on a round trip.
