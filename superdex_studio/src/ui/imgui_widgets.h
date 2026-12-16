/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "assets/asset_types.h"

#include <imgui.h>

#include <mochi_core/mochi_platform.h>
#include <mochi_core/utils/coordinate_space_converter.h>
#include <mochi_renderer/path.h>

#include <math/vec3.h>

#include <array>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <superdex_robotics/superdex_robotics.h>

namespace mochi {
struct SoftMaterialParams;
} // namespace mochi

namespace mochi::prefab {
struct ArticulatedLinkPrefab;
struct ArticulatedJointPrefab;
struct NestedSoftActorPrefab;
} // namespace mochi::prefab

namespace superdex::studio {

class RenderTarget;
class AssetManager;
class SuperDexStudio;
enum class AssetType;

enum class PlayToolbarAction { None, Play, Pause, Step, Stop };

PlayToolbarAction ShowPlayToolbarOverViewport(
    bool started,
    bool playing,
    bool canPlay,
    double& inOutPlaybackSpeed,
    char const* playbackSpeedTooltip);
PlayToolbarAction GetPlayToolbarHotkey(bool started, bool playing, bool canPlay = true);

// Deterministic RGBA color derived by hashing @p str (ImHashStr -> RGBA bytes, alpha forced to 1).
// Gives an asset/model a stable, distinct default color from its path (the same scheme mochi models
// use): the same string always maps to the same color, different strings to different colors.
ImVec4 HashStringToColor(std::string_view str);

// Derives a wireframe/overlay color from a surface color by shifting its HSV value (lightness) ~50%
// toward the opposite extreme (hue and saturation preserved), so the wireframe stays visible
// whether the surface is light or dark. Canonical helper: every wireframe in the app derives its
// color from its surface color through this function, so a surface color change (e.g. a color
// override) drives a matching wireframe color.
filament::math::float3 WireframeColorForSurface(filament::math::float3 surfaceColor);

// Shared axis colors (X/Y/Z) used by viewport gizmos and the XYZ drag widgets.
struct AxisColors {
  ImU32 normal;
  ImU32 hovered;
  ImU32 active;
};

inline constexpr AxisColors kAxisX = {
    IM_COL32(230, 45, 45, 255), // red, normal
    IM_COL32(255, 55, 55, 255), // red, hovered
    IM_COL32(204, 40, 40, 255)}; // red, active
inline constexpr AxisColors kAxisY = {
    IM_COL32(131, 204, 15, 255), // green, normal
    IM_COL32(148, 230, 17, 255), // green, hovered
    IM_COL32(114, 178, 13, 255)}; // green, active
inline constexpr AxisColors kAxisZ = {
    IM_COL32(46, 134, 233, 255), // blue, normal
    IM_COL32(50, 147, 255, 255), // blue, hovered
    IM_COL32(41, 119, 207, 255)}; // blue, active
inline constexpr std::array<AxisColors, 3> kAxes = {kAxisX, kAxisY, kAxisZ};

// Frame-background highlight for a name input whose value collides with an existing name.
inline ImVec4 const kNameConflictColor(0.5f, 0.0f, 0.0f, 1.0f);
// Text color for an error message shown in a panel.
inline ImVec4 const kErrorTextColor(1.0f, 0.45f, 0.35f, 1.0f);

// A problem the user should notice, such as a runtime file Studio could not find: a short label
// for the pill WarningNotice draws, and the reason and remedy for its tooltip.
struct WarningNoticeText {
  std::string text;
  std::string detail;
};

// The size of the pill WarningNotice draws for @p text.
ImVec2 CalcWarningNoticeSize(std::string_view text);
// Draws a warning pill (a warning icon and @p notice's text in the error color, on a dark rounded
// background) at the cursor as one item, with its detail as the hover tooltip. Works inline in a
// panel and, after ImGui::SetCursorScreenPos, as an overlay (Viewport::AddNoticeSource uses it).
void WarningNotice(WarningNoticeText const& notice);

// Unit format enum for type-safe unit display in UI widgets.
enum class UnitFormat {
  // Joint-dependent units (vary by joint type)
  Stiffness, // N·m/rad (revolute) or N/m (prismatic)
  Damping, // N·m·s/rad (revolute) or N·s/m (prismatic)
  ViscousFriction, // N·m·s/rad (revolute) or N·s/m (prismatic)
  CoulombFriction, // N·m (revolute) or N (prismatic)
  Inertia, // kg·m² (revolute) or kg (prismatic)
  Position, // ° (revolute) or m (prismatic) - unit of joint position
  Effort, // N·m (revolute) or N (prismatic)

  // Standalone units (not joint-dependent)
  Degrees, // °
  Length, // m
  Mass, // kg
  Density, // kg/m³
  InertiaTensor, // kg·m² (mass moment of inertia)
};

// Get formatted unit string for joint-dependent units.
// Returns format string like "%.4f N·m/rad" or "%.4e N·m/rad" depending on value.
// The format uses fixed-point for medium values and scientific notation for very large
// or very small values. Precision is configurable. Value parameter enables adaptive
// formatting based on magnitude.
char const* GetUnitFormat(
    UnitFormat unit,
    mochi::ArticulatedJointType jointType,
    float value = 0.0f,
    int precision = 4);

// Get formatted unit string for standalone units.
// Returns format string like "%.4f kg" or "%.4e kg" depending on value.
// The format uses fixed-point for medium values and scientific notation for very large
// or very small values. Precision is configurable. Value parameter enables adaptive
// formatting based on magnitude.
// Asserts if a joint-dependent unit is passed.
char const* GetUnitFormat(UnitFormat unit, float value = 0.0f, int precision = 4);

// Returns a file-name stem (no extension) such that `dir/(stem + extension)` does
// not already exist on disk and, when `alsoTaken` is provided, does not satisfy
// `alsoTaken(candidatePath)`. Appends "_2", "_3", ... to `baseName` until both
// checks pass. Shared so creating and importing assets never silently overwrite a
// file; `alsoTaken` lets a caller additionally avoid paths it reserved earlier in
// the same batch (which are not yet written to disk).
std::string MakeUniqueFileName(
    std::string const& baseName,
    mochi::Path const& dir,
    std::string const& extension = "",
    std::function<bool(mochi::Path const&)> const& alsoTaken = {});

// Optional case transform applied at the end of the batch-rename pipeline.
enum class BatchRenameCase { None, Uppercase, Lowercase };

// Parameters for the shared batch-rename transform: find/replace, trim front/back characters,
// prefix/suffix, and an optional case change. Shared by the asset browser (file renames) and the
// bot editor (link/joint renames).
struct BatchRenameParams {
  std::string find;
  std::string replace;
  int trimFront = 0;
  int trimBack = 0;
  std::string prefix;
  std::string suffix;
  BatchRenameCase caseChange = BatchRenameCase::None;
};

// Applies the batch-rename transform to @p original: replace-all find->replace, then trim
// trimFront/trimBack characters, then wrap with prefix/suffix, then apply the case change. Returns
// the transformed name (possibly empty if trimming consumes the whole string).
std::string ComputeBatchRenamedName(std::string const& original, BatchRenameParams const& params);

} // namespace superdex::studio

namespace ImGui {

// Style colors to be consistent across all Superdex apps.
void StyleColorsSuperdex(ImVec4 const& accentColor = ImVec4(0.000f, 0.455f, 0.898f, 1.000f));

void Separator(ImVec4 const& color);

// Pushes transparent frame/border/button style colors so per-row widgets (combos, inputs,
// checkboxes, icon buttons) blend into a table cell instead of drawing their own frames. Always
// pair with PopFramelessWidgetStyle().
void PushFramelessWidgetStyle();
void PopFramelessWidgetStyle();

bool IconSelectable(char const* label, char const* icon, float text_offset_x = 35.0f);

bool InputText(
    char const* label,
    mochi::DynamicString* str,
    ImGuiInputTextFlags flags = 0,
    ImGuiInputTextCallback callback = nullptr,
    void* user_data = nullptr);

bool InputTextMultiline(
    char const* label,
    mochi::DynamicString* str,
    ImVec2 const& size = ImVec2(0, 0),
    ImGuiInputTextFlags flags = 0,
    ImGuiInputTextCallback callback = nullptr,
    void* user_data = nullptr);

// Name InputText that highlights (kNameConflictColor) and shows a "name already used" tooltip when
// @p collides is true. Returns true if the text changed. Shared by the actor detail panels.
bool NameInputWithCollisionCheck(char const* label, mochi::DynamicString& name, bool collides);

// Caller-owned state for DeferredNameInput; keep it alive across frames.
struct DeferredNameEdit {
  mochi::DynamicString buffer; // the text being typed
  mochi::DynamicString original; // the name when the edit started
  bool active = false; // the field was being edited as of its last draw
  bool collides = false; // in: highlight `buffer` as a name conflict
  // out: set by the DeferredNameInput call that ends an edit with a new name
  struct Commit {
    std::string from;
    std::string to;
  };
  std::optional<Commit> commit;
};

// Name field for names whose edits are expensive or reorder data (e.g. bot links, which are sorted
// by name): typing edits `edit.buffer`, never `name`. The edit ends when the field loses focus
// (Enter, Tab, click away); Escape reverts. If the field was not drawn when it lost focus, or now
// shows a different name (e.g. the selection changed), the edit ends on its next draw. Sets
// `edit.commit` (old -> new name) and returns true when an edit ends with a new name; apply it to
// the item named `commit->from`, which need not be the one now shown.
bool DeferredNameInput(char const* label, mochi::DynamicString const& name, DeferredNameEdit& edit);

// Combo that picks @p value from @p names. A non-empty value that is not one of @p names (an actor
// that no longer exists) is highlighted with kNameConflictColor. Returns true if the value changed.
bool ActorNameCombo(
    char const* label,
    mochi::DynamicString& value,
    std::vector<std::string> const& names);

void RenderTargetImage(
    superdex::studio::RenderTarget const* renderTarget,
    int width = -1,
    int height = -1);
bool RenderTargetButton(
    char const* str_id,
    superdex::studio::RenderTarget const* renderTarget,
    int width = -1,
    int height = -1);

bool ViewportOrientationGizmo(
    char const* str_id,
    double const* view_matrix,
    ImVec2 center,
    float radius,
    int* out_clicked_axis,
    bool* out_dragging,
    ImFont* font,
    mochi::CoordinateSpaceConverter const& converter);

bool DragFloatXYZ(
    char const* label,
    float v[3], // NOLINT(modernize-avoid-c-arrays) Array parameters are pointers.
    float v_speed = 1.0f,
    float v_min = 0.0f,
    float v_max = 0.0f,
    char const* format = "%.4f",
    ImGuiSliderFlags flags = 0);

// Platform-specific UV defaults for render target display
#if MOCHI_PLATFORM_MACOS
// Metal: texture origin is top-left, matches ImGui - no flip needed
inline constexpr ImVec2 kDefaultRenderTargetUV0{0, 0};
inline constexpr ImVec2 kDefaultRenderTargetUV1{1, 1};
#else
// OpenGL: texture origin is bottom-left, ImGui expects top-left - flip Y
inline constexpr ImVec2 kDefaultRenderTargetUV0{0, 1};
inline constexpr ImVec2 kDefaultRenderTargetUV1{1, 0};
#endif

bool AssetThumbnail(
    char const* str_id,
    ImTextureID image,
    float thumb_size,
    ImU32 stripe_color,
    ImVec2 const& uv0 = kDefaultRenderTargetUV0,
    ImVec2 const& uv1 = kDefaultRenderTargetUV1,
    int num_checker = 10);

bool SimpleAssetThumbnail(
    char const* str_id,
    float thumb_size,
    char const* icon,
    ImFont const* icon_font,
    ImU32 stripe_color);

bool FolderThumbnail(
    char const* str_id,
    float thumb_size,
    ImFont const* icon_font,
    ImU32 icon_color);

struct TileRenameState {
  std::string buffer;
  bool valid = true;
  std::function<void(std::string const& newName)> onFinished;
  std::function<void()> onCanceled;
};

enum AssetTileState { AssetTileState_None, AssetTileState_Unsaved, AssetTileState_ReadOnly };

bool AssetTile(
    char const* str_id,
    ImTextureID image,
    float image_size,
    char const* name,
    char const* type,
    ImFont const* small_font,
    ImU32 stripe_color,
    AssetTileState state = AssetTileState_None,
    bool selected = false,
    char const* extra_icon = nullptr,
    ImU32 extra_icon_color = IM_COL32_BLACK_TRANS,
    ImVec2 const& uv0 = kDefaultRenderTargetUV0,
    ImVec2 const& uv1 = kDefaultRenderTargetUV1,
    int num_checker = 10,
    TileRenameState* rename = nullptr);

bool SimpleAssetTile(
    char const* str_id,
    float tile_size,
    char const* icon,
    ImFont const* icon_font,
    char const* name,
    char const* type,
    ImFont const* small_font,
    ImU32 stripe_color,
    bool selected = false,
    TileRenameState* rename = nullptr);

bool FolderTile(
    char const* str_id,
    float tile_size,
    ImFont const* icon_font,
    char const* name,
    ImFont const* small_font,
    ImU32 icon_color,
    bool selected = false,
    TileRenameState* rename = nullptr);

// Renders a 64px asset thumbnail slot for @p assetPath with a picker and browser locator.
// Returns true when the slotted path changes (picker, drag-drop or clear). Double-clicking the
// thumbnail opens the asset's editor. Pass @p acceptDragDropPayload = false and @p showClearButton
// = false to render a read-only (locked) slot that can still be viewed and browsed to but not
// reassigned or cleared.
bool AssetSlot(
    char const* label,
    mochi::DynamicString& assetPath,
    superdex::studio::AssetManager const& assetManager,
    superdex::studio::SuperDexStudio* studio,
    superdex::studio::AssetType assetType,
    bool acceptDragDropPayload,
    bool showClearButton = true);

// The same, accepting an asset of any of @p assetTypes (the first one colors an empty slot).
bool AssetSlot(
    char const* label,
    mochi::DynamicString& assetPath,
    superdex::studio::AssetManager const& assetManager,
    superdex::studio::SuperDexStudio* studio,
    std::span<superdex::studio::AssetType const> assetTypes,
    bool acceptDragDropPayload,
    bool showClearButton = true);

bool DragReal(
    char const* label,
    mochi::real* value,
    float v_speed = 0.01f,
    float v_min = 0.0f,
    float v_max = 0.0f,
    char const* format = "%.4f",
    float scale = 1.0f);

bool DragReal3(
    char const* label,
    mochi::Real3& value,
    float v_speed = 0.01f,
    float v_min = 0.0f,
    float v_max = 0.0f,
    char const* format = "%.4f",
    float scale = 1.0f);

bool DragRealXYZ(
    char const* label,
    mochi::Real3& value,
    float v_speed = 0.01f,
    float v_min = 0.0f,
    float v_max = 0.0f,
    char const* format = "%.4f",
    ImGuiSliderFlags flags = 0,
    float scale = 1.0f);

bool DragInertia(
    char const* label,
    mochi::Real6& value,
    float v_speed = 0.01f,
    float v_min = 0.0f,
    float v_max = 0.0f);

enum class QuaternionMode {
  XYZW, // Raw quaternion components (default)
  RPY // Roll-Pitch-Yaw angles in radians
};

bool DragQuaternion(
    char const* label,
    mochi::Quaternion& value,
    QuaternionMode mode = QuaternionMode::RPY);

bool DragQuaternion(
    char const* label,
    float* x,
    float* y,
    float* z,
    float* w,
    QuaternionMode mode = QuaternionMode::XYZW);

bool DragTransformRT(char const* label, mochi::Quaternion& rotation, mochi::Real3& translation);
bool DragTransformRT(char const* label, mochi::TransformRT& value);

// Filter controlling which joint types are offered by ComboArticulatedJointType.
enum class ArticulatedJointTypeFilter {
  All, // All joint types.
  NoFreeCycle, // All joint types except Free and Cycle.
  HardFreeOnly, // Only Free and Hard joint types.
};

bool ComboArticulatedJointType(
    char const* label,
    mochi::ArticulatedJointType& type,
    ArticulatedJointTypeFilter filter);

bool DragOptionalReal(
    char const* label,
    std::optional<mochi::real>& value,
    float v_speed = 0.01f,
    float v_min = 0.0f,
    float v_max = 0.0f,
    char const* format = "%.6f",
    float scale = 1.0f);

bool DragOptionalRealXYZ(
    char const* label,
    std::optional<mochi::Real3>& value,
    float v_speed = 0.01f,
    float v_min = 0.0f,
    float v_max = 0.0f,
    char const* format = "%.4f",
    ImGuiSliderFlags flags = 0,
    float scale = 1.0f);

// Lays out the "icon | value | label" row format: draws @p icon in a square, vertically-centered
// cell the width of a checkbox, then advances the cursor and sets the next item's width so that a
// single following labeled widget (e.g. InputFloat, DragReal, a combo) left-aligns with the value
// column of checkbox-fronted rows (see @ref DragOptionalReal) and shares their right edge. Shows
// @p tooltip on hover when non-null. Call exactly one item immediately afterwards.
void IconInputPrefix(char const* icon, char const* tooltip = nullptr);

bool TextButton(char const* label);

// A button that opens popup @p popupId, with @p tooltip on hover.
void PopupButton(char const* label, char const* popupId, char const* tooltip);

// An eye that shows or hides something in the viewport: open while it is shown, slashed and dimmed
// while hidden. Returns true when clicked.
bool VisibilityToggle(char const* id, bool hidden);
// The narrow column a hierarchy table keeps for its VisibilityToggle.
void TableSetupVisibilityColumn();
// TableHeadersRow for a table whose last column is TableSetupVisibilityColumn: that column's header
// holds an eye for the whole table, slashed while @p anyHidden. Returns true when it is clicked;
// the caller then shows everything if anything is hidden, and hides everything otherwise.
bool TableHeadersRowWithVisibilityToggle(bool anyHidden);

bool ButtonColored(char const* label, ImVec4 const& color, ImVec2 const& size = ImVec2(0, 0));

// Renders one segment of a split-button (e.g. a toggle joined to a dropdown caret). Only the
// corners in @p corners are rounded, so two adjacent segments butt together into a single pill with
// a flat seam between them. When @p active is true the segment is filled with the accent color used
// by active toolbar buttons; hover/press states are handled as usual. The glyph is centered within
// the segment regardless of its width (so a narrow caret stays centered), and it rounds to half the
// height to match fully-rounded pill buttons. Returns true when clicked.
bool SplitButtonSegment(char const* label, ImVec2 size, ImDrawFlags corners, bool active);

bool ColorSwatchButton(
    char const* label,
    ImU32 swatch_color,
    bool grayed_out = false,
    float width = 0.0f);

void HoverableSeparatorText(char const* label);

// Tooltip for the most recently submitted item, wrapping long text over several lines instead of
// running off the screen edge. Shown even when the item is disabled. Use instead of SetTooltip for
// prose (SetTooltip never wraps, so the caller would have to hard-code newlines).
void ItemTooltipWrapped(char const* text);

// Read-only, selectable (and so copyable) multi-line text block. Sized to its content up to
// @p maxLines, after which it scrolls. Pass a monospace @p font (may be null) when the text has
// space-padded columns to line up.
void ReadOnlyTextBlock(
    char const* id,
    std::string const& text,
    ImFont* font = nullptr,
    int maxLines = 10);

// True/False dropdown, the shape reflected bool fields get. Preferred over Checkbox in settings
// panels: it fills the value column like the drag widgets do, with the value centered to match
// them. Returns true when the value changed.
bool BoolCombo(char const* label, bool* value);

// Widget override callback type. Return true to skip the default widget for this field.
using SimpleReflectionWidgetOverride =
    bool (*)(char const* label, SReflect::FieldTypeInfo const& fieldInfo, void* fieldPtr);

// Per-field read-only predicate. Complements Attribute_ReadOnly for state the reflection metadata
// cannot know, such as a field the loaded asset supplies. Matching fields are drawn disabled.
using SimpleReflectionReadOnlyPredicate = bool (*)(SReflect::FieldTypeInfo const& fieldInfo);

// Render editable widgets for all reflected fields of a struct (type-erased entry point).
bool SimpleReflectionStruct(
    SReflect::StructTypeInfo const& typeInfo,
    void* structPtr,
    SimpleReflectionWidgetOverride overrideFn = nullptr,
    SimpleReflectionReadOnlyPredicate readOnlyFn = nullptr);

// Render editable widgets for all reflected fields of a struct (template convenience wrapper).
template <typename T>
bool SimpleReflectionStruct(
    T& value,
    SimpleReflectionWidgetOverride overrideFn = nullptr,
    SimpleReflectionReadOnlyPredicate readOnlyFn = nullptr) {
  auto const& typeInfo = SReflect::GetTypeInfo<T>();
  return SimpleReflectionStruct(
      static_cast<SReflect::StructTypeInfo const&>(typeInfo), &value, overrideFn, readOnlyFn);
}

// Labels the elements of resizable arrays SimpleReflectionStruct draws until the matching pop, e.g.
// joint names for per-DOF arrays, and flags such arrays whose length differs. @p labels must stay
// alive until then.
void PushReflectionArrayLabels(std::span<std::string const> labels);
void PopReflectionArrayLabels();

// Render an editable combo for a reflected enum (type-erased entry point).
bool SimpleReflectionEnum(char const* label, SReflect::EnumTypeInfo const& enumInfo, void* enumPtr);

// Render an editable combo for a reflected enum (template convenience wrapper).
template <typename T>
bool SimpleReflectionEnum(char const* label, T& value) {
  auto const& enumInfo = static_cast<SReflect::EnumTypeInfo const&>(SReflect::GetTypeInfo<T>());
  return SimpleReflectionEnum(label, enumInfo, &value);
}

// Renders the "Inertial Properties" section: a setup combo (Default / Density Only / Mass Only /
// Mass,COM,MOI / Density,COM,MOI) plus the conditional density/mass/COM/inertia widgets. Operates
// directly on the optional inertial fields shared by rigid actors and articulated links. Returns
// true if any value changed.
bool InertialProperties(
    std::optional<mochi::real>& density,
    std::optional<mochi::real>& mass,
    std::optional<mochi::Real3>& centerOfMass,
    std::optional<mochi::Real6>& momentOfInertia);

// Renders a model editor section (asset slot + link/unlink toggle + transform + scale) under a
// SeparatorText(label). When the link toggle is enabled and the corresponding `other*` pointers
// are non-null, edits to rotation/translation/scale are mirrored onto them, keeping the Mochi-model
// and render-model transforms in sync. Sets `modelChanged` when the asset path changes. Returns
// true if any value changed. With uniformMagnitudeScale, editing one scale axis updates all
// magnitudes while preserving each axis's sign.
bool ModelEditor(
    char const* label,
    superdex::studio::SuperDexStudio* studio,
    superdex::studio::AssetType assetType,
    mochi::DynamicString& path,
    mochi::Real3& scale,
    mochi::Quaternion& rotation,
    mochi::Real3& translation,
    mochi::Real3* otherScale,
    mochi::Quaternion* otherRotation,
    mochi::Real3* otherTranslation,
    superdex::studio::AssetManager const& assetManager,
    bool acceptDragDropPayload,
    bool& modelChanged,
    bool uniformMagnitudeScale = false);

// Renders a "Collision / Contact" section under a SeparatorText(label): collider-type combo,
// contact params, boundary element type, and (only when @p boundarySubsampling is non-null) the
// boundary-subsampling checkbox + density + strategy. Pass null for actor types with no
// boundary-subsampling field (e.g. soft actors). Returns true if any value changed.
bool CollisionContact(
    char const* label,
    mochi::ColliderType& colliderType,
    mochi::ContactParams& contact,
    mochi::ActorBoundaryElementType& boundaryElementType,
    std::optional<mochi::BoundarySubsamplingParams>* boundarySubsampling = nullptr);

// The Mochi Model and Render Model editors of a rigid, soft, rod or nested soft actor actor,
// cross-wired (link transforms) so a linked render model keeps its offset in step with the shape's.
// Their scales are not linked: the actor scale already applies to both. Returns whether either
// edited a path, scale or offset; @p modelChanged is set only when a path changes.
template <typename ActorPrefab>
bool ActorModelEditors(
    superdex::studio::SuperDexStudio* studio,
    superdex::studio::AssetManager const& assetManager,
    ActorPrefab& actor,
    bool& modelChanged,
    bool uniformMagnitudeScale = false) {
  bool const mochiModelEdited = ImGui::ModelEditor(
      "Mochi Model",
      studio,
      superdex::studio::AssetType::MochiModel,
      actor.shapeFile,
      actor.scale,
      actor.shapeRotation,
      actor.shapeTranslation,
      nullptr,
      &actor.renderModelRotation,
      &actor.renderModelTranslation,
      assetManager,
      true,
      modelChanged,
      uniformMagnitudeScale);
  bool const renderModelEdited = ImGui::ModelEditor(
      "Render Model",
      studio,
      superdex::studio::AssetType::RenderModel,
      actor.renderModelFile,
      actor.renderModelScale,
      actor.renderModelRotation,
      actor.renderModelTranslation,
      nullptr,
      &actor.shapeRotation,
      &actor.shapeTranslation,
      assetManager,
      true,
      modelChanged);
  return mochiModelEdited || renderModelEdited;
}

// Renders a "Material" section for a soft material: a constitutive-model dropdown that reveals only
// the selected model's parameters, plus the shared density. Returns true if anything changed.
bool SoftMaterialEditor(mochi::SoftMaterialParams& material);

// Renders the editable fields of a nested soft actor, all but its name and link: its energy terms,
// its Mochi and render models, material and contact. Its models are placed in the skeleton's frame
// and shown relative to @p rootFromLink, its link at the zero pose. Shared by the Prefab and Bot
// Editors. Sets @p restage when an edit changes what the stage draws, and @p modelChanged when a
// model path changes. Returns true if any value changed.
bool NestedSoftActorEditor(
    mochi::prefab::NestedSoftActorPrefab& soft,
    mochi::TransformRT const& rootFromLink,
    superdex::studio::SuperDexStudio* studio,
    superdex::studio::AssetManager const& assetManager,
    bool& restage,
    bool& modelChanged);

// The edits a NestedSoftActorDetails section made.
struct NestedSoftActorDetailsEdits {
  bool changed = false;
  bool restage = false; // an edit changes what the stage draws
  bool modelChanged = false; // a model path changed
  std::optional<DeferredNameEdit::Commit> rename; // the name committed, already applied
};

// Renders nested soft actor @p soft: its name, which an edit renames once committed to a name
// without a path separator that @p nameIsFree accepts, and its NestedSoftActorEditor fields.
// Shared by the Prefab and Bot Editors.
NestedSoftActorDetailsEdits NestedSoftActorDetails(
    mochi::prefab::NestedSoftActorPrefab& soft,
    mochi::TransformRT const& rootFromLink,
    std::function<bool(std::string_view)> const& nameIsFree,
    DeferredNameEdit& nameEdit,
    superdex::studio::SuperDexStudio* studio,
    superdex::studio::AssetManager const& assetManager);

// The edits a NestedSoftActorsList requested.
struct NestedSoftActorsListEdits {
  bool add = false;
  int duplicate = -1;
  int remove = -1;
};

// The kinds of hierarchy rows, each shown with its own icon.
enum class HierarchyIcon { Rigid, Soft, Rod, Shell, Articulated, Link, NestedPrefab, Skin };

// @p name after the icon of @p kind.
std::string IconLabel(HierarchyIcon kind, std::string_view name);

// Lists the nested soft actors @p softs, selecting one into @p selected, with Add, Duplicate and
// Delete buttons when @p editable. Returns the edits clicked.
NestedSoftActorsListEdits NestedSoftActorsList(
    mochi::Span<mochi::prefab::NestedSoftActorPrefab const> softs,
    int& selected,
    bool editable);

// The edits a NestedSoftActorRow requested.
struct NestedSoftActorRowEdits {
  bool select = false;
  bool duplicate = false;
  bool remove = false;
  bool toggleHidden = false;
};

// A hierarchy table row for @p soft, indented by @p indent (0 for the default): its name, greyed
// when
// @p greyed, a context menu with Duplicate and Delete when @p editable (Delete only when
// @p removable), and a visibility toggle when @p hidden is set.
NestedSoftActorRowEdits NestedSoftActorRow(
    mochi::prefab::NestedSoftActorPrefab const& soft,
    int id,
    bool selected,
    float indent,
    bool editable,
    bool removable,
    bool const* hidden,
    bool greyed = false);

// Draws the modal popup @p id (opened with OpenPopup) that picks the Mochi model of a new soft
// actor into @p shapeFile. Returns true when the user adds it.
bool AddNestedSoftActorPopup(
    char const* id,
    mochi::DynamicString& shapeFile,
    superdex::studio::SuperDexStudio* studio,
    superdex::studio::AssetManager const& assetManager);

// Renders the editable widgets for an articulated link's shared (base-class) fields: Info
// (name/layer/hasGravity), the "Parent Joint From Link" transform, inertial properties, the Mochi
// and render model editors (cross-wired so their transforms stay in sync), and collision/contact.
// Does not push an ID scope; callers should wrap in a PushID to disambiguate from sibling editors.
// Sets `modelChanged` when a model asset path changes. Returns true if any value changed.
// With `nameEdit`, the Name field is a DeferredNameInput: name edits are not applied to `link` nor
// reported through the return value; the caller applies `nameEdit->commit`.
bool ArticulatedLinkEditor(
    mochi::prefab::ArticulatedLinkPrefab& link,
    superdex::studio::SuperDexStudio* studio,
    superdex::studio::AssetManager const& assetManager,
    bool acceptDragDropPayload,
    bool& modelChanged,
    DeferredNameEdit* nameEdit = nullptr);

// Renders the editable widgets for an articulated joint's shared (base-class) fields: Info
// (name + joint-type combo, filtered by `isRoot`), the "Parent Link From Joint" transform, the
// axis/limits section (including scalar<->axis limit reprojection), and the friction/inertia
// dynamics. Does not push an ID scope; callers should wrap in a PushID to disambiguate from sibling
// editors. Excludes bot-specific fields (e.g. effort limit). Returns true if any value changed.
bool ArticulatedJointEditor(mochi::prefab::ArticulatedJointPrefab& joint, bool isRoot);

// One joint DoF's position (rad or m): a SliderFloat within [minLimit, maxLimit] when both are
// finite, else a DragFloat. Revolute and spherical DoFs are shown in degrees, prismatic in meters.
// Returns true if @p position changed.
bool JointDofEditor(
    char const* label,
    mochi::ArticulatedJointType type,
    mochi::real minLimit,
    mochi::real maxLimit,
    mochi::real& position);

// Renders the joint-pose editor for a built bot: preset buttons (Zero / Min / Max / Mid / Random,
// produced via superdex::robotics::MakeBotPose) followed by one limit-aware widget per DOF -- a
// SliderFloat when the joint has finite limits, otherwise a DragFloat. Revolute and spherical DOFs
// are shown in degrees, prismatic DOFs in meters. Resizes @p pose to the bot's DOF count. Does not
// render a section header (callers frame it, e.g. with HoverableSeparatorText). No-op returning
// false if
// @p builtPrefab has no DOFs. Returns true if @p pose changed.
bool JointPoseEditor(
    superdex::robotics::BotPrefab const& builtPrefab,
    mochi::DynamicArray<mochi::real>& pose);

// Renders the batch-rename input controls (Find, Replace, "Trim Front/Back" SliderInt2, Prefix,
// Suffix, "Case Change" combo) operating directly on @p params. @p trimMax caps the trim sliders
// (callers derive it from their entry set's longest name). Returns true if any input changed.
bool BatchRenameInputs(superdex::studio::BatchRenameParams& params, int trimMax);

// Renders the two-column "Old Name -> New Name" preview table (frozen header, vertical scroll).
// @p oldNames, @p newNames, and @p rowInvalid are parallel arrays. Rows flagged in @p rowInvalid
// render the new name in red, showing "<empty>" when the new name is empty. Callers handle their
// own empty-state (no entries) messaging.
void BatchRenamePreviewTable(
    std::vector<std::string> const& oldNames,
    std::vector<std::string> const& newNames,
    std::vector<bool> const& rowInvalid,
    float heightPx = 300.0f);

} // namespace ImGui
