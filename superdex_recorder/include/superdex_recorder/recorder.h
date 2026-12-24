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

#include <superdex_recorder/export.h>

#include <mochi_core/utils/error.h>
#include <mochi_core/utils/log.h>
#include <mochi_core/utils/span.h>
#include <mochi_core/utils/transform_rt.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

/* Unreal builds against this header and the recorders' headers without Rerun on its include path.
 * Only series.h may include Rerun. */
namespace rerun {
class RecordingStream;
} // namespace rerun

namespace superdex::recorder {

namespace detail {
class ChunkPool;
class ChunkWriter;
struct SeriesChunk;
} // namespace detail

class Series;
class ScalarSeries;
class TransformSeries;
class Arrow3DSeries;
class Points3DSeries;
class DeformableMeshSeries;
class TextSeries;
class PlotSeries;
class EncodedImageSeries;

/** @brief Episode schema name stored in each recording. */
inline constexpr std::string_view kSchemaName = "superdex.episode";
/** @brief Major version of the recorded episode schema. */
inline constexpr uint32_t kSchemaVersionMajor = 1;
/** @brief Minor version of the recorded episode schema. */
inline constexpr uint32_t kSchemaVersionMinor = 2;
/** @brief Coordinate axes: forward, left, up. */
inline constexpr std::string_view kSchemaCoordinateSpace = "FLU";
/** @brief Recorded length units per meter. */
inline constexpr double kSchemaUnitsPerMeter = 1.0;

/** @brief Frame and timeline values shared by samples from one simulation step. */
struct SampleTime {
  /** @brief Frame number, no greater than INT64_MAX.
   * A series may repeat a frame at a strictly later simulation time. */
  uint64_t frame;
  /** @brief Simulation time [s], finite and non-negative; orders samples within a frame. */
  double simulationTimeSec;
  /** @brief Wall-clock time of the sample since its episode began [s].
   * Obtain it from @ref Episode::GetWallTimeSec; it is recorded on the wall_time timeline. Unset
   * records no wall time. Compared with simulation time, it shows when samples were late or
   * missing. Supply it consistently within each series; values must be finite, non-negative and
   * non-decreasing. */
  std::optional<double> wallTimeSec;
};

/** @brief Identifies one Rerun component column and its archetype. */
struct ComponentField {
  /** @brief Non-empty archetype name associated with the component. */
  std::string archetype;
  /** @brief Non-empty component name, unique among a scalar series' fields. */
  std::string component;
};

/** @brief Output directory and per-series buffering limits. */
struct RecorderConfig {
  /** @brief Directory created by @ref Recorder::BeginEpisode to hold committed .rrd files. */
  std::filesystem::path outputDirectory;
  /** @brief Buffered-byte threshold per series, at most 1 GB; zero disables it and buffer reuse.
   * A chunk can exceed the threshold by one sample. */
  size_t chunkMaxBytes = 8'000'000; // 8 MB
  /** @brief Chunk span in simulation time [s]; must be finite and non-negative.
   * Zero disables this limit. With both limits disabled, rows are written at commit. */
  double chunkMaxDurationSec = 10.0;
};

/** @brief Application-provided string properties stored once with the episode. */
struct EpisodeMetadata {
  /** @brief Property keys must not be empty; values are stored without interpretation. */
  std::map<std::string, std::string> properties;
};

/** @brief Owns one transactional RRD and its sample series.
 * A writer thread writes the series in chunks; constants are buffered until commit. Returned
 * series pointers belong to the episode and must not outlive it. Writes require an active episode;
 * stop appending before committing or aborting. Failures are reported through mochi::Error. */
class SUPERDEX_RECORDER_API Episode final {
  MOCHI_DECLARE_NO_COPY_NO_MOVE(Episode)

 public:
  /** @brief Discards an uncommitted episode; waits for an outstanding asynchronous commit. */
  ~Episode();

  /** @cond */
  /* Keep allocation and deletion in the recorder library's heap, even when a module with its own
   * allocator deletes the episode that BeginEpisode returned. */
  static void* operator new(size_t size);
  static void operator delete(void* episode);
  /** @endcond */

  /** @brief Creates an episode-owned series with non-empty, uniquely named scalar fields.
   * All series factories require a non-empty entity path not already used by another series;
   * they return nullptr on failure. */
  ScalarSeries* CreateScalarSeries(
      std::string_view entityPath,
      std::vector<ComponentField> const& fields,
      mochi::Error& error);

  /** @brief Creates an episode-owned translation and quaternion series for viewing. */
  TransformSeries* CreateTransformSeries(std::string_view entityPath, mochi::Error& error);

  /** @brief Creates an episode-owned series of 3D arrow batches. */
  Arrow3DSeries* CreateArrow3DSeries(std::string_view entityPath, mochi::Error& error);

  /** @brief Creates an episode-owned series of 3D point batches. */
  Points3DSeries* CreatePoints3DSeries(std::string_view entityPath, mochi::Error& error);

  /** @brief Creates an episode-owned mesh series with fixed triangles and color.
   * Triangle indices are complete triples indexing numVertices; samples supply the moving vertices
   * and their normals. */
  DeformableMeshSeries* CreateDeformableMeshSeries(
      std::string_view entityPath,
      size_t numVertices,
      mochi::Span<uint32_t const> triangleIndices,
      std::array<uint8_t, 4> const& color,
      mochi::Error& error);

  /** @brief Creates an episode-owned text series with a non-empty component and archetype.
   * Each sample holds all texts of one frame, such as several events in one simulation step. */
  TextSeries*
  CreateTextSeries(std::string_view entityPath, ComponentField const& field, mochi::Error& error);

  /** @brief Creates an episode-owned series of double values for the viewer's scalar plot. */
  PlotSeries* CreatePlotSeries(std::string_view entityPath, mochi::Error& error);
  /* Records one encoded image (a JPEG or PNG file's bytes) per sample, which the viewer decodes. */
  EncodedImageSeries* CreateEncodedImageSeries(
      std::string_view entityPath,
      std::string_view mediaType,
      mochi::Error& error);

  /** @brief Buffers one text as a static component, written at commit. */
  void WriteConstantText(
      std::string_view entityPath,
      ComponentField const& field,
      std::string_view value,
      mochi::Error& error);

  /** @brief Buffers a static text batch; the last batch for the same component wins. */
  void WriteConstantTexts(
      std::string_view entityPath,
      ComponentField const& field,
      mochi::Span<std::string const> values,
      mochi::Error& error);

  /** @brief Buffers a static double batch; the last batch for the same component wins. */
  void WriteConstantScalars(
      std::string_view entityPath,
      ComponentField const& field,
      mochi::Span<double const> values,
      mochi::Error& error);
  /** @brief Buffers a static row of unsigned 32-bit indices, such as mesh triangle indices. */
  void WriteConstantIndices(
      std::string_view entityPath,
      ComponentField const& field,
      mochi::Span<uint32_t const> values,
      mochi::Error& error);

  /** @brief Buffers a static pose as XYZ translation [m] and an XYZW quaternion. */
  void WriteConstantPose(
      std::string_view entityPath,
      ComponentField const& translationField,
      ComponentField const& quaternionField,
      std::array<double, 3> const& translation,
      std::array<double, 4> const& quaternionXyzw,
      mochi::Error& error);

  /** @brief Buffers a static transform as translation and quaternion components. */
  void WriteConstantPose(
      std::string_view entityPath,
      ComponentField const& translationField,
      ComponentField const& quaternionField,
      mochi::TransformRT const& transform,
      mochi::Error& error);

  /** @brief Buffers a flat-shaded static triangle mesh and RGBA color for viewing.
   * Positions and triangle indices are complete triples; indices must address existing vertices.
   * Zero-area triangles are omitted. Positions are relative to the entity's transform [m]. */
  void WriteMesh(
      std::string_view entityPath,
      mochi::Span<float const> vertexPositions,
      mochi::Span<uint32_t const> triangleIndices,
      std::array<uint8_t, 4> const& color,
      mochi::Error& error);

  /** @brief Buffers a static 3D model file (such as a binary glTF, media type
   * "model/gltf-binary") drawn at each of @p instancePoses (relative to the entity's transform)
   * at the matching @p instanceScales, for render-only scenery that is not simulated.
   * Both spans are non-empty and the same length; the file is stored in the recording. */
  void WriteAsset3D(
      std::string_view entityPath,
      mochi::Span<uint8_t const> bytes,
      std::string_view mediaType,
      mochi::Span<mochi::TransformRT const> instancePoses,
      mochi::Span<std::array<float, 3> const> instanceScales,
      mochi::Error& error);

  /** @brief Labels a @ref Points3DSeries as a skeleton with fixed connections and color.
   * Point i is keypointNames[i]; each connection joins two valid keypoint indices. The radius [m]
   * must be finite and positive. */
  void WriteKeypointSkeleton(
      std::string_view entityPath,
      std::string_view label,
      mochi::Span<std::string const> keypointNames,
      mochi::Span<std::array<uint16_t, 2> const> connections,
      std::array<uint8_t, 4> const& color,
      float keypointRadiusMeters,
      mochi::Error& error);

  /** @brief Writes the remaining rows and constants, then publishes the file before returning.
   * @ref CommitSync, @ref CommitAsync and @ref Abort may run on any thread once appending has
   * stopped. */
  void CommitSync(mochi::Error& error);

  /** @brief Starts commit without waiting for publication.
   * The error argument reports only failures found before returning. The writer then publishes the
   * file, or logs the failure and deletes it. Use @ref WaitForCommit to report background failures;
   * destroying the episode waits for completion. */
  void CommitAsync(mochi::Error& error);

  /** @brief True after a successful @ref CommitSync or a finished @ref CommitAsync, even on
   * failure.
   */
  [[nodiscard]] bool IsCommitFinished() const;

  /** @brief Waits for a started commit and reports any background failure.
   * Returns at once after a successful @ref CommitSync. Call it on the thread that committed. */
  void WaitForCommit(mochi::Error& error);

  /** @brief Discards the temporary file and seals all series, logging the supplied reason.
   * A committed or already discarded episode cannot be aborted. */
  void Abort(std::string_view reason, mochi::Error& error);

  /** @brief Returns the episode's UUID, also used as its recording filename. */
  [[nodiscard]] std::string const& GetEpisodeId() const;

  /** @brief Returns the final .rrd path, which is published only by a successful commit. */
  [[nodiscard]] std::filesystem::path const& GetOutputPath() const;

  /** @brief Whether the episode still accepts series and constant writes. */
  [[nodiscard]] bool IsActive() const;

  /** @brief Returns monotonic time [s] since the episode began, for @ref SampleTime::wallTimeSec.
   */
  [[nodiscard]] double GetWallTimeSec() const;

 private:
  friend class Recorder;

  enum class State {
    Active,
    CommitFailed,
    Committed,
    Aborted,
  };

  struct StaticRows;
  struct SeriesPaths;

  Episode(
      std::string episodeId,
      std::filesystem::path temporaryPath,
      std::filesystem::path outputPath,
      std::unique_ptr<rerun::RecordingStream> stream,
      RecorderConfig const& config,
      std::shared_ptr<detail::ChunkPool> pool);

  void ValidateWrite(mochi::Error& error) const;
  void ValidateSeriesPath(std::string_view entityPath, mochi::Error& error) const;
  void AddSeries(std::unique_ptr<Series> series);
  void SealSeries();
  /* Seals the series and submits their remaining rows to the writer. */
  void BeginCommit(mochi::Error& error);
  /* Writes the constants and renames the file into place once every chunk is written. */
  void PublishFile(mochi::Error& error);
  void DiscardTemporaryFile(mochi::Error* error);
  [[nodiscard]] bool RemoveTemporaryFile(mochi::Error* error);

  std::string _episodeId;
  std::filesystem::path _temporaryPath;
  std::filesystem::path _outputPath;
  std::unique_ptr<rerun::RecordingStream> _stream;
  std::unique_ptr<StaticRows> _staticRows;
  std::vector<std::unique_ptr<Series>> _series;
  // The series' entity paths, so that creating a series checks for a duplicate in constant time.
  std::unique_ptr<SeriesPaths> _seriesPaths;
  // Declared after _stream so that it stops before the stream is destroyed.
  std::unique_ptr<detail::ChunkWriter> _writer;
  State _state = State::Active;
  // The failure of a CommitAsync, set on the writer thread and read once it has stopped.
  mochi::Error _commitError;
  std::chrono::steady_clock::time_point _startTime = std::chrono::steady_clock::now();
};

/** @brief Starts transactional episode recordings in one output directory.
 * Keep one recorder for consecutive episodes: their series continue in the buffers of earlier
 * episodes' chunks rather than growing new ones while recording. The recorder keeps the buffers of
 * up to two chunks per entity path, each of at most about four times @ref
 * RecorderConfig::chunkMaxBytes, while it or any of its episodes exists; it frees those of paths
 * its episodes stop recording. A zero @ref RecorderConfig::chunkMaxBytes disables this reuse. */
class SUPERDEX_RECORDER_API Recorder final {
  MOCHI_DECLARE_NO_COPY_NO_MOVE(Recorder)

 public:
  /** @brief Copies configuration; @ref BeginEpisode validates it when opening a recording. */
  explicit Recorder(RecorderConfig const& config);
  ~Recorder();

  /** @brief Starts an independently owned episode, creating the output directory if needed.
   * Returns nullptr and sets error for invalid settings, empty property keys or file-open failures.
   * Recordings remain temporary until committed; the recorder need not outlive its episodes. */
  std::unique_ptr<Episode> BeginEpisode(EpisodeMetadata const& metadata, mochi::Error& error) const;

 private:
  RecorderConfig _config;
  // Written chunks' buffers, which the series of its episodes continue in.
  std::shared_ptr<detail::ChunkPool> _pool;
};

/** @brief Sets Mochi's log callback inside this library.
 * A shared library can hold its own copy of the callback, and on Windows always does, so a host
 * that loads this library passes its callback here. */
SUPERDEX_RECORDER_API void SetLogCallback(mochi::LogFn const& callback);

namespace detail {
// Not exported: they return std::string, which must not cross the DLL boundary.
std::string EncodeEntityPathSegment(std::string_view segment);
/* Names a robot's entities after its articulated actor's name, or "robot" if that is null or
 * empty. */
std::string RobotEntityId(char const* actorName);
/* Returns world/shadows/<robot>/<id>. Every kind of shadow builds its path here, so the episode
 * rejects two shadows with one ID on one robot. */
std::string ShadowEntityPath(char const* actorName, std::string_view id, mochi::Error& error);
} // namespace detail

} // namespace superdex::recorder
