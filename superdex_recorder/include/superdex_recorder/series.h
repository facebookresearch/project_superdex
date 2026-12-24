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

#include <superdex_recorder/recorder.h>

#include <mochi_core/utils/error.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/span.h>
#include <mochi_core/utils/transform_rt.h>

#include <rerun.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace superdex::recorder {

namespace detail {

/* Values a series has buffered, which its episode's writer thread encodes as one chunk. */
struct SeriesRows {
  virtual ~SeriesRows();
  virtual void BuildColumns(std::vector<rerun::ComponentColumn>& output, mochi::Error& error)
      const = 0;
  /* Removes the values and keeps their capacity, for reuse. */
  virtual void Clear() = 0;
};

} // namespace detail

/** @brief A timestamped set of columns, written in chunks by its episode's writer thread.
 * Create series through @ref Episode factories; commit and abort seal them. Frame numbers never
 * decrease, and repeating a frame requires a later simulation time. Simulation and optional wall
 * times must be finite, non-negative and non-decreasing. Visualization values are stored as floats;
 * scalar series retain physics precision and plots store doubles. Component readers return stored
 * rows only; the viewer and video tool hold the latest visualization sample at or before a time. */
class SUPERDEX_RECORDER_API Series {
  MOCHI_DECLARE_NO_COPY_NO_MOVE(Series)

 public:
  virtual ~Series();

  /** @brief Number of stored samples, including rows already submitted to the writer.
   * Samples omitted because their visualization values are unchanged are not counted. */
  [[nodiscard]] size_t GetNumSamples() const;

 protected:
  /** @cond */
  explicit Series(std::string_view entityPath);

  /* Checks that time follows the previous append's time and makes it the latest, without storing
   * a sample. */
  void AdvanceTime(SampleTime time, mochi::Error& error);
  /* Stores a sample's time; the subclass then stores its numBytes of values. */
  void AppendTime(SampleTime time, size_t numBytes, mochi::Error& error);
  /** @endcond */

 private:
  friend class Episode;

  /* Moves out the buffered values and continues in reuse, if it holds empty rows of this series'
   * type, or else in new rows. */
  virtual std::unique_ptr<detail::SeriesRows> TakeRows(
      std::unique_ptr<detail::SeriesRows> reuse) = 0;
  /* Returns the buffered samples as a chunk and continues in next's empty buffers, or in new ones
   * if next has no rows. */
  detail::SeriesChunk TakeChunk(detail::SeriesChunk next);
  /* Queues the buffered samples on the writer thread as one RRD chunk. */
  void SubmitChunk();

  std::string _entityPath;
  std::vector<int64_t> _frames;
  std::vector<double> _simulationTimesSec;
  std::vector<double> _wallTimesSec; // Empty when the samples have no wall time.
  size_t _bufferedBytes = 0;
  size_t _numSamples = 0;
  detail::ChunkWriter* _writer = nullptr;
  std::optional<SampleTime> _latestTime; // May be newer than the last stored time.
  bool _sealed = false; // Rejects appends once its episode commits or is discarded.
};

/** @brief Stores one or more variable-length scalar fields per sample. */
class SUPERDEX_RECORDER_API ScalarSeries final : public Series {
 private:
  // Values keep the scene's precision. Rerun's scalar component is always 64-bit, so
  // single-precision builds store a 32-bit datatype instead.
  using Value = std::conditional_t<
      std::is_same_v<mochi::real, float>,
      rerun::encodings::Float32,
      rerun::components::Scalar>;

  struct Column {
    ComponentField field;
    std::vector<uint32_t> lengths;
    std::vector<Value> values;
  };
  struct Rows final : detail::SeriesRows {
    void BuildColumns(std::vector<rerun::ComponentColumn>& output, mochi::Error& error)
        const override;
    void Clear() override;

    std::vector<Column> columns;
  };

 public:
  /** @brief Initializes the scalar fields in construction order. */
  ScalarSeries(std::string_view entityPath, std::vector<ComponentField> const& fields);

  /** @brief Appends one scalar list per field, in construction order.
   * The field count must match; each list may vary in length between samples. */
  void Append(
      SampleTime time,
      mochi::Span<mochi::Span<mochi::real const> const> values,
      mochi::Error& error);

 private:
  std::unique_ptr<detail::SeriesRows> TakeRows(std::unique_ptr<detail::SeriesRows> reuse) override;

  std::unique_ptr<Rows> _rows = std::make_unique<Rows>();
};

/** @brief Stores one translation and quaternion per sample.
 * Unchanged float-converted transforms are omitted. The viewer and video tool hold the latest
 * sample at or before a time; component readers return only stored rows. */
class SUPERDEX_RECORDER_API TransformSeries final : public Series {
 public:
  /** @brief Initializes a translation and quaternion buffer for entityPath. */
  explicit TransformSeries(std::string_view entityPath);

  /** @brief Appends translation [m] and an XYZW quaternion relative to the entity's parent.
   * Equality is checked after conversion to stored floats; unchanged transforms advance time
   * without adding a stored sample. */
  void Append(
      SampleTime time,
      std::array<mochi::real, 3> const& translation,
      std::array<mochi::real, 4> const& quaternionXyzw,
      mochi::Error& error);

  /** @brief Appends a transform relative to the entity's parent, with translation [m]. */
  void Append(SampleTime time, mochi::TransformRT const& transform, mochi::Error& error);

 private:
  struct Rows final : detail::SeriesRows {
    void BuildColumns(std::vector<rerun::ComponentColumn>& output, mochi::Error& error)
        const override;
    void Clear() override;

    std::vector<rerun::components::Translation3D> translations;
    std::vector<rerun::components::RotationQuat> rotations;
  };

  std::unique_ptr<detail::SeriesRows> TakeRows(std::unique_ptr<detail::SeriesRows> reuse) override;

  std::unique_ptr<Rows> _rows = std::make_unique<Rows>();
  // Translation then quaternion, as stored.
  std::optional<std::array<float, 7>> _lastTransform;
};

/** @brief Stores a variable-length batch of world-space 3D arrows per sample. */
class SUPERDEX_RECORDER_API Arrow3DSeries final : public Series {
 public:
  /** @brief Initializes a 3D arrow buffer for entityPath. */
  explicit Arrow3DSeries(std::string_view entityPath);

  /** @brief Appends equally sized origin and vector batches, with world-space lengths [m]. */
  void Append(
      SampleTime time,
      mochi::Span<mochi::Real3 const> origins,
      mochi::Span<mochi::Real3 const> vectors,
      mochi::Error& error);

 private:
  struct Rows final : detail::SeriesRows {
    void BuildColumns(std::vector<rerun::ComponentColumn>& output, mochi::Error& error)
        const override;
    void Clear() override;

    std::vector<uint32_t> lengths;
    std::vector<rerun::components::Position3D> origins;
    std::vector<rerun::components::Vector3D> vectors;
  };

  std::unique_ptr<detail::SeriesRows> TakeRows(std::unique_ptr<detail::SeriesRows> reuse) override;

  std::unique_ptr<Rows> _rows = std::make_unique<Rows>();
};

/** @brief Stores variable-length batches of world-space 3D points.
 * Unchanged float-converted batches are omitted. The viewer and video tool hold the latest sample
 * at or before a time; component readers return only stored rows. */
class SUPERDEX_RECORDER_API Points3DSeries final : public Series {
 public:
  /** @brief Initializes a 3D point buffer for entityPath. */
  explicit Points3DSeries(std::string_view entityPath);

  /** @brief Appends world-space point positions [m]; an empty batch clears the visible points.
   * Unchanged float-converted positions advance time without adding a stored sample. */
  void Append(SampleTime time, mochi::Span<mochi::Real3 const> positions, mochi::Error& error);

 private:
  struct Rows final : detail::SeriesRows {
    void BuildColumns(std::vector<rerun::ComponentColumn>& output, mochi::Error& error)
        const override;
    void Clear() override;

    std::vector<uint32_t> lengths;
    std::vector<rerun::components::Position3D> positions;
  };

  std::unique_ptr<detail::SeriesRows> TakeRows(std::unique_ptr<detail::SeriesRows> reuse) override;

  std::unique_ptr<Rows> _rows = std::make_unique<Rows>();
  std::vector<rerun::components::Position3D> _lastPositions;
};

/** @brief Stores a triangle mesh whose vertices move but whose triangles do not.
 * Each sample holds every vertex's position and normal; @ref Episode::CreateDeformableMeshSeries
 * writes triangles once. Unchanged float-converted samples are omitted. The viewer and video tool
 * hold the latest sample at or before a time; component readers return only stored rows. */
class SUPERDEX_RECORDER_API DeformableMeshSeries final : public Series {
 public:
  /** @brief Initializes a mesh buffer with a fixed vertex count. */
  DeformableMeshSeries(std::string_view entityPath, size_t numVertices);

  /** @brief Appends positions [m] and normals as flat XYZ triples, one of each per vertex.
   * Unchanged float-converted values advance time without adding a stored sample. */
  void Append(
      SampleTime time,
      mochi::Span<mochi::real const> vertexPositions,
      mochi::Span<mochi::real const> vertexNormals,
      mochi::Error& error);

 private:
  struct Rows final : detail::SeriesRows {
    void BuildColumns(std::vector<rerun::ComponentColumn>& output, mochi::Error& error)
        const override;
    void Clear() override;

    std::vector<uint32_t> lengths;
    std::vector<rerun::components::Position3D> positions;
    std::vector<rerun::components::Vector3D> normals;
  };

  std::unique_ptr<detail::SeriesRows> TakeRows(std::unique_ptr<detail::SeriesRows> reuse) override;

  size_t _numVertices;
  std::unique_ptr<Rows> _rows = std::make_unique<Rows>();
  std::vector<rerun::components::Position3D> _lastPositions;
  std::vector<rerun::components::Vector3D> _lastNormals;
};

/** @brief Stores a variable-length batch of texts per frame, such as application events. */
class SUPERDEX_RECORDER_API TextSeries final : public Series {
 public:
  /** @brief Initializes the text component field for entityPath. */
  TextSeries(std::string_view entityPath, ComponentField field);

  /** @brief Records all texts of one frame; an empty sample records a frame with no text. */
  void Append(SampleTime time, mochi::Span<std::string const> texts, mochi::Error& error);

 private:
  struct Rows final : detail::SeriesRows {
    void BuildColumns(std::vector<rerun::ComponentColumn>& output, mochi::Error& error)
        const override;
    void Clear() override;

    ComponentField field;
    std::vector<uint32_t> lengths;
    std::vector<rerun::components::Text> texts;
  };

  std::unique_ptr<detail::SeriesRows> TakeRows(std::unique_ptr<detail::SeriesRows> reuse) override;

  std::unique_ptr<Rows> _rows = std::make_unique<Rows>();
};

/** @brief Stores one double per sample as Rerun's Scalars archetype for viewer plotting. */
class SUPERDEX_RECORDER_API PlotSeries final : public Series {
 public:
  /** @brief Initializes a double-valued plotting buffer for entityPath. */
  explicit PlotSeries(std::string_view entityPath);

  /** @brief Appends one double value; the application supplies its meaning and units. */
  void Append(SampleTime time, double value, mochi::Error& error);

 private:
  struct Rows final : detail::SeriesRows {
    void BuildColumns(std::vector<rerun::ComponentColumn>& output, mochi::Error& error)
        const override;
    void Clear() override;

    std::vector<rerun::components::Scalar> values;
  };

  std::unique_ptr<detail::SeriesRows> TakeRows(std::unique_ptr<detail::SeriesRows> reuse) override;

  std::unique_ptr<Rows> _rows = std::make_unique<Rows>();
};

/* @brief Stores one encoded image per sample (a JPEG's or PNG's bytes, of the series' media type),
 * which the viewer decodes. */
class SUPERDEX_RECORDER_API EncodedImageSeries final : public Series {
 public:
  EncodedImageSeries(std::string_view entityPath, std::string_view mediaType);

  void Append(SampleTime time, mochi::Span<uint8_t const> encoded, mochi::Error& error);

 private:
  struct Rows final : detail::SeriesRows {
    void BuildColumns(std::vector<rerun::ComponentColumn>& output, mochi::Error& error)
        const override;
    void Clear() override;

    std::string mediaType;
    std::vector<rerun::components::Blob> blobs;
  };

  std::unique_ptr<detail::SeriesRows> TakeRows(std::unique_ptr<detail::SeriesRows> reuse) override;

  std::unique_ptr<Rows> _rows = std::make_unique<Rows>();
};

} // namespace superdex::recorder
