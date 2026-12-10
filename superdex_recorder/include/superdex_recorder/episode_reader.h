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

#include <mochi_core/utils/error.h>
#include <mochi_core/utils/span.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::recorder {

/** @brief Names one component column of one entity. */
struct EpisodeComponent {
  /** @brief Entity path as written, without a leading slash, such as "data/physics/frames". */
  std::string entityPath;
  /** @brief Recorded component name, including its namespace or archetype prefix. */
  std::string component;
  /** @brief Whether the component has static rows, with no frame timeline. */
  bool isStatic = false;
};

/** @brief The rows of one component on one entity, ordered by frame.
 * Rows at the same frame keep their recorded order. Row i holds the values from offsets[i] up to
 * offsets[i + 1]. */
struct ScalarRows {
  /** @brief Frame number of each row. */
  std::vector<int64_t> frames;
  /** @brief Simulation time of each row [ns]. */
  std::vector<int64_t> simulationTimesNs;
  /** @brief Row boundaries into values, including the final end offset. */
  std::vector<size_t> offsets{0};
  /** @brief Flattened row values, converted from float or double to double. */
  std::vector<double> values;

  /** @brief Returns the number of temporal rows. */
  [[nodiscard]] size_t GetNumRows() const {
    return frames.size();
  }

  /** @brief Returns a view into one row; row must be less than @ref GetNumRows. */
  [[nodiscard]] mochi::Span<double const> GetRow(size_t row) const {
    return {values.data() + offsets[row], offsets[row + 1] - offsets[row]};
  }
};

/** @brief Reads a SuperDex episode RRD without Rerun.
 * @ref EpisodeReader::Open loads and validates the whole file. Reads do no file I/O, and const
 * methods are safe to call concurrently. Float and double components read as double, unsigned
 * 32-bit indices as uint32_t, and XYZ triples, quaternions and triangle indices as flat rows.
 * Use `rerun rrd migrate` for files from older, unsupported Rerun releases.
 * Missing components and incompatible value types are reported through mochi::Error. */
class EpisodeReader final {
  MOCHI_DECLARE_NO_COPY_NO_MOVE(EpisodeReader)

 public:
  /** @brief Loads an episode with schema major version 1.
   * File or schema errors return nullptr. */
  static std::unique_ptr<EpisodeReader> Open(
      std::filesystem::path const& path,
      mochi::Error& error);
  ~EpisodeReader();

  /** @brief Lists components by entity path, then name, with temporal entries before static ones.
   * The returned list belongs to this reader. */
  [[nodiscard]] std::vector<EpisodeComponent> const& GetComponents() const;

  /** @brief Whether the entity has the requested component as static or temporal rows. */
  [[nodiscard]] bool
  HasComponent(std::string_view entityPath, std::string_view component, bool isStatic) const;

  /** @brief Reads the latest non-null static text row; missing or non-text components fail. */
  [[nodiscard]] std::vector<std::string> ReadStaticTexts(
      std::string_view entityPath,
      std::string_view component,
      mochi::Error& error) const;

  /** @brief Reads the latest non-null static float or double row, flattened to doubles. */
  [[nodiscard]] std::vector<double> ReadStaticScalars(
      std::string_view entityPath,
      std::string_view component,
      mochi::Error& error) const;

  /** @brief Reads the latest non-null static uint32_t row, such as mesh triangle indices. */
  [[nodiscard]] std::vector<uint32_t> ReadStaticIndices(
      std::string_view entityPath,
      std::string_view component,
      mochi::Error& error) const;

  /** @brief Reads every non-null temporal float or double row, ordered by frame.
   * Fails if the component is missing, has another value type, or lacks frame or sim_time. */
  [[nodiscard]] ScalarRows
  ReadScalars(std::string_view entityPath, std::string_view component, mochi::Error& error) const;

 private:
  struct Impl;

  explicit EpisodeReader(std::unique_ptr<Impl> impl);

  std::unique_ptr<Impl> _impl;
};

} // namespace superdex::recorder
