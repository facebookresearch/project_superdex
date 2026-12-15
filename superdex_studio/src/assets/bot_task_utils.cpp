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

#include "assets/bot_task_utils.h"

#include <superdex_robotics/scene/bot_task.h>
#include <superdex_robotics/utils/file_utils.h>

#include <type_traits>
#include <variant>

namespace superdex::studio {

namespace {

bool SaveTask(
    superdex::robotics::BotTaskPrefab const& task,
    std::string const& path,
    std::string& error) {
  superdex::Error saveError;
  superdex::robotics::SaveParamsToFile(task, path, saveError);
  if (!saveError.IsOK()) {
    error = saveError.GetDescription();
    return false;
  }
  return true;
}

} // namespace

bool CreateBotTaskFile(std::string const& path, std::string_view name, std::string& error) {
  superdex::robotics::BotTaskPrefab task;
  task.metadata.name = mochi::DynamicString{std::string(name)};
  return SaveTask(task, path, error);
}

bool SetBotTaskName(std::string const& path, std::string_view name, std::string& error) {
  superdex::Error loadError;
  auto task = superdex::robotics::LoadBotTaskPrefabFromFile(path, loadError);
  if (!loadError.IsOK()) {
    error = loadError.GetDescription();
    return false;
  }
  task.metadata.name = mochi::DynamicString{std::string(name)};
  return SaveTask(task, path, error);
}

void RenameTaskObjectReferences(
    superdex::robotics::TerminationCriteria& criteria,
    std::string_view from,
    std::string_view to) {
  if (from.empty()) {
    return;
  }
  // A reference names a spawn, or a sub-actor of one as "<spawn>.<sub>".
  auto const rename = [&](mochi::DynamicString& ref) {
    std::string_view const value{ref};
    if (value.substr(0, value.find('.')) == from) {
      ref.replace(0, from.size(), to);
    }
  };
  auto const renameLeaf = [&](auto& c) {
    using Criterion = std::decay_t<decltype(c)>;
    if constexpr (std::is_same_v<Criterion, superdex::robotics::RelativeBounds>) {
      rename(c.targetTaskObject);
      rename(c.taskObject);
    } else if constexpr (std::is_same_v<Criterion, superdex::robotics::RingAround>) {
      rename(c.ringTaskObject);
      for (auto& member : c.memberTaskObjects) {
        rename(member);
      }
      rename(c.heightReferenceTaskObject);
    } else {
      // A new criterion type must rename its own references here.
      static_assert(
          std::is_same_v<Criterion, superdex::robotics::SphericalProximity> ||
          std::is_same_v<Criterion, superdex::robotics::AxisAlignment>);
      rename(c.taskObjectA);
      rename(c.taskObjectB);
    }
  };
  auto const renameReferences = [&](auto& c) {
    if constexpr (std::is_same_v<std::decay_t<decltype(c)>, superdex::robotics::Group>) {
      for (auto& leaf : c.criteria) {
        std::visit(renameLeaf, leaf);
      }
    } else {
      renameLeaf(c);
    }
  };
  auto const renameGroup = [&](superdex::robotics::CriteriaGroup& group) {
    for (auto& criterion : group.criteria) {
      std::visit(renameReferences, criterion);
    }
  };
  renameGroup(criteria.success);
  renameGroup(criteria.failure);
  for (auto& [key, group] : criteria.interimCriteria) {
    renameGroup(group);
  }
}

} // namespace superdex::studio
