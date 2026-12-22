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

// @not-generated: Mod bot recipes and overrides, by hand: the DSL has no variants (BotMod) and no
// JSON values (BotJsonValue).

#include "pybind_include.h"

#include <superdex_robotics/core/loader.h>
#include <superdex_robotics/scene/bot_scene.h>
#include <superdex_robotics/utils/archive_utils.h>
#include <superdex_robotics/utils/bot_overrides.h>
#include <superdex_robotics/utils/bot_utils.h>

#include <nanobind/stl/variant.h>

#include <algorithm>
#include <filesystem>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace mochi;
using namespace superdex::robotics;
namespace nb = nanobind;

namespace {

/* A class with read-write fields, `==`, and an `__init__` that sets any of them by keyword. */
template <typename T, typename... Base>
class Fields {
 public:
  Fields(nb::module_& m, char const* name, char const* doc) : _class(m, name, doc) {
    _class.def(
        nb::self == nb::self); // NOLINT(misc-redundant-expression) -- nanobind operator== binding
    _class.def("__init__", [](nb::pointer_and_handle<T> self, nb::kwargs kwargs) {
      new (self.p) T{};
      nb::inst_mark_ready(self.h);
      for (auto [key, value] : kwargs) {
        nb::setattr(self.h, key, value);
      }
    });
  }

  template <typename M, typename C>
  Fields& Field(char const* name, M C::* member) {
    _class.def_rw(name, member);
    return *this;
  }

  /* A JSON value as its text: empty when absent. */
  template <typename C>
  Fields& Json(char const* name, BotJsonValue C::* member) {
    _class.def_prop_rw(
        name,
        [member](T const& self) { return std::string((self.*member).text); },
        [member](T& self, std::string_view text) { (self.*member).text = DynamicString(text); });
    return *this;
  }

 private:
  nb::class_<T, Base...> _class;
};

/* The first error among issues, formatted, or empty. */
std::string FirstError(DynamicArray<BotComposeIssue> const& issues) {
  auto const found =
      std::ranges::find(issues, BotComposeSeverity::Error, &BotComposeIssue::severity);
  return found == issues.end() ? std::string() : FormatBotComposeIssue(*found);
}

/* Raise error, with detail as its message when there is one. */
void Raise(Error const& error, std::string const& detail = {}) {
  if (error.IsOK()) {
    return;
  } else if (detail.empty()) {
    throw MochiErrorException(error);
  }
  Error detailed;
  detailed.SetFirstError(detail.c_str(), error.GetFile(), error.GetLine());
  throw MochiErrorException(detailed);
}

std::pair<BotPrefab, ComposeBotResults>
Compose(ModBotPrefab const* recipe, std::string_view path, bool validate, bool report, bool keep) {
  ComposeBotResults results{.reportOverrides = report, .keepInheritedBot = keep};
  Error error;
  FileBotLoader const loader;
  BotPrefab bot = recipe ? ComposeBot(*recipe, path, loader, validate, &results, error)
                         : ComposeBot(path, loader, validate, &results, error);
  Raise(error, std::string(results.errorMessage));
  return {std::move(bot), std::move(results)};
}

} // namespace

void DefineModBotBindings(nb::module_& m) {
  nb::enum_<BotOverrideOp>(m, "BotOverrideOp", "What an override entry does at its path.")
      .value("SET", BotOverrideOp::Set)
      .value("INSERT", BotOverrideOp::Insert)
      .value("REMOVE", BotOverrideOp::Remove);
  nb::enum_<BotComposeSeverity>(m, "BotComposeSeverity", "How bad a compose issue is.")
      .value("WARNING", BotComposeSeverity::Warning)
      .value("ERROR", BotComposeSeverity::Error);
  nb::enum_<BotComposeIssueReason>(m, "BotComposeIssueReason", "What a compose issue is about.")
      .value("OTHER", BotComposeIssueReason::Other)
      .value("GLOB_MATCHES_NOTHING", BotComposeIssueReason::GlobMatchesNothing);
  nb::enum_<BotOverrideStatus>(m, "BotOverrideStatus", "What became of an override entry.")
      .value("APPLIED", BotOverrideStatus::Applied)
      .value("FAILED", BotOverrideStatus::Failed)
      .value("DISABLED", BotOverrideStatus::Disabled);

  Fields<BotModBase>(m, "BotModBase", "Fields every bot modification has.")
      .Field("name", &BotModBase::name)
      .Field("enabled", &BotModBase::enabled);
  Fields<AttachBot, BotModBase>(m, "AttachBot", "Attach a bot file to a parent link.")
      .Field("parent_link_name", &AttachBot::parentLinkName)
      .Field("joint", &AttachBot::joint)
      .Field("prefix", &AttachBot::prefix)
      .Field("path", &AttachBot::path)
      .Field("attach_linear_transmissions", &AttachBot::attachLinearTransmissions);
  Fields<AttachLink, BotModBase>(m, "AttachLink", "Attach a link to a parent link.")
      .Field("parent_link_name", &AttachLink::parentLinkName)
      .Field("joint", &AttachLink::joint)
      .Field("link", &AttachLink::link);
  Fields<ReplaceLink, BotModBase>(m, "ReplaceLink", "Replace a link and its descendants.")
      .Field("link_to_replace", &ReplaceLink::linkToReplace)
      .Field("link", &ReplaceLink::link);
  Fields<ReplaceLinkWithBot, BotModBase>(
      m, "ReplaceLinkWithBot", "Replace a link and its descendants with a bot file.")
      .Field("link_to_replace", &ReplaceLinkWithBot::linkToReplace)
      .Field("prefix", &ReplaceLinkWithBot::prefix)
      .Field("path", &ReplaceLinkWithBot::path);
  Fields<AttachSkin, BotModBase>(m, "AttachSkin", "Attach a deformable skin.")
      .Field("skin", &AttachSkin::skin);
  Fields<AttachNestedSoftActor, BotModBase>(
      m, "AttachNestedSoftActor", "Attach a nested soft actor.")
      .Field("nested_soft_actor", &AttachNestedSoftActor::nestedSoftActor);
  Fields<BotOverrideEntry>(
      m,
      "BotOverrideEntry",
      "One edit of an Override: `at` (a property path) with `value` (JSON text), or `replace` "
      "with `with_` (bot files).")
      .Field("at", &BotOverrideEntry::at)
      .Json("value", &BotOverrideEntry::value)
      .Field("op", &BotOverrideEntry::op)
      .Field("enabled", &BotOverrideEntry::enabled)
      .Field("note", &BotOverrideEntry::note)
      .Json("was", &BotOverrideEntry::was)
      .Field("replace", &BotOverrideEntry::replace)
      .Field("with_", &BotOverrideEntry::with);
  DefDynamicArray<BotOverrideEntry>(m, "DynamicArrayBotOverrideEntry");
  Fields<Override, BotModBase>(m, "Override", "Override properties of the composed bot by path.")
      .Field("entries", &Override::entries);
  Fields<RemoveLink, BotModBase>(m, "RemoveLink", "Remove a link and its descendants.")
      .Field("link", &RemoveLink::link);
  Fields<BotRename>(m, "BotRename", "One rename of a RenameLinks.")
      .Field("from_", &BotRename::from)
      .Field("to", &BotRename::to);
  DefDynamicArray<BotRename>(m, "DynamicArrayBotRename");
  Fields<RenameLinks, BotModBase>(m, "RenameLinks", "Rename links and joints.")
      .Field("renames", &RenameLinks::renames);
  // Elements by copy (iteration goes through __getitem__): a handle into a variant would see
  // another type once the element is assigned. Edit a modification by assigning it back.
  auto mods = DefDynamicArray<BotMod>(m, "DynamicArrayBotMod");
  nb::delattr(mods, "__getitem__");
  nb::delattr(mods, "__iter__");
  mods.def("__getitem__", [](DynamicArray<BotMod> const& self, std::ptrdiff_t index) {
    if (index < 0) {
      index += static_cast<std::ptrdiff_t>(self.size());
    }
    if (index < 0 || static_cast<size_t>(index) >= self.size()) {
      throw nb::index_error();
    }
    return self[static_cast<size_t>(index)];
  });
  Fields<ModBotPrefab>(m, "ModBotPrefab", "Recipe for a bot: a base bot and modifications.")
      .Field("name", &ModBotPrefab::name)
      .Field("base", &ModBotPrefab::base)
      .Field("modifications", &ModBotPrefab::modifications)
      .Field("contact_overrides", &ModBotPrefab::contactOverrides);

  nb::class_<BotChainLink>(m, "BotChainLink", "One file in a chain of bot files.")
      .def_ro("file", &BotChainLink::file)
      .def_ro("step", &BotChainLink::step);
  DefDynamicArray<BotChainLink>(m, "DynamicArrayBotChainLink");
  nb::class_<BotComposeIssue>(m, "BotComposeIssue", "A problem found while composing a bot.")
      .def_ro("severity", &BotComposeIssue::severity)
      .def_ro("reason", &BotComposeIssue::reason)
      .def_ro("file", &BotComposeIssue::file)
      .def_ro("entry", &BotComposeIssue::entry)
      .def_ro("path", &BotComposeIssue::path)
      .def_ro("step", &BotComposeIssue::step)
      .def_ro("message", &BotComposeIssue::message)
      .def_ro("hint", &BotComposeIssue::hint)
      .def_prop_ro(
          "chain", [](BotComposeIssue const& issue) { return FormatBotChain(issue.chainLinks); })
      .def_ro("chain_links", &BotComposeIssue::chainLinks)
      .def("__str__", &FormatBotComposeIssue);
  DefDynamicArray<BotComposeIssue>(m, "DynamicArrayBotComposeIssue");
  nb::class_<BotOverrideEntryResult>(m, "BotOverrideEntryResult", "What became of an entry.")
      .def_ro("status", &BotOverrideEntryResult::status)
      .def_ro("matches", &BotOverrideEntryResult::matches);
  DefDynamicArray<BotOverrideEntryResult>(m, "DynamicArrayBotOverrideEntryResult");
  nb::class_<BotReplacement>(m, "BotReplacement", "A replace entry that applied.")
      .def_ro("replace", &BotReplacement::replace)
      .def_ro("with_", &BotReplacement::with)
      .def_ro("file", &BotReplacement::file)
      .def_ro("entry", &BotReplacement::entry)
      .def_prop_ro(
          "chain",
          [](BotReplacement const& replacement) { return FormatBotChain(replacement.chainLinks); })
      .def_ro("chain_links", &BotReplacement::chainLinks);
  DefDynamicArray<BotReplacement>(m, "DynamicArrayBotReplacement");
  nb::class_<ComposeBotResults>(m, "ComposeBotResults", "Diagnostics of compose_bot.")
      .def_ro("error_message", &ComposeBotResults::errorMessage)
      .def_ro("issues", &ComposeBotResults::issues)
      .def_ro("override_entries", &ComposeBotResults::overrideEntries)
      .def_ro("inherited_bot", &ComposeBotResults::inheritedBot)
      .def_ro("replacements", &ComposeBotResults::replacements)
      .def_prop_ro(
          "declared_abstract_paths",
          [](ComposeBotResults const& r) {
            std::vector<std::string> out;
            out.reserve(r.declaredAbstractPaths.size());
            for (DynamicString const& s : r.declaredAbstractPaths) {
              out.emplace_back(s.c_str(), s.size());
            }
            return out;
          })
      .def_prop_ro(
          "unresolved_abstract_paths",
          [](ComposeBotResults const& r) {
            std::vector<std::string> out;
            out.reserve(r.unresolvedAbstractPaths.size());
            for (DynamicString const& s : r.unresolvedAbstractPaths) {
              out.emplace_back(s.c_str(), s.size());
            }
            return out;
          })
      .def_prop_ro("golden_deviations", [](ComposeBotResults const& r) {
        std::vector<std::string> out;
        out.reserve(r.goldenDeviations.size());
        for (DynamicString const& s : r.goldenDeviations) {
          out.emplace_back(s.c_str(), s.size());
        }
        return out;
      });

  m.def(
      "compose_bot",
      [](std::string_view path, bool validate, bool reportOverrides, bool keepInheritedBot) {
        return Compose(nullptr, path, validate, reportOverrides, keepInheritedBot);
      },
      nb::arg("path"),
      nb::kw_only(),
      nb::arg("validate") = true,
      nb::arg("report_overrides") = false,
      nb::arg("keep_inherited_bot") = false,
      "Compose the bot in a .superdex_bot file. Returns (bot, results). With report_overrides, "
      "override failures are issues instead of an error.");
  m.def(
      "compose_bot",
      [](ModBotPrefab const& recipe,
         std::string_view path,
         bool validate,
         bool reportOverrides,
         bool keepInheritedBot) {
        return Compose(&recipe, path, validate, reportOverrides, keepInheritedBot);
      },
      nb::arg("recipe"),
      nb::arg("path") = "",
      nb::kw_only(),
      nb::arg("validate") = true,
      nb::arg("report_overrides") = false,
      nb::arg("keep_inherited_bot") = false,
      "compose_bot for a recipe in memory; path is the file it stands for (file paths in its "
      "override values resolve against it).");
  m.def(
      "apply_bot_overrides",
      [](BotPrefab& bot,
         DynamicArray<BotOverrideEntry> const& entries,
         std::string_view file,
         bool reportOverrides) {
        ComposeBotResults results{.reportOverrides = reportOverrides};
        Error error;
        ApplyBotOverrides(bot, entries, file, &results, error);
        Raise(error, FirstError(results.issues));
        return results;
      },
      nb::arg("bot"),
      nb::arg("entries"),
      nb::arg("file") = "",
      nb::kw_only(),
      nb::arg("report_overrides") = false,
      "Apply override entries to a composed bot in place; file paths in values resolve against "
      "file. Returns the results.");
  m.def(
      "diff_bot_overrides",
      [](BotPrefab const& nominal, BotPrefab const& edited, std::string_view declaringFile) {
        DynamicArray<BotComposeIssue> issues;
        auto entries = DiffBotOverrides(nominal, edited, declaringFile, &issues);
        return std::make_pair(std::move(entries), std::move(issues));
      },
      nb::arg("nominal"),
      nb::arg("edited"),
      nb::arg("declaring_file") = "",
      "The override entries that turn nominal into edited, for a child declared in "
      "declaring_file. Returns (entries, issues), the issues naming what the entries leave out.");
  m.def(
      "prefab_edit_to_bot_overrides",
      [](BotPrefab const& nominal, std::string_view edit, std::string_view declaringFile) {
        DynamicArray<BotComposeIssue> issues;
        Error error;
        auto entries = PrefabEditToBotOverrides(nominal, edit, declaringFile, &issues, error);
        Raise(error);
        return std::make_pair(std::move(entries), std::move(issues));
      },
      nb::arg("nominal"),
      nb::arg("edit"),
      nb::arg("declaring_file") = "",
      "The override entries for a DiffPrefab edit of nominal. Returns (entries, issues).");
  m.def(
      "bot_overrides_to_prefab_edit",
      [](BotPrefab const& nominal,
         DynamicArray<BotOverrideEntry> const& entries,
         std::string_view declaringFile) {
        DynamicArray<BotComposeIssue> issues;
        Error error;
        DynamicString edit =
            BotOverridesToPrefabEdit(nominal, entries, declaringFile, &issues, error);
        Raise(error, FirstError(issues));
        return std::string(edit);
      },
      nb::arg("nominal"),
      nb::arg("entries"),
      nb::arg("declaring_file") = "",
      "The DiffPrefab edit that makes what the entries make of nominal.");
  m.def(
      "register_spawnable_prefab",
      [](BotScene& botScene, std::string_view name, std::string_view path) {
        Error error;
        botScene.RegisterSpawnablePrefab(name, path, error);
        Raise(error);
      },
      nb::arg("bot_scene"),
      nb::arg("name"),
      nb::arg("path"),
      "Register a resolved spawnable prefab path on a loaded BotScene.");
  m.def(
      "compose_bot_scene_prefab",
      [](std::string_view path, bool reportOverrides) {
        BotSceneComposeResults results{.reportOverrides = reportOverrides};
        Error error;
        BotScenePrefab scene = ComposeBotScenePrefab(path, &results, error);
        Raise(error, FirstError(results.issues));
        std::vector<std::string> unresolved;
        unresolved.reserve(results.unresolvedAbstractPaths.size());
        for (DynamicString const& p : results.unresolvedAbstractPaths) {
          unresolved.emplace_back(p.c_str(), p.size());
        }
        return std::make_pair(std::move(scene), std::move(unresolved));
      },
      nb::arg("path"),
      nb::kw_only(),
      nb::arg("report_overrides") = false,
      "Compose a .superdex_scene file with base inheritance and overrides. Returns (scene, "
      "unresolved_abstract_paths).");
  m.def(
      "compose_bot_entry",
      [](BotEntry const& entry,
         std::string_view scenePath,
         bool validate,
         bool reportOverrides,
         bool skipFitBlocks) {
        ComposeBotResults results{
            .reportOverrides = reportOverrides, .skipFitBlocks = skipFitBlocks};
        Error error;
        BotPrefab bot = ComposeBotEntry(entry, scenePath, validate, &results, error);
        Raise(error, FirstError(results.issues));
        return std::make_pair(std::move(bot), std::move(results));
      },
      nb::arg("entry"),
      nb::arg("scene_path") = "",
      nb::kw_only(),
      nb::arg("validate") = true,
      nb::arg("report_overrides") = false,
      nb::arg("skip_fit_blocks") = false,
      "Compose a BotEntry, applying BotEntry.overrides (including replace/with) and weld_root "
      "once. Returns (bot, results).");
  m.def(
      "collect_bot_entry_files",
      [](BotEntry const& entry, std::string_view scenePath) {
        Error error;
        DynamicArray<DynamicString> const files = CollectBotEntryFiles(entry, scenePath, error);
        Raise(error);
        std::vector<std::string> out;
        out.reserve(files.size());
        for (DynamicString const& f : files) {
          out.emplace_back(f.c_str(), f.size());
        }
        return out;
      },
      nb::arg("entry"),
      nb::arg("scene_path") = "",
      "Every file referenced while composing a BotEntry (including replace/with leaves in "
      "BotEntry.overrides): absolute paths, sorted.");
  m.def(
      "collect_bot_files",
      [](std::string_view path) {
        Error error;
        std::set<std::filesystem::path> const files =
            CollectBotFiles(std::filesystem::path(path), error);
        Raise(error);
        std::vector<std::string> paths(files.size());
        std::ranges::transform(
            files, paths.begin(), [](auto const& f) { return f.generic_string(); });
        return paths;
      },
      nb::arg("path"),
      "Every file a .superdex_bot file references, at any depth, and the file itself: absolute "
      "paths, sorted.");
  m.def(
      "load_mod_bot_prefab_from_file",
      [](std::string_view path) {
        Error error;
        ModBotPrefab recipe = FileBotLoader{}.LoadModBotPrefab(path, error);
        Raise(error);
        return recipe;
      },
      nb::arg("path"),
      "Load a mod bot recipe; its file paths come back absolute.");
  m.def(
      "save_mod_bot_prefab_to_file",
      [](ModBotPrefab const& recipe, std::string_view path) {
        Error error;
        SaveToFile(recipe, path, error);
        Raise(error);
      },
      nb::arg("recipe"),
      nb::arg("path"),
      "Save a mod bot recipe; its file paths are written relative to path.");
}
