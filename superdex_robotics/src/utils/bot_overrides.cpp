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

#include <superdex_robotics/utils/bot_overrides.h>

#include <superdex_robotics/utils/file_utils.h>

#include <simple_reflection/simple_reflection_path.h>

#include <algorithm>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace mochi;
using namespace superdex::robotics;

using SReflect::ArrayTypeInfo;
using SReflect::CoreType;
using SReflect::FieldTypeInfo;
using SReflect::OptionalTypeInfo;
using SReflect::PathStep;
using SReflect::StructTypeInfo;
using SReflect::TypeInfo;

namespace {

// Reads JSON text with SimpleReflection's parser, as bot files are read (it keeps -0 as -0.0).
bool ParseJson(std::string const& text, picojson::value& out, std::string& problem) {
  std::vector<SReflect::IssueReport> issues;
  if (!SReflect::FromJsonString(out, text, SReflect::DeserializeFlags::Default, &issues)) {
    problem = issues.empty() ? "invalid JSON" : issues.front().ToString();
    return false;
  }
  return true;
}

// Empty text is an absent value and writes as null, like text that is not valid JSON.
class BotJsonValueTypeInfo final : public TypeInfo {
 protected:
  bool IsValidInner(void const* /*src*/, AttributeList const& /*attribs*/) const override {
    return true;
  }
  void SetInner(void const* src, void* dst) const override {
    *static_cast<BotJsonValue*>(dst) = *static_cast<BotJsonValue const*>(src);
  }
  void SerializeInner(void const* src, picojson::value& dst) const override {
    std::string problem;
    if (auto const& text = static_cast<BotJsonValue const*>(src)->text;
        text.empty() || !ParseJson(std::string(text), dst, problem)) {
      dst = {};
    }
  }
  void DeserializeInner(
      picojson::value const& src,
      void* dst,
      SReflect::DeserializeContext& /*context*/) const override {
    static_cast<BotJsonValue*>(dst)->text = DynamicString(src.serialize());
  }
  bool SerializeToBytesInner(void const* src, SReflect::StreamWriter& dst) const override {
    auto const& text = static_cast<BotJsonValue const*>(src)->text;
    return SReflect::GetTypeInfo<DynamicString>().SerializeToBytes(&text, dst);
  }
  bool DeserializeFromBytesInner(SReflect::StreamReader& src, void* dst) const override {
    auto& text = static_cast<BotJsonValue*>(dst)->text;
    return SReflect::GetTypeInfo<DynamicString>().DeserializeFromBytes(src, &text);
  }
  [[nodiscard]] bool IsMemCopySafe() const override {
    return false;
  }
};

// The member key of an object, or null.
picojson::value const& Member(picojson::value const& json, std::string const& key) {
  static picojson::value const s_null;
  return json.contains(key) ? json.get<picojson::object>().at(key) : s_null;
}

std::string Quoted(std::string_view name) {
  return "\"" + std::string(name) + "\"";
}

bool IsIndexStep(PathStep const& step) {
  return !step.isQuoted && step.name.size() > 1 && step.name[0] == '#' &&
      step.name.find_first_not_of("0123456789", 1) == std::string::npos;
}

FieldTypeInfo const* FindMember(StructTypeInfo const& type, std::string_view name) {
  if (auto const* field = type.FindField(name)) {
    return field;
  }
  for (FieldTypeInfo const* field : type._fields) {
    auto const* previous = field->GetAttribute<SReflect::Attribute_PreviouslyKnownAs>();
    if (previous != nullptr &&
        std::ranges::find(previous->_previousNames, name) != previous->_previousNames.end()) {
      return field;
    }
  }
  return nullptr;
}

// The value an optional holds (null if it is empty), and its type.
void const* Unwrap(TypeInfo const*& type, void const* value) {
  while (value != nullptr && type->_coreType == CoreType::CT_optional) {
    auto const& optional = static_cast<OptionalTypeInfo const&>(*type);
    value = optional.GetOptionalValue(value);
    type = optional._innerTypeInfo;
  }
  return value;
}

ArrayTypeInfo const* AsKeyedArray(TypeInfo const& type) {
  auto const* array =
      type._coreType == CoreType::CT_array ? static_cast<ArrayTypeInfo const*>(&type) : nullptr;
  return array && array->CanResize() && SReflect::GetArrayKey(*array) ? array : nullptr;
}

bool IsInsertable(FieldTypeInfo const* field) {
  return field != nullptr && field->HasAttribute<attribute::OverrideInsertable>();
}

using Keys = DynamicArray<std::string>;

std::string FormatKeys(Keys const& keys) {
  std::string path;
  for (auto const& key : keys) {
    path += (path.empty() ? "" : "/") + SReflect::QuotePathStep(key);
  }
  return path;
}

// Elements of a keyed array whose key is key.
size_t CountKey(ArrayTypeInfo const& array, void const* value, std::string const& key) {
  size_t count = 0;
  for (size_t i = 0; i < array.GetNumElements(value); ++i) {
    count += SReflect::GetArrayElementKey(array, value, i) == key ? 1 : 0;
  }
  return count;
}

// Call visit with every value in json and the type and field that hold it, through structs,
// arrays and optionals. Stops when visit returns false.
template <typename Visit>
bool WalkJson(
    TypeInfo const& type,
    FieldTypeInfo const* field,
    picojson::value& json,
    Visit& visit) {
  TypeInfo const* inner = &type;
  while (inner->_coreType == CoreType::CT_optional && !json.is<picojson::null>()) {
    inner = static_cast<OptionalTypeInfo const*>(inner)->_innerTypeInfo;
  }
  if (!visit(*inner, field, json)) {
    return false;
  } else if (inner->_coreType == CoreType::CT_struct && json.is<picojson::object>()) {
    auto const& structType = static_cast<StructTypeInfo const&>(*inner);
    for (auto& [name, member] : json.get<picojson::object>()) {
      auto const* memberField = FindMember(structType, name);
      if (memberField && !WalkJson(*memberField->_innerTypeInfo, memberField, member, visit)) {
        return false;
      }
    }
  } else if (inner->_coreType == CoreType::CT_array && json.is<picojson::array>()) {
    for (auto& element : json.get<picojson::array>()) {
      if (!WalkJson(
              *static_cast<ArrayTypeInfo const*>(inner)->_innerTypeInfo, field, element, visit)) {
        return false;
      }
    }
  }
  return true;
}

// The file path a JSON value holds, if its field is a FilePath and it is not inline JSON.
std::string const*
FilePathIn(TypeInfo const& type, FieldTypeInfo const* field, picojson::value const& json) {
  auto const* filePath = field ? field->GetAttribute<mochi::attribute::FilePath>() : nullptr;
  bool const isPath = filePath && type._coreType == CoreType::CT_string && json.is<std::string>() &&
      !json.get<std::string>().empty() &&
      !(filePath->_allowsInlineJson && IsInlineJson(json.get<std::string>()));
  return isPath ? &json.get<std::string>() : nullptr;
}

// One edit at a path of canonical step names (JSON field names and element keys).
struct Edit {
  int entry = 0;
  BotOverrideOp op = BotOverrideOp::Set;
  Keys keys;
  picojson::value value;
};

// Plans every entry into edits against the bot before the block, then applies them to a copy.
class OverrideBlock {
 public:
  OverrideBlock(
      BotPrefab& bot,
      Span<BotOverrideEntry const> entries,
      std::string_view file,
      ComposeBotResults& out)
      : _bot(bot), _entries(entries), _file(file), _out(out) {}

  void Run() {
    _steps.resize(_entries.size());
    if (isize(_entries) > kMaxOverrideEntries) {
      return FailEntry(
          -1, -1, "an Override has at most " + std::to_string(kMaxOverrideEntries) + " entries");
    }
    for (int i = 0; i < isize(_entries) && !_failed; ++i) {
      PlanEntry(i);
    }
    BotPrefab work = _bot;
    if (!_failed && Apply(work)) {
      _bot = std::move(work);
    }
  }

  bool Failed() const {
    return _failed;
  }

 private:
  struct Node {
    void const* value = nullptr;
    TypeInfo const* type = nullptr;
    FieldTypeInfo const* field = nullptr; // The field that holds the value; null for an element.
  };

  // The keyed array element a path is in, for the rules on the element's own fields.
  struct ElementContext {
    FieldTypeInfo const* arrayField = nullptr;
    SReflect::Attribute_ArrayKey const* key = nullptr;
  };

  void
  AddIssue(BotComposeSeverity severity, int entry, int step, std::string message, int offset = -1) {
    BotComposeIssue issue{
        .severity = severity,
        .file = DynamicString(_file),
        .entry = entry,
        .step = step,
        .offset = offset};
    if (entry >= 0) {
      issue.path = _entries[entry].at;
      if (offset < 0 && step >= 0 && step < isize(_steps[entry])) {
        issue.offset = static_cast<int>(_steps[entry][step].offset);
      }
    }
    issue.message = message;
    _out.issues.push_back(std::move(issue));
  }

  void FailEntry(int entry, int step, std::string message, int offset = -1) {
    if (!_failed) {
      _failed = true;
      AddIssue(BotComposeSeverity::Error, entry, step, std::move(message), offset);
    }
  }

  // Fail the entry being planned. Steps beyond its path are members of its struct value.
  void Fail(std::vector<PathStep> const& steps, size_t step, std::string message) {
    if (step >= _depth) {
      Keys members;
      for (size_t i = _depth; i <= std::min(step, steps.size() - 1); ++i) {
        members.push_back(steps[i].name);
      }
      message = "value member " + Quoted(FormatKeys(members)) + ": " + message;
      step = _depth - 1;
    }
    FailEntry(_entry, static_cast<int>(step), std::move(message));
  }

  void PlanEntry(int i) {
    BotOverrideEntry const& entry = _entries[i];
    SReflect::PathError error;
    picojson::value value;
    std::string problem;
    if (!entry.enabled) {
      return;
    } else if (entry.at.size() > kMaxOverridePathBytes) {
      FailEntry(i, -1, "a path is at most " + std::to_string(kMaxOverridePathBytes) + " bytes");
    } else if (!SReflect::ParsePath(entry.at, _steps[i], &error)) {
      FailEntry(i, static_cast<int>(error.step), error.message, static_cast<int>(error.offset));
    } else if (_steps[i].empty()) {
      FailEntry(i, -1, "the path is empty");
    } else if (isize(_steps[i]) > kMaxOverridePathSteps) {
      FailEntry(
          i,
          kMaxOverridePathSteps,
          "a path has at most " + std::to_string(kMaxOverridePathSteps) + " steps");
    } else if (entry.op != BotOverrideOp::Remove && entry.value.text.empty()) {
      FailEntry(i, -1, "missing \"value\"");
    } else if (
        entry.op != BotOverrideOp::Remove &&
        !ParseJson(std::string(entry.value.text), value, problem)) {
      FailEntry(i, -1, "value: " + problem);
    } else {
      _entry = i;
      _op = entry.op;
      _depth = _steps[i].size();
      PlanPath(_steps[i], value);
    }
  }

  // Resolve keys inside VisitPath's callback so any by-value getter storage stays live for fn.
  template <typename Fn>
  bool WithResolved(Keys const& keys, Fn&& fn, SReflect::PathError& error) const {
    return SReflect::VisitPath(
        &_bot,
        SReflect::GetTypeInfo<BotPrefab>(),
        FormatKeys(keys),
        [&](void const* value, TypeInfo const& type, FieldTypeInfo const* field) {
          fn(Node{value, &type, field});
        },
        &error);
  }

  bool CheckField(
      FieldTypeInfo const& field,
      ElementContext const& context,
      std::vector<PathStep> const& steps,
      size_t step) {
    auto const* indexRef = field.GetAttribute<mochi::attribute::IndexRef>();
    if (field.HasAttribute<attribute::NotOverridable>()) {
      Fail(steps, step, Quoted(field._name) + " cannot be overridden");
    } else if (
        context.key &&
        (field._name == context.key->_member || field._name == context.key->_pairedMember)) {
      Fail(steps, step, Quoted(field._name) + " is the element's key and cannot be overridden");
    } else if (indexRef && context.arrayField && indexRef->_array == context.arrayField->_name) {
      Fail(steps, step, Quoted(field._name) + " is a tree edge and cannot be overridden");
    }
    return !_failed;
  }

  void AddEdit(BotOverrideOp op, Keys const& keys, picojson::value value) {
    _edits.push_back({_entry, op, keys, value});
  }

  void PlanPath(std::vector<PathStep> const& steps, picojson::value const& value) {
    Keys keys;
    PlanPathAt(steps, 0, keys, {&_bot, &SReflect::GetTypeInfo<BotPrefab>(), nullptr}, {}, value);
  }

  void PlanPathAt(
      std::vector<PathStep> const& steps,
      size_t k,
      Keys& keys,
      Node node,
      ElementContext context,
      picojson::value const& value) {
    if (k == steps.size()) {
      SetValue(node, keys, steps, value);
      return;
    }
    TypeInfo const* type = node.type;
    void const* held = Unwrap(type, node.value);
    ArrayTypeInfo const* array = AsKeyedArray(*type);
    if (held && type->_coreType != CoreType::CT_struct && (!array || IsIndexStep(steps[k]))) {
      return Fail(
          steps,
          k,
          array ? "elements are named by key, not by index"
                : Quoted(keys.back()) + " is set whole; a path cannot go into it");
    }
    keys.push_back(steps[k].name);
    SReflect::PathError error;
    bool const found = WithResolved(
        keys,
        [&](Node next) {
          if (array && k + 1 == steps.size() && _op != BotOverrideOp::Set) {
            PlanElement(node.field, *array, keys, true, value, steps);
            return;
          }
          ElementContext nextContext{};
          if (array) {
            nextContext = {node.field, SReflect::GetArrayKey(*array)};
          } else {
            keys.back() = next.field->_name;
            if (!CheckField(*next.field, context, steps, k)) {
              return;
            }
          }
          PlanPathAt(steps, k + 1, keys, next, nextContext, value);
        },
        error);
    if (!found) {
      if (array && held && error.step == k && CountKey(*array, held, keys.back()) > 1) {
        Fail(steps, k, "several elements are named " + Quoted(keys.back()));
      } else if (array && k + 1 == steps.size() && _op != BotOverrideOp::Set && error.step == k) {
        PlanElement(node.field, *array, keys, false, value, steps);
      } else {
        Fail(steps, error.step, error.message);
      }
    }
    keys.pop_back();
  }

  void PlanElement(
      FieldTypeInfo const* arrayField,
      ArrayTypeInfo const& array,
      Keys const& keys,
      bool found,
      picojson::value const& value,
      std::vector<PathStep> const& steps) {
    size_t const last = steps.size() - 1;
    picojson::value element = _op == BotOverrideOp::Insert ? value : picojson::value();
    if (!IsInsertable(arrayField)) {
      Fail(
          steps,
          last,
          "elements of " + Quoted(arrayField ? arrayField->_name : "") +
              " cannot be inserted or removed");
    } else if (_op == BotOverrideOp::Insert && found) {
      Fail(steps, last, Quoted(keys.back()) + " already exists");
    } else if (_op == BotOverrideOp::Remove && !found) {
      AddIssue(
          BotComposeSeverity::Warning,
          _entry,
          static_cast<int>(last),
          Quoted(keys.back()) + " is already absent");
    } else if (_op == BotOverrideOp::Insert && !element.is<picojson::object>()) {
      Fail(steps, last, "an insert's value is the whole element, an object");
    } else if (
        _op == BotOverrideOp::Remove || Convert(*array._innerTypeInfo, nullptr, element, steps)) {
      AddEdit(_op, keys, element);
    }
  }

  // Set the value at node; a struct value sets the members it lists.
  void SetValue(
      Node node,
      Keys const& keys,
      std::vector<PathStep> const& steps,
      picojson::value const& value) {
    size_t const last = steps.size() - 1;
    FieldTypeInfo const* field = node.field;
    TypeInfo const* type = node.type;
    void const* held = Unwrap(type, node.value);
    bool const membersOnly = field &&
        (field->HasAttribute<attribute::OverrideMembersOnly>() ||
         (AsKeyedArray(*type) && !IsInsertable(field)));
    picojson::value converted = value;
    if (_op != BotOverrideOp::Set) {
      Fail(steps, last, "an insert or remove names an element of a keyed array");
    } else if (
        held && type->_coreType == CoreType::CT_struct && value.is<picojson::object>() &&
        !(field && field->HasAttribute<SReflect::Attribute_JsonString>())) {
      for (auto const& [name, member] : value.get<picojson::object>()) {
        std::vector<PathStep> memberSteps = steps;
        memberSteps.push_back({.name = name, .isQuoted = true});
        PlanPath(memberSteps, member);
        if (_failed) {
          return;
        }
      }
    } else if (membersOnly) {
      Fail(steps, last, Quoted(keys.back()) + " is set member by member");
    } else if (value.is<picojson::null>() && node.type->_coreType != CoreType::CT_optional) {
      Fail(steps, last, "null only clears an optional value");
    } else if (Convert(*node.type, field, converted, steps)) {
      AddEdit(BotOverrideOp::Set, keys, converted);
    }
  }

  // Write index references as indices and resolve file paths against the declaring file.
  bool Convert(
      TypeInfo const& type,
      FieldTypeInfo const* field,
      picojson::value& json,
      std::vector<PathStep> const& steps) {
    auto const fail = [&](std::string message) {
      Fail(steps, steps.size() - 1, std::move(message));
    };
    auto visit = [&](TypeInfo const& valueType,
                     FieldTypeInfo const* valueField,
                     picojson::value& value) {
      std::string const* text = value.is<std::string>() ? &value.get<std::string>() : nullptr;
      if (valueField && valueField != field &&
          valueField->HasAttribute<attribute::NotOverridable>()) {
        fail("value member " + Quoted(valueField->_name) + " cannot be overridden");
      } else if (
          valueField && valueField->GetAttribute<mochi::attribute::IndexRef>() != nullptr &&
          valueType._coreType >= CoreType::CT_uint8 && valueType._coreType <= CoreType::CT_int64) {
        // Links and joints share names: joint i belongs to link i.
        int const index = text ? FindLinkIndexByName(_bot, *text) : kIndexNone;
        auto const joint = std::ranges::find_if(
            _bot.joints, [&](auto const& j) { return text && std::string_view(j.name) == *text; });
        if (!text) {
          fail(Quoted(valueField->_name) + " is written as link or joint names, not indices");
        } else if (index == kIndexNone && joint == _bot.joints.end()) {
          fail("no link or joint named " + Quoted(*text));
        }
        value = picojson::value(
            static_cast<int64_t>(index != kIndexNone ? index : joint - _bot.joints.begin()));
      } else if (std::string const* path = FilePathIn(valueType, valueField, value);
                 path && !_file.empty()) {
        DynamicString resolved(*path);
        Error error;
        MakePathAbsolute(
            resolved, std::filesystem::path(std::string(_file)), kBotPathMaxParentDepth, error);
        if (!error.IsOK()) {
          fail("file " + Quoted(*path) + ": " + error.GetDescription());
        }
        value = picojson::value(std::string(resolved));
      }
      return !_failed;
    };
    return WalkJson(type, field, json, visit);
  }

  void ApplyEdits(BotPrefab& work, BotOverrideOp op) {
    auto const& type = SReflect::GetTypeInfo<BotPrefab>();
    for (Edit const& edit : _edits) {
      if (edit.op != op || _failed) {
        continue;
      }
      std::string const path = FormatKeys(edit.keys);
      SReflect::PathError pathError;
      std::vector<SReflect::IssueReport> issues;
      bool const applied = op == BotOverrideOp::Remove
          ? SReflect::RemoveAtPath(&work, type, path, &pathError)
          : op == BotOverrideOp::Insert
          ? SReflect::InsertAtPath(&work, type, path, edit.value, &pathError, &issues)
          : SReflect::SetJsonAtPath(&work, type, path, edit.value, &pathError, &issues);
      if (!applied) {
        FailEntry(edit.entry, -1, issues.empty() ? pathError.message : issues.front().ToString());
      }
    }
  }

  // Return false if the result must not be kept.
  bool Apply(BotPrefab& work) {
    for (BotOverrideOp const op :
         {BotOverrideOp::Remove, BotOverrideOp::Insert, BotOverrideOp::Set}) {
      ApplyEdits(work, op);
    }
    Error error;
    RebuildBotData(work, error);
    if (!error.IsOK()) {
      FailEntry(
          -1, -1, std::string("the overridden bot does not rebuild: ") + error.GetDescription());
    }
    return !_failed;
  }

  BotPrefab& _bot;
  Span<BotOverrideEntry const> const _entries;
  std::string_view const _file;
  ComposeBotResults& _out;
  DynamicArray<std::vector<PathStep>> _steps;
  DynamicArray<Edit> _edits;
  bool _failed = false;
  // The entry being planned.
  int _entry = 0;
  BotOverrideOp _op = BotOverrideOp::Set;
  size_t _depth = 0; // Steps of its path.
};

} // namespace

SReflect::TypeInfo const& superdex::robotics::details::GetBotJsonValueTypeInfo() {
  static TypeInfo const* const s_typeInfo = [] {
    static constexpr char const* kName = "superdex::robotics::BotJsonValue";
    auto* info = new BotJsonValueTypeInfo;
    info->_coreType = CoreType::CT_other;
    info->_name = "BotJsonValue";
    info->_nameWithNamespace = kName;
    info->_typeId = SReflect::ComputeTypeId(kName);
    info->_sizeInBytes = sizeof(BotJsonValue);
    info->_alignment = alignof(BotJsonValue);
    SReflect::InitTypeInfoFunctionPointers<BotJsonValue>(info);
    return info;
  }();
  return *s_typeInfo;
}

std::string superdex::robotics::FormatBotComposeIssue(BotComposeIssue const& issue) {
  std::string text = issue.file.empty() ? "" : std::string(issue.file) + ": ";
  if (issue.entry < 0) {
    text += issue.message;
  } else if (issue.offset < 0) {
    text += "entry " + std::to_string(issue.entry) + ": " + std::string(issue.message) + "\n  | " +
        std::string(issue.path);
  } else {
    text += "entry " + std::to_string(issue.entry) + ": " +
        SReflect::FormatPathError(
                issue.path,
                {std::string(issue.message),
                 static_cast<size_t>(std::max(issue.step, 0)),
                 static_cast<size_t>(issue.offset)});
  }
  return issue.chain.empty() ? text : text + "\n  chain: " + std::string(issue.chain);
}

void superdex::robotics::ApplyBotOverrides(
    BotPrefab& botPrefab,
    Span<BotOverrideEntry const> entries,
    std::string_view file,
    ComposeBotResults* results,
    Error& error) {
  MOCHI_ERROR_RETURN(error);
  ComposeBotResults local;
  ComposeBotResults& out = results != nullptr ? *results : local;
  OverrideBlock block(botPrefab, entries, file, out);
  block.Run();
  if (results == nullptr) {
    for (BotComposeIssue const& issue : out.issues) {
      if (issue.severity == BotComposeSeverity::Error) {
        MOCHI_LOG_ERROR("%s", FormatBotComposeIssue(issue).c_str());
      } else {
        MOCHI_LOG_WARNING("%s", FormatBotComposeIssue(issue).c_str());
      }
    }
  }
  MOCHI_ERROR_IF(block.Failed(), error, "Bot overrides failed");
}

std::string superdex::robotics::details::CheckModBotJson(picojson::value const& modBotJson) {
  picojson::value const& modsJson = Member(modBotJson, "modifications");
  if (modsJson.contains(SReflect::GetTypeInfo<Override>()._name)) {
    return "modifications is an array of modifications, not an object";
  } else if (!modsJson.is<picojson::array>()) {
    return {};
  }
  auto const& modTypes =
      static_cast<SReflect::VariantTypeInfo const&>(SReflect::GetTypeInfo<BotMod>())._innerTypes;
  auto const& entryType =
      static_cast<StructTypeInfo const&>(SReflect::GetTypeInfo<BotOverrideEntry>());
  auto const& opType =
      static_cast<SReflect::EnumTypeInfo const&>(SReflect::GetTypeInfo<BotOverrideOp>());
  for (picojson::value const& mod : modsJson.get<picojson::array>()) {
    if (!mod.is<picojson::object>() || mod.get<picojson::object>().size() != 1) {
      continue; // Reflection reports it.
    }
    std::string const& type = mod.get<picojson::object>().begin()->first;
    picojson::value const& body = mod.get<picojson::object>().begin()->second;
    if (std::ranges::none_of(modTypes, [&](TypeInfo const* t) { return t->_name == type; })) {
      return Format("unknown modification type '%s'", type.c_str());
    } else if (type != SReflect::GetTypeInfo<Override>()._name) {
      continue;
    }
    // Reflection only logs what it cannot read; in an Override block that fails the load.
    Override block;
    std::vector<SReflect::IssueReport> issues;
    SReflect::FromJsonValue(block, body, SReflect::DeserializeFlags::Default, &issues);
    picojson::value const& entriesJson = Member(body, "entries");
    auto const* entries =
        entriesJson.is<picojson::array>() ? &entriesJson.get<picojson::array>() : nullptr;
    for (size_t j = 0; entries && j < entries->size(); ++j) {
      if (!(*entries)[j].is<picojson::object>()) {
        return Format("Override entry %zu is not an object", j);
      }
      for (auto const& [key, value] : (*entries)[j].get<picojson::object>()) {
        FieldTypeInfo const* field = entryType.FindField(key);
        if (field == nullptr) {
          return Format("Override entry %zu: unknown key '%s'", j, key.c_str());
        } else if (
            field->_innerTypeInfo == &opType &&
            !(value.is<std::string>() && opType.FindItemByName(value.get<std::string>()))) {
          return Format("Override entry %zu: unknown op %s", j, value.serialize().c_str());
        }
      }
    }
    if (!issues.empty()) {
      return "Override: " + issues.front().ToString();
    }
  }
  return {};
}
