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

#include <simple_reflection/simple_reflection_console.h>
#include <simple_reflection/simple_reflection_path.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

// Ignore warnings about semicolon after SR_EndStruct()
SR_WARNING_IGNORE_CLANG(clang diagnostic ignored "-Wextra-semi")

namespace SReflectPathTest {
namespace {

struct Link {
  std::string name;
  float mass = 1.0f;

  SR_BeginStruct(SReflectPathTest::Link);
  SRA_ArrayKey("name");
  SR_Field(name);
  SR_Field(mass);
  SR_EndStruct();
};

struct Contact {
  std::string linkA;
  std::string linkB;
  bool enable = true;

  SR_BeginStruct(SReflectPathTest::Contact);
  SRA_ArrayKey("linkA", "linkB");
  SR_Field(linkA);
  SR_Field(linkB);
  SR_Field(enable);
  SR_EndStruct();
};

struct Robot {
  std::vector<Link> links{{"palm", 2.0f}, {"thumb", 3.0f}, {"", 4.0f}};
  std::vector<Contact> contacts{{"palm", "thumb", false}, {"wrist", "palm", true}, {"x|y", "z"}};
  std::vector<float> weights{0.5f, 1.5f};
  std::unordered_map<std::string, Link> named{{"a/b", Link{.name = "ab", .mass = 5.0f}}};
  std::optional<Link> spare;
  std::variant<int32_t, Link> slot{Link{.name = "slot", .mass = 6.0f}};
  float density = 1000.0f;
  Link coreStorage;
  int32_t coreSetCount = 0;

  SR_BeginStruct(SReflectPathTest::Robot);
  SR_Field(links);
  SR_Field(contacts);
  SR_Field(weights);
  SR_Field(named);
  SR_Field(spare);
  SR_Field(slot);
  SR_Field(density);
  SRA_PreviouslyKnownAs("rho");
  // Shares the old name of density, which the console still calls
  SR_Method("rho()", [](Robot const&) { return 1.0f; });
  SR_Property(
      "core",
      [](Robot const& r) { return r.coreStorage; },
      [](Robot& r, Link const& core) {
        r.coreStorage = core;
        ++r.coreSetCount;
      });
  SR_Property("view", [](Robot const& r) { return r.coreStorage; });
  SR_EndStruct();
};

// The float at path, or nullopt with the error if it does not resolve to one.
std::optional<float>
ReadFloat(Robot const& robot, std::string_view path, std::string* error = nullptr) {
  std::optional<float> result;
  SReflect::PathError pathError;
  bool const ok = SReflect::VisitPath(
      &robot,
      path,
      [&](void const* value, SReflect::TypeInfo const& type, SReflect::FieldTypeInfo const*) {
        if (type._typeId == SReflect::GetTypeInfo<float>()._typeId) {
          result = *static_cast<float const*>(value);
        }
      },
      &pathError);
  if (!ok && error != nullptr) {
    *error = SReflect::FormatPathError(path, pathError);
  }
  return result;
}

std::string ReadError(Robot const& robot, std::string_view path) {
  std::string error;
  EXPECT_FALSE(ReadFloat(robot, path, &error)) << path;
  return error;
}

// Set the float at path to value. Return whether the callback modified it.
bool WriteFloat(Robot& robot, std::string_view path, float value) {
  return SReflect::ModifyPath(
      &robot, path, [&](void* target, SReflect::TypeInfo const&, SReflect::FieldTypeInfo const*) {
        *static_cast<float*>(target) = value;
        return true;
      });
}

} // namespace
} // namespace SReflectPathTest

using SReflectPathTest::ReadError;
using SReflectPathTest::ReadFloat;
using SReflectPathTest::Robot;
using SReflectPathTest::WriteFloat;

TEST(SReflectPath, FormatAndParseRoundTrip) {
  std::vector<std::string> const names{
      "links",
      "na\xC3\xAFve",
      "palm|thumb",
      "a\"b",
      "a/b",
      "",
      "..",
      "#left",
      "\"q",
      "x y",
      "*_pad",
      "\t"};
  std::vector<SReflect::PathStep> steps;
  std::ranges::transform(names, std::back_inserter(steps), [](std::string const& name) {
    return SReflect::PathStep{.name = name};
  });
  std::string const path = SReflect::FormatPath(steps);
  std::string const expected =
      "links/na\xC3\xAFve/palm|thumb/\"a\\\"b\"/\"a/b\"/\"\"/\"..\"/\"#left\"/\"\\\"q\"/\"x y\"/\"*_pad\"/\"\\t\"";
  EXPECT_EQ(path, expected);

  ASSERT_TRUE(SReflect::ParsePath(path, steps));
  std::vector<std::string> parsed;
  std::ranges::transform(steps, std::back_inserter(parsed), &SReflect::PathStep::name);
  EXPECT_EQ(parsed, names);
  EXPECT_EQ(SReflect::FormatPath(steps), path);

  // An explicit index stays bare, other names that start with '#' are quoted, and needless quotes
  // are dropped.
  ASSERT_TRUE(SReflect::ParsePath(R"("links"/#3/#3x/"#3")", steps));
  EXPECT_EQ(SReflect::FormatPath(steps), R"(links/#3/"#3x"/"#3")");
}

TEST(SReflectPath, ParseErrors) {
  std::vector<SReflect::PathStep> steps;
  SReflect::PathError error;
  EXPECT_FALSE(SReflect::ParsePath("links//mass", steps, &error));
  EXPECT_EQ(error.step, 1);
  EXPECT_EQ(
      SReflect::FormatPathError("links//mass", error),
      "Unexpected \"/\" after empty string\n  | links//mass\n  |       ^");

  EXPECT_FALSE(SReflect::ParsePath(R"(links/"palm/mass)", steps, &error));
  EXPECT_EQ(error.step, 1);
  EXPECT_EQ(error.offset, 6);
  EXPECT_EQ(error.message, "Unterminated quotation");

  EXPECT_FALSE(SReflect::ParsePath("links/../mass", steps, &error));
  EXPECT_EQ(error.message, "Unsupported \"..\" in path");
}

TEST(SReflectPath, Resolve) {
  Robot robot;
  // Keyed elements, an explicit index, and a pair in either order
  EXPECT_EQ(ReadFloat(robot, "links/thumb/mass"), 3.0f);
  EXPECT_EQ(ReadFloat(robot, "links/#0/mass"), 2.0f);
  EXPECT_EQ(ReadFloat(robot, "links/#2/mass"), 4.0f);
  bool enable = true;
  for (std::string_view const path : {"contacts/palm|thumb/enable", "contacts/thumb|palm/enable"}) {
    EXPECT_TRUE(SReflect::VisitPath(&robot, path, [&](void const* value, auto const&, auto const*) {
      enable = *static_cast<bool const*>(value);
    })) << path;
    EXPECT_FALSE(enable) << path;
  }
  // Unkeyed indices, map keys, variants, renamed fields
  EXPECT_EQ(ReadFloat(robot, "weights/1"), 1.5f);
  EXPECT_EQ(ReadFloat(robot, R"(named/"a/b"/mass)"), 5.0f);
  EXPECT_EQ(ReadFloat(robot, "slot/mass"), 6.0f);
  EXPECT_EQ(ReadFloat(robot, "rho"), 1000.0f);

  // A path that ends at an optional names the optional, empty or not.
  SReflect::TypeInfo const* type = nullptr;
  SReflect::FieldTypeInfo const* field = nullptr;
  EXPECT_TRUE(SReflect::VisitPath(&robot, "spare", [&](void const*, auto const& t, auto const* f) {
    type = &t;
    field = f;
  }));
  EXPECT_EQ(type, &SReflect::GetTypeInfo<std::optional<SReflectPathTest::Link>>());
  ASSERT_NE(field, nullptr);
  EXPECT_EQ(std::string_view{field->_name}, "spare");
  robot.spare = SReflectPathTest::Link{.name = "spare", .mass = 7.0f};
  EXPECT_EQ(ReadFloat(robot, "spare/mass"), 7.0f);
}

TEST(SReflectPath, ResolveErrors) {
  Robot robot;
  EXPECT_EQ(
      ReadError(robot, "links/wrist/mass"),
      "\"wrist\" not found\n  | links/wrist/mass\n  |       ^");
  // Steps into a keyed array are keys, and an empty key is reachable only by index.
  EXPECT_EQ(ReadError(robot, "links/0/mass"), "\"0\" not found\n  | links/0/mass\n  |       ^");
  EXPECT_EQ(
      ReadError(robot, R"(links/""/mass)"), "\"\" not found\n  | links/\"\"/mass\n  |       ^");
  EXPECT_EQ(
      ReadError(robot, "spare/mass"), "Optional \"spare\" has no value\n  | spare/mass\n  | ^");

  // A pair whose member contains '|' has no key, so it cannot be confused with another pair.
  EXPECT_EQ(
      ReadError(robot, "contacts/x|y|z/enable"),
      "\"x|y|z\" not found\n  | contacts/x|y|z/enable\n  |          ^");

  robot.links.push_back({"thumb", 8.0f});
  EXPECT_EQ(
      ReadError(robot, "links/thumb/mass"),
      "Ambiguous key \"thumb\": elements #1 and #3 have it\n  | links/thumb/mass\n  |       ^");
  EXPECT_EQ(ReadFloat(robot, "links/#3/mass"), 8.0f);
}

TEST(SReflectPath, ModifyRunsSettersOnlyAfterAModification) {
  Robot robot;
  EXPECT_TRUE(WriteFloat(robot, "links/palm/mass", 9.0f));
  EXPECT_EQ(robot.links[0].mass, 9.0f);

  EXPECT_TRUE(WriteFloat(robot, "core/mass", 2.5f));
  EXPECT_EQ(robot.coreStorage.mass, 2.5f);
  EXPECT_EQ(robot.coreSetCount, 1);

  EXPECT_EQ(ReadFloat(robot, "core/mass"), 2.5f);
  EXPECT_TRUE(SReflect::ModifyPath(&robot, "core/mass", [](void*, auto const&, auto const*) {
    return false;
  }));
  EXPECT_EQ(robot.coreSetCount, 1);

  SReflect::PathError error;
  EXPECT_FALSE(
      SReflect::ModifyPath(
          &robot, "view/mass", [](void*, auto const&, auto const*) { return true; }, &error));
  EXPECT_EQ(error.message, "Cannot modify value because \"view\" is read-only");
}

TEST(SReflectPath, ConsoleUsesKeys) {
  Robot robot;
  robot.links.push_back({"thumb", 8.0f});
  std::string output;
  std::string error;
  EXPECT_TRUE(SReflect::ConsoleExecute(&robot, "links/palm/mass 9", &output, &error)) << error;
  EXPECT_EQ(robot.links[0].mass, 9.0f);
  EXPECT_TRUE(SReflect::ConsoleExecute(&robot, "links/#3/mass", &output, &error)) << error;
  EXPECT_EQ(output, "8");
  // The readback finds the element after its key changes.
  EXPECT_TRUE(SReflect::ConsoleExecute(&robot, "links/palm/name wrist", &output, &error)) << error;
  EXPECT_EQ(output, "\"wrist\"");
  EXPECT_EQ(robot.links[0].name, "wrist");
  // An exact method name comes before a field's previous name.
  EXPECT_TRUE(SReflect::ConsoleExecute(&robot, "rho", &output, &error)) << error;
  EXPECT_EQ(output, "1");

  // Elements whose key is empty or shared are listed by index.
  std::vector<std::string> names;
  for (auto const& entry : SReflect::ConsoleList(&robot, "links", {}, &error)) {
    names.push_back(entry._name);
  }
  EXPECT_EQ(names, (std::vector<std::string>{"wrist", "#1", "#2", "#3"}));
  names.clear();
  for (auto const& entry : SReflect::ConsoleList(&robot, "contacts", {}, &error)) {
    names.push_back(entry._name);
  }
  EXPECT_EQ(names, (std::vector<std::string>{"palm|thumb", "palm|wrist", "#2"}));

  EXPECT_EQ(
      SReflect::ConsoleAutoComplete(&robot, "contacts/palm|t")._candidates,
      std::vector<std::string>{"palm|thumb"});
}

namespace {

struct ThrowingKeyItem {
  std::string key;
  bool shouldThrow = false;
  bool throwOutOfRange = false;
  int value = 0;

  [[nodiscard]] std::string GetKey() const {
    if (throwOutOfRange) {
      throw std::out_of_range("stale index in key getter");
    }
    if (shouldThrow) {
      throw std::runtime_error("key getter failed");
    }
    return key;
  }

  SR_BeginStruct(ThrowingKeyItem);
  SRA_ArrayKey("key");
  SR_Property("key", [](ThrowingKeyItem const& item) { return item.GetKey(); });
  SR_Field(value);
  SR_EndStruct();
};

struct ThrowingKeyHost {
  std::vector<ThrowingKeyItem> items;

  SR_BeginStruct(ThrowingKeyHost);
  SR_Field(items);
  SR_EndStruct();
};

} // namespace

TEST(SReflectPath, ThrowingKeyGetterIsIsolatedPerElement) {
  for (auto const& [broken, expected] : std::vector<std::pair<ThrowingKeyItem, int>>{
           {ThrowingKeyItem{.key = "broken", .shouldThrow = true, .value = 1}, 42},
           {ThrowingKeyItem{.key = "broken", .throwOutOfRange = true, .value = 1}, 99},
       }) {
    ThrowingKeyHost host;
    host.items.push_back(broken);
    host.items.push_back(ThrowingKeyItem{.key = "palm", .value = expected});

    int seen = 0;
    EXPECT_TRUE(
        SReflect::VisitPath(
            &host,
            "items/palm/value",
            [&](void const* value, SReflect::TypeInfo const&, auto const*) {
              seen = *static_cast<int const*>(value);
            }));
    EXPECT_EQ(seen, expected);
  }
}
