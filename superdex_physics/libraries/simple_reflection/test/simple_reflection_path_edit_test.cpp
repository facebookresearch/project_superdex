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

#include <simple_reflection/simple_reflection_path.h>

#include <gtest/gtest.h>
#include <memory>
#include <stdexcept>
#include <unordered_set>

SR_WARNING_PUSH()
SR_WARNING_IGNORE_MSVC(4459) // declaration of 'last' hides global declaration
SR_WARNING_IGNORE_MSVC(4706) // assignment within conditional expression
#include <picojson/picojson.h> // picojson (third-party)
SR_WARNING_POP()

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

// Ignore warnings about semicolon after SR_EndStruct()
SR_WARNING_IGNORE_CLANG(clang diagnostic ignored "-Wextra-semi")

namespace SReflectPathEditTest {
namespace {

struct Sensor {
  std::string name;
  float noise = 0.0f;
  std::string params;
  std::optional<int32_t> rate = 10;
  std::optional<int32_t> window = 4; // Left out of JSON while it is 4

  bool operator==(Sensor const&) const = default;

  SR_BeginStruct(SReflectPathEditTest::Sensor);
  SRA_ArrayKey("name");
  SR_Field(name);
  SR_Field(noise);
  SR_Field(params);
  SRA_JsonString();
  SR_Field(rate);
  SR_Field(window);
  SRA_DoNotSerializeDefaults();
  SR_EndStruct();
};

// Serializes as {} both at its default and with max empty
struct Limits {
  std::optional<float> max = 2.0f;

  bool operator==(Limits const&) const = default;

  SR_BeginStruct(SReflectPathEditTest::Limits);
  SRA_DoNotSerializeDefaults();
  SR_Field(max);
  SR_EndStruct();
};

struct Link {
  std::string name;
  std::optional<float> mass;
  std::vector<Sensor> sensors;
  Limits limits{};

  bool operator==(Link const&) const = default;

  SR_BeginStruct(SReflectPathEditTest::Link);
  SRA_ArrayKey("name");
  SR_Field(name);
  SR_Field(mass);
  SR_Field(sensors);
  SR_Field(limits);
  SRA_DoNotSerializeDefaults();
  SR_EndStruct();
};

struct Contact {
  std::string linkA;
  std::string linkB;
  bool enable = true;

  bool operator==(Contact const&) const = default;

  SR_BeginStruct(SReflectPathEditTest::Contact);
  SRA_ArrayKey("linkA", "linkB");
  SR_Field(linkA);
  SR_Field(linkB);
  SR_Field(enable);
  SR_EndStruct();
};

struct Box {
  std::array<float, 3> size{1.0f, 1.0f, 1.0f};

  bool operator==(Box const&) const = default;

  SR_BeginStruct(SReflectPathEditTest::Box);
  SR_Field(size);
  SR_EndStruct();
};

struct Sphere {
  float radius = 1.0f;

  bool operator==(Sphere const&) const = default;

  SR_BeginStruct(SReflectPathEditTest::Sphere);
  SR_Field(radius);
  SR_EndStruct();
};

struct Robot {
  std::vector<Link> links{
      {"palm", 2.0f, {{"imu", 0.5f, R"({"rate":100})"}}},
      {"thumb", std::nullopt, {}},
      {"index", 1.0f, {}}};
  std::vector<Contact> contacts{{"palm", "thumb", false}};
  std::vector<float> weights{1.0f, 2.0f};
  std::optional<Link> spare;
  std::variant<Box, Sphere> shape;
  std::variant<int32_t, float> tag{1};
  float scale = 1.0f;
  int32_t cache = 0;

  bool operator==(Robot const&) const = default;

  SR_BeginStruct(SReflectPathEditTest::Robot);
  SR_Field(links);
  SR_Field(contacts);
  SR_Field(weights);
  SR_Field(spare);
  SR_Field(shape);
  SR_Field(tag);
  SR_Field(scale);
  SR_Field(cache);
  SRA_DoNotSerialize();
  SR_Property("linkCount", [](Robot const& r) { return static_cast<int32_t>(r.links.size()); });
  SR_EndStruct();
};

// Keyed links behind a getter and setter
struct Hand {
  std::vector<Link> storage{{"palm", std::nullopt, {}}, {"thumb", std::nullopt, {}}};
  int32_t setCount = 0;

  SR_BeginStruct(SReflectPathEditTest::Hand);
  SR_Property(
      "links",
      [](Hand const& h) { return h.storage; },
      [](Hand& h, std::vector<Link> const& links) {
        h.storage = links;
        ++h.setCount;
      });
  SR_EndStruct();
};

// A const member keeps std::vector from inserting and erasing elements
struct Fixed {
  std::string name;
  int32_t const id = 0;

  SR_BeginStruct(SReflectPathEditTest::Fixed);
  SRA_ArrayKey("name");
  SR_Field(name);
  SR_EndStruct();
};

struct Rack {
  std::vector<Fixed> items{{"a"}};

  SR_BeginStruct(SReflectPathEditTest::Rack);
  SR_Field(items);
  SR_EndStruct();
};

SReflect::TypeInfo const& kRobot = SReflect::GetTypeInfo<Robot>();

picojson::value Json(std::string const& text) {
  picojson::value json;
  std::string error;
  picojson::parse(json, text.begin(), text.end(), &error);
  EXPECT_TRUE(error.empty()) << error;
  return json;
}

std::string GetJson(Robot const& robot, std::string_view path) {
  picojson::value json;
  EXPECT_TRUE(SReflect::GetJsonAtPath(&robot, kRobot, path, json)) << path;
  return json.serialize();
}

// Set the value at path, expecting no errors
void SetJson(Robot& robot, std::string_view path, std::string const& json) {
  SReflect::PathError error;
  SReflect::IssueList issues;
  EXPECT_TRUE(SReflect::SetJsonAtPath(&robot, kRobot, path, Json(json), &error, &issues))
      << path << ": " << error.message << (issues.empty() ? "" : issues.front().ToString());
}

std::vector<std::string> IssueStrings(SReflect::IssueList const& issues) {
  std::vector<std::string> strings;
  for (SReflect::IssueReport const& issue : issues) {
    strings.push_back(issue.ToString());
  }
  return strings;
}

struct Edit {
  std::string path;
  SReflect::EditOp op;
  picojson::value value;
};

template <typename T>
std::vector<Edit> DiffObj(T const& a, T const& b) {
  std::vector<Edit> edits;
  SReflect::Diff(
      SReflect::GetTypeInfo<T>(),
      &a,
      &b,
      [&](std::string const& path, SReflect::EditOp op, picojson::value const& value) {
        edits.push_back({path, op, value});
      });
  return edits;
}

std::vector<Edit> DiffRobots(Robot const& a, Robot const& b) {
  return DiffObj(a, b);
}

// Each edit as "<op> <path> <json>", sorted
std::vector<std::string> EditStrings(std::vector<Edit> const& edits) {
  std::vector<std::string> strings;
  for (Edit const& edit : edits) {
    char const* const op = edit.op == SReflect::EditOp::Set ? "set"
        : edit.op == SReflect::EditOp::Insert               ? "insert"
                                                            : "remove";
    strings.push_back(std::string{op} + " " + edit.path + " " + edit.value.serialize());
  }
  std::ranges::sort(strings);
  return strings;
}

// Apply the removes, then the inserts, then the sets.
template <typename T>
void ApplyEdits(T& obj, std::vector<Edit> const& edits) {
  auto const& ti = SReflect::GetTypeInfo<T>();
  for (SReflect::EditOp op :
       {SReflect::EditOp::Remove, SReflect::EditOp::Insert, SReflect::EditOp::Set}) {
    for (Edit const& edit : edits) {
      if (edit.op != op) {
        continue;
      }
      SReflect::IssueList issues;
      bool const ok = op == SReflect::EditOp::Remove ? SReflect::RemoveAtPath(&obj, ti, edit.path)
          : op == SReflect::EditOp::Insert
          ? SReflect::InsertAtPath(&obj, ti, edit.path, edit.value, nullptr, &issues)
          : SReflect::SetJsonAtPath(&obj, ti, edit.path, edit.value, nullptr, &issues);
      EXPECT_TRUE(ok) << edit.path;
    }
  }
}

void Apply(Robot& robot, std::vector<Edit> const& edits) {
  ApplyEdits(robot, edits);
}

TEST(SReflectPathEdit, SetJsonReplacesStructsAndArrays) {
  Robot robot;
  SetJson(robot, "links/palm", R"({"name": "palm"})");
  EXPECT_EQ((Link{"palm", std::nullopt, {}}), robot.links[0]);

  robot.links[1].sensors = {{"cam", 0.5f, "", 1}, {"imu", 0.0f, "", 1}};
  SetJson(robot, "links/thumb/sensors", R"([{"name": "lidar"}])");
  EXPECT_EQ((std::vector<Sensor>{{"lidar", 0.0f, "", 10}}), robot.links[1].sensors);

  SetJson(robot, "weights", "[3]");
  EXPECT_EQ(std::vector<float>{3.0f}, robot.weights);
}

TEST(SReflectPathEdit, SetJsonEngagesAndClearsOptionals) {
  Robot robot;
  SetJson(robot, "links/thumb/mass", "4.5");
  EXPECT_EQ(4.5f, robot.links[1].mass);
  SetJson(robot, "links/thumb/mass", "null");
  EXPECT_EQ(std::nullopt, robot.links[1].mass);
  EXPECT_EQ("null", GetJson(robot, "links/thumb/mass"));

  SetJson(robot, "spare", R"({"name": "spare"})");
  EXPECT_EQ((Link{"spare", std::nullopt, {}}), robot.spare);

  robot.links[0].sensors[0].rate = std::nullopt;
  SetJson(robot, "links/palm", GetJson(robot, "links/palm"));
  EXPECT_EQ(std::nullopt, robot.links[0].sensors[0].rate);
}

TEST(SReflectPathEdit, JsonStringFieldsReadAndWriteInlineJson) {
  Robot robot;
  EXPECT_EQ(R"({"rate":100})", GetJson(robot, "links/palm/sensors/imu/params"));
  SetJson(robot, "links/palm/sensors/imu/params", R"({"rate": 200})");
  EXPECT_EQ(R"({"rate":200})", robot.links[0].sensors[0].params);
  EXPECT_EQ(R"({"rate":200})", GetJson(robot, "links/palm/sensors/imu/params"));
}

TEST(SReflectPathEdit, SetJsonReportsIssuesAtTheirPathAndLeavesTheValue) {
  Robot robot;
  SReflect::IssueList issues;
  EXPECT_FALSE(
      SReflect::SetJsonAtPath(
          &robot, kRobot, "links/palm", Json(R"({"mass": "heavy"})"), nullptr, &issues));
  EXPECT_EQ(
      std::vector<std::string>{"links/palm/mass: Expected JSON number, found string"},
      IssueStrings(issues));
  EXPECT_EQ(Robot{}, robot);
}

TEST(SReflectPathEdit, InsertAppendsAnElementKeyedByTheStep) {
  Robot robot;
  Robot expected;
  expected.links[0].sensors.push_back({"cam", 0.25f, "", 10});
  expected.contacts.push_back({"index", "palm", true});

  SReflect::IssueList issues;
  EXPECT_TRUE(
      SReflect::InsertAtPath(
          &robot, kRobot, "links/palm/sensors/cam", Json(R"({"noise": 0.25})"), nullptr, &issues));
  EXPECT_TRUE(SReflect::InsertAtPath(&robot, kRobot, "contacts/index|palm", Json("{}")));
  EXPECT_EQ(expected, robot);
}

TEST(SReflectPathEdit, InsertRejectsAnExistingOrMismatchedKey) {
  Robot robot;
  SReflect::PathError error;
  EXPECT_FALSE(SReflect::InsertAtPath(&robot, kRobot, "links/thumb", Json("{}"), &error));
  EXPECT_EQ(R"(Key "thumb" already exists)", error.message);
  EXPECT_FALSE(SReflect::InsertAtPath(&robot, kRobot, "contacts/thumb|palm", Json("{}"), &error));
  EXPECT_EQ(R"(Key "thumb|palm" already exists)", error.message);
  EXPECT_FALSE(SReflect::InsertAtPath(&robot, kRobot, "weights/x", Json("1"), &error));
  EXPECT_EQ(R"("weights" is not a resizable keyed array)", error.message);

  SReflect::IssueList issues;
  EXPECT_FALSE(
      SReflect::InsertAtPath(
          &robot, kRobot, "links/wrist", Json(R"({"name": "elbow"})"), nullptr, &issues));
  EXPECT_EQ(
      std::vector<std::string>{R"(links/wrist: Key "elbow" does not match the path)"},
      IssueStrings(issues));
  EXPECT_EQ(Robot{}, robot);
}

TEST(SReflectPathEdit, RemoveKeepsTheOrderOfTheRest) {
  Robot robot;
  EXPECT_TRUE(SReflect::RemoveAtPath(&robot, kRobot, "links/thumb"));
  EXPECT_TRUE(SReflect::RemoveAtPath(&robot, kRobot, "links/#0"));
  Robot expected;
  expected.links = {Robot{}.links[2]};
  EXPECT_EQ(expected, robot);

  SReflect::PathError error;
  EXPECT_FALSE(SReflect::RemoveAtPath(&robot, kRobot, "links/thumb", &error));
  EXPECT_EQ(R"("thumb" not found)", error.message);
  EXPECT_FALSE(SReflect::RemoveAtPath(&robot, kRobot, "weights/#0", &error));
  EXPECT_EQ(R"("weights" is not a resizable keyed array)", error.message);
}

TEST(SReflectPathEdit, ArraysThatCannotInsertOrEraseRefuse) {
  Rack rack;
  SReflect::TypeInfo const& type = SReflect::GetTypeInfo<Rack>();
  SReflect::PathError error;
  EXPECT_FALSE(SReflect::InsertAtPath(&rack, type, "items/b", Json("{}"), &error));
  EXPECT_EQ(R"("items" cannot insert or erase elements)", error.message);
  EXPECT_FALSE(SReflect::RemoveAtPath(&rack, type, "items/a", &error));
  EXPECT_EQ(R"("items" cannot insert or erase elements)", error.message);
  EXPECT_EQ(1, rack.items.size());
}

TEST(SReflectPathEdit, InsertAndRemoveRunPropertySetters) {
  Hand hand;
  SReflect::TypeInfo const& type = SReflect::GetTypeInfo<Hand>();
  EXPECT_TRUE(SReflect::InsertAtPath(&hand, type, "links/index", Json("{}")));
  EXPECT_TRUE(SReflect::RemoveAtPath(&hand, type, "links/palm"));
  EXPECT_EQ(
      (std::vector<Link>{{"thumb", std::nullopt, {}}, {"index", std::nullopt, {}}}), hand.storage);
  EXPECT_EQ(2, hand.setCount);
}

TEST(SReflectPathEdit, DiffListsTheEditsThatTurnAIntoB) {
  Robot a;
  a.scale = 0.0f;
  Robot b = a;
  b.links[0].mass = 3.0f;
  b.links[0].sensors[0].params = R"({"rate":200})";
  b.links.erase(b.links.begin() + 1);
  b.links.push_back({"wrist", std::nullopt, {}});
  b.links.push_back({"elbow", std::nullopt, {}});
  b.contacts[0] = Contact{.linkA = "thumb", .linkB = "palm", .enable = false};
  b.weights = {1.0f};
  b.spare = Link{.name = "spare", .mass = std::nullopt, .sensors = {}};
  b.shape = Sphere{2.0f};
  b.scale = -0.0f;
  b.cache = 5;

  std::vector<std::string> const expected{
      R"(insert links/elbow {"mass":null,"name":"elbow","sensors":[]})",
      R"(insert links/wrist {"mass":null,"name":"wrist","sensors":[]})",
      "remove links/thumb null",
      R"(set contacts/palm|thumb {"enable":false,"linkA":"thumb","linkB":"palm"})",
      "set links/palm/mass 3",
      R"(set links/palm/sensors/imu/params {"rate":200})",
      R"(set shape {"Sphere":{"radius":2}})",
      R"(set spare {"mass":null,"name":"spare","sensors":[]})",
      "set weights [1]",
  };
  EXPECT_EQ(expected, EditStrings(DiffRobots(a, b)));
}

TEST(SReflectPathEdit, ApplyingADiffToAGivesB) {
  Robot a;
  a.spare = Link{.name = "spare", .mass = 1.0f, .sensors = {}};
  Robot b = a;
  b.links[0].sensors.push_back({"cam", 0.1f, R"({"fov":90})", std::nullopt});
  b.links[0].sensors[0].noise = 0.75f;
  b.links[2].mass = std::nullopt;
  b.links.erase(b.links.begin() + 1);
  b.links.push_back({"wrist", 5.0f, {{"force", 0.0f, "", std::nullopt}}, {std::nullopt}});
  b.contacts = {{"thumb", "palm", true}, {"index", "wrist", false}};
  b.spare->mass = 2.0f;
  std::get<Box>(b.shape).size[0] = 2.0f;
  b.tag = 2;

  Robot applied = a;
  Apply(applied, DiffRobots(a, b));
  EXPECT_EQ(b, applied);
}

TEST(SReflectPathEdit, EqualAgreesWithDiff) {
  Robot a;
  Robot b;
  b.links[0].sensors[0].params = R"({ "rate" : 100 })";
  std::ranges::reverse(b.links);
  EXPECT_TRUE(DiffRobots(a, b).empty());
  EXPECT_TRUE(SReflect::Equal(kRobot, &a, &b));

  a.scale = b.scale = std::numeric_limits<float>::quiet_NaN();
  EXPECT_TRUE(SReflect::Equal(kRobot, &a, &b));

  b.links[0].sensors.push_back({"cam", 0.0f, "", 10});
  EXPECT_EQ(1, DiffRobots(a, b).size());
  EXPECT_FALSE(SReflect::Equal(kRobot, &a, &b));
}

TEST(SReflectPathEdit, ArraysWithSharedKeysAreOneValue) {
  Robot a;
  a.links[1].name = "palm";
  Robot b = a;
  b.links[1].mass = 7.0f;
  std::vector<Edit> const edits = DiffRobots(a, b);
  ASSERT_EQ(1, edits.size());
  EXPECT_EQ("links", edits[0].path);
  EXPECT_EQ(SReflect::EditOp::Set, edits[0].op);
}

TEST(SReflectPathEdit, EqualHandlesNonFiniteMapKeysWithoutThrowing) {
  using FloatMap = std::unordered_map<float, int>;
  auto const& type = SReflect::GetTypeInfo<FloatMap>();
  float const nan = std::numeric_limits<float>::quiet_NaN();
  float const inf = std::numeric_limits<float>::infinity();

  FloatMap a;
  a.emplace(nan, 1);
  a.emplace(inf, 2);
  a.emplace(-inf, 3);
  FloatMap b;
  b.emplace(nan, 1);
  b.emplace(inf, 2);
  b.emplace(-inf, 3);
  EXPECT_TRUE(SReflect::Equal(type, &a, &b));

  FloatMap c;
  c.emplace(nan, 9);
  c.emplace(inf, 2);
  c.emplace(-inf, 3);
  EXPECT_FALSE(SReflect::Equal(type, &a, &c));
}

TEST(SReflectPathEdit, RemoveAtPathRejectsEmptyQuotedOrBareKey) {
  Robot robot;
  size_t const before = robot.links.size();

  SReflect::PathError error;
  EXPECT_FALSE(SReflect::RemoveAtPath(&robot, kRobot, "links/\"\"", &error));
  EXPECT_EQ(error.message, "Expected an element key or index");
  EXPECT_EQ(robot.links.size(), before);

  error = {};
  EXPECT_FALSE(SReflect::RemoveAtPath(&robot, kRobot, "links/", &error));
  EXPECT_EQ(error.message, "Unexpected \"/\" after empty string");
  EXPECT_EQ(robot.links.size(), before);
}

struct IndexedLink {
  std::string name;
  int parent = -1;

  bool operator==(IndexedLink const&) const = default;

  SR_BeginStruct(SReflectPathEditTest::IndexedLink);
  SRA_ArrayKey("name");
  SR_Field(name);
  SR_Field(parent);
  SRA_IndexRef("links");
  SR_EndStruct();
};

struct IndexedRobot {
  std::vector<IndexedLink> links;

  bool operator==(IndexedRobot const&) const = default;

  SR_BeginStruct(SReflectPathEditTest::IndexedRobot);
  SR_Field(links);
  SR_EndStruct();
};

struct OptionalIndexedRobot {
  std::optional<std::vector<IndexedLink>> links;
  int root = 0;

  bool operator==(OptionalIndexedRobot const&) const = default;

  SR_BeginStruct(SReflectPathEditTest::OptionalIndexedRobot);
  SR_Field(links);
  SR_Field(root);
  SR_EndStruct();
};

struct VariantIndexedRobot {
  std::variant<std::vector<IndexedLink>, int> links = 0;
  int chosen = 0;

  bool operator==(VariantIndexedRobot const&) const = default;

  SR_BeginStruct(SReflectPathEditTest::VariantIndexedRobot);
  SR_Field(links);
  SR_Field(chosen) SRA_IndexRef("links");
  SR_EndStruct();
};

TEST(SReflectPathEdit, KeyedDiffPreservesIndexRefOrderOnMiddleInsertAndReorder) {
  auto const& kIndexed = SReflect::GetTypeInfo<IndexedRobot>();

  // Exact case: links [A, B] -> [A, C, B] with indexRef parent 1 -> 2 (pointing to B).
  IndexedRobot a{.links = {{"A", -1}, {"B", 1}}};
  IndexedRobot b{.links = {{"A", -1}, {"C", 0}, {"B", 2}}};
  IndexedRobot applied = a;
  ApplyEdits(applied, DiffObj(a, b));
  EXPECT_EQ(applied, b);
  ASSERT_EQ(applied.links.size(), 3u);
  EXPECT_EQ(applied.links[static_cast<size_t>(applied.links[2].parent)].name, "B");
  EXPECT_TRUE(SReflect::Equal(kIndexed, &applied, &b));

  // Wrong order [A, B, C] with parent=2 points to C instead of B: Equal must return false!
  IndexedRobot wrongOrder{.links = {{"A", -1}, {"B", 2}, {"C", 0}}};
  EXPECT_FALSE(SReflect::Equal(kIndexed, &wrongOrder, &b));

  // Pure append [A, B] -> [A, B, C] preserves positions and STILL emits granular keyed Insert.
  IndexedRobot appended{.links = {{"A", -1}, {"B", 1}, {"C", 0}}};
  auto const appendEdits = DiffObj(a, appended);
  ASSERT_EQ(appendEdits.size(), 1u);
  EXPECT_EQ(appendEdits[0].path, "links/C");
  EXPECT_EQ(appendEdits[0].op, SReflect::EditOp::Insert);

  // Optional-wrapped keyed array referenced by IndexRef must ALSO preserve order.
  OptionalIndexedRobot oa{.links = std::vector<IndexedLink>{{"X", -1}, {"Y", 0}}, .root = 0};
  OptionalIndexedRobot ob{.links = std::vector<IndexedLink>{{"Y", 0}, {"X", -1}}, .root = 1};
  OptionalIndexedRobot optApplied = oa;
  ApplyEdits(optApplied, DiffObj(oa, ob));
  EXPECT_EQ(optApplied, ob);
  EXPECT_EQ((*optApplied.links)[static_cast<size_t>(optApplied.root)].name, "X");

  // Variant-wrapped keyed array referenced by IndexRef must ALSO preserve order.
  auto const& kVar = SReflect::GetTypeInfo<VariantIndexedRobot>();
  VariantIndexedRobot va{.links = std::vector<IndexedLink>{{"X", -1}, {"Y", 0}}, .chosen = 0};
  VariantIndexedRobot vb{.links = std::vector<IndexedLink>{{"Y", 0}, {"X", -1}}, .chosen = 0};
  EXPECT_FALSE(SReflect::Equal(kVar, &va, &vb));
  auto const varEdits = DiffObj(va, vb);
  ASSERT_EQ(varEdits.size(), 1u);
  EXPECT_EQ(varEdits[0].path, "links");
  EXPECT_EQ(varEdits[0].op, SReflect::EditOp::Set);
}

struct GateA {
  std::string name;
  float threshold = 0.0f;
  SR_BeginStruct(SReflectPathEditTest::GateA);
  SRA_ArrayKey("name");
  SR_Field(name);
  SR_Field(threshold);
  SR_EndStruct();
};

struct GateB {
  std::string name;
  int count = 0;
  SR_BeginStruct(SReflectPathEditTest::GateB);
  SRA_ArrayKey("name");
  SR_Field(name);
  SR_Field(count);
  SR_EndStruct();
};

struct GateHolder {
  std::vector<std::variant<GateA, GateB>> gates;
  SR_BeginStruct(SReflectPathEditTest::GateHolder);
  SR_Field(gates);
  SR_EndStruct();
};

TEST(SReflectPathEdit, KeyedVariantArraySupportsVisitSetInsertRemoveAndDiff) {
  auto const& kHolder = SReflect::GetTypeInfo<GateHolder>();
  GateHolder h{
      .gates = {GateA{.name = "near", .threshold = 0.05f}, GateB{.name = "hits", .count = 3}}};

  picojson::value got;
  ASSERT_TRUE(SReflect::GetJsonAtPath(&h, kHolder, "gates/near/threshold", got));
  EXPECT_NEAR(got.get<double>(), 0.05, 1e-6);
  ASSERT_TRUE(
      SReflect::SetJsonAtPath(&h, kHolder, "gates/hits/count", picojson::value{int64_t{7}}));
  EXPECT_EQ(std::get<GateB>(h.gates[1]).count, 7);

  // Insert injects the key into the active variant alternative's struct object.
  picojson::value const insJson{picojson::object{
      {"GateA", picojson::value{picojson::object{{"threshold", picojson::value{0.2}}}}}}};
  ASSERT_TRUE(SReflect::InsertAtPath(&h, kHolder, "gates/far", insJson));
  ASSERT_EQ(h.gates.size(), 3u);
  EXPECT_EQ(std::get<GateA>(h.gates[2]).name, "far");
  EXPECT_NEAR(std::get<GateA>(h.gates[2]).threshold, 0.2f, 1e-6);

  ASSERT_TRUE(SReflect::RemoveAtPath(&h, kHolder, "gates/near"));
  ASSERT_EQ(h.gates.size(), 2u);
  EXPECT_EQ(std::get<GateB>(h.gates[0]).name, "hits");

  // Diff across keyed variant elements must compare via TypeInfo (no StructTypeInfo downcast UB).
  GateHolder hEdited = h;
  std::get<GateB>(hEdited.gates[0]).count = 42;
  std::vector<std::pair<std::string, int64_t>> scalarEdits;
  SReflect::Diff(
      kHolder,
      &h,
      &hEdited,
      [&](std::string const& path, SReflect::EditOp op, picojson::value const& value) {
        if (op == SReflect::EditOp::Set && value.is<double>()) {
          scalarEdits.emplace_back(path, static_cast<int64_t>(value.get<double>()));
        }
      });
  ASSERT_EQ(scalarEdits.size(), 1u);
  EXPECT_EQ(scalarEdits[0].first, "gates/hits/count");
  EXPECT_EQ(scalarEdits[0].second, 42);
}

struct GateKeyedId {
  std::string id;
  int count = 0;
  SR_BeginStruct(SReflectPathEditTest::GateKeyedId);
  SRA_ArrayKey("id");
  SR_Field(id);
  SR_Field(count);
  SR_EndStruct();
};

struct GateUnkeyed {
  int count = 0;
  SR_BeginStruct(SReflectPathEditTest::GateUnkeyed);
  SR_Field(count);
  SR_EndStruct();
};

struct MismatchedVariantHolder {
  std::vector<std::variant<GateA, GateKeyedId>> gates;
  SR_BeginStruct(SReflectPathEditTest::MismatchedVariantHolder);
  SR_Field(gates);
  SR_EndStruct();
};

struct PartiallyKeyedVariantHolder {
  std::vector<std::variant<GateA, GateUnkeyed>> gates;
  SR_BeginStruct(SReflectPathEditTest::PartiallyKeyedVariantHolder);
  SR_Field(gates);
  SR_EndStruct();
};

TEST(SReflectPathEdit, VariantArrayWithMismatchedOrMissingArrayKeyIsNotKeyAddressable) {
  {
    auto const& kMismatched = SReflect::GetTypeInfo<MismatchedVariantHolder>();
    MismatchedVariantHolder m{
        .gates = {
            GateA{.name = "near", .threshold = 0.05f}, GateKeyedId{.id = "hits", .count = 3}}};
    picojson::value got;
    EXPECT_FALSE(SReflect::GetJsonAtPath(&m, kMismatched, "gates/near/threshold", got));
    EXPECT_FALSE(
        SReflect::SetJsonAtPath(&m, kMismatched, "gates/near/threshold", picojson::value{0.5}));
    picojson::value const ins{picojson::object{
        {"GateA", picojson::value{picojson::object{{"threshold", picojson::value{0.2}}}}}}};
    EXPECT_FALSE(SReflect::InsertAtPath(&m, kMismatched, "gates/far", ins));
    EXPECT_FALSE(SReflect::RemoveAtPath(&m, kMismatched, "gates/near"));
    // Positional indexing still works as a normal unkeyed array.
    ASSERT_TRUE(SReflect::GetJsonAtPath(&m, kMismatched, "gates/0/threshold", got));
    EXPECT_NEAR(got.get<double>(), 0.05, 1e-6);
  }
  {
    auto const& kPartial = SReflect::GetTypeInfo<PartiallyKeyedVariantHolder>();
    PartiallyKeyedVariantHolder p{
        .gates = {GateA{.name = "near", .threshold = 0.05f}, GateUnkeyed{.count = 3}}};
    picojson::value got;
    EXPECT_FALSE(SReflect::GetJsonAtPath(&p, kPartial, "gates/near/threshold", got));
    EXPECT_FALSE(
        SReflect::SetJsonAtPath(&p, kPartial, "gates/near/threshold", picojson::value{0.5}));
    picojson::value const ins{picojson::object{
        {"GateA", picojson::value{picojson::object{{"threshold", picojson::value{0.2}}}}}}};
    EXPECT_FALSE(SReflect::InsertAtPath(&p, kPartial, "gates/far", ins));
    EXPECT_FALSE(SReflect::RemoveAtPath(&p, kPartial, "gates/near"));
    ASSERT_TRUE(SReflect::GetJsonAtPath(&p, kPartial, "gates/0/threshold", got));
    EXPECT_NEAR(got.get<double>(), 0.05, 1e-6);
  }
}

struct StageMapHolder {
  std::unordered_map<std::string, GateA> stages;
  SR_BeginStruct(SReflectPathEditTest::StageMapHolder);
  SR_Field(stages);
  SR_EndStruct();
};

TEST(SReflectPathEdit, StringKeyedMapSupportsVisitSetInsertAndRemove) {
  auto const& kStages = SReflect::GetTypeInfo<StageMapHolder>();
  StageMapHolder h{.stages = {{"grasp", GateA{.name = "near", .threshold = 0.05f}}}};

  picojson::value got;
  ASSERT_TRUE(SReflect::GetJsonAtPath(&h, kStages, "stages/grasp/threshold", got));
  EXPECT_NEAR(got.get<double>(), 0.05, 1e-6);
  ASSERT_TRUE(
      SReflect::SetJsonAtPath(&h, kStages, "stages/grasp/threshold", picojson::value{0.12}));
  EXPECT_NEAR(h.stages.at("grasp").threshold, 0.12f, 1e-6);

  picojson::value const ins{
      picojson::object{{"name", picojson::value{"place"}}, {"threshold", picojson::value{0.02}}}};
  ASSERT_TRUE(SReflect::InsertAtPath(&h, kStages, "stages/place", ins));
  EXPECT_EQ(h.stages.size(), 2u);
  EXPECT_NEAR(h.stages.at("place").threshold, 0.02f, 1e-6);
  EXPECT_FALSE(SReflect::InsertAtPath(&h, kStages, "stages/place", ins));

  ASSERT_TRUE(SReflect::RemoveAtPath(&h, kStages, "stages/grasp"));
  EXPECT_EQ(h.stages.size(), 1u);
  EXPECT_FALSE(SReflect::RemoveAtPath(&h, kStages, "stages/grasp"));
}

struct PoseRand {
  std::string poseClass;
  SR_BeginStruct(SReflectPathEditTest::PoseRand);
  SRA_ArrayKey("$type");
  SR_Field(poseClass);
  SR_EndStruct();
};

struct PrefabRand {
  std::vector<std::string> names;
  SR_BeginStruct(SReflectPathEditTest::PrefabRand);
  SRA_ArrayKey("$type");
  SR_Field(names);
  SR_EndStruct();
};

struct TypeKeyedHolder {
  std::vector<std::variant<PoseRand, PrefabRand>> items;
  SR_BeginStruct(SReflectPathEditTest::TypeKeyedHolder);
  SR_Field(items);
  SR_EndStruct();
};

TEST(SReflectPathEdit, TypeKeyedVariantArraySupportsVisitSetInsertRemoveAndDiff) {
  auto const& kHolder = SReflect::GetTypeInfo<TypeKeyedHolder>();
  TypeKeyedHolder h{.items = {PrefabRand{.names = {"a", "b"}}}};

  picojson::value got;
  ASSERT_TRUE(SReflect::GetJsonAtPath(&h, kHolder, "items/PrefabRand/names", got));
  EXPECT_EQ(got.get<picojson::array>().size(), 2u);
  ASSERT_TRUE(
      SReflect::SetJsonAtPath(
          &h,
          kHolder,
          "items/PrefabRand/names",
          picojson::value{picojson::array{picojson::value{"x"}}}));
  EXPECT_EQ(std::get<PrefabRand>(h.items[0]).names, (std::vector<std::string>{"x"}));

  // Unwrapped Insert wraps automatically under the path step's variant type name.
  picojson::value const unwrapped{picojson::object{{"poseClass", picojson::value{"tight"}}}};
  ASSERT_TRUE(SReflect::InsertAtPath(&h, kHolder, "items/PoseRand", unwrapped));
  ASSERT_EQ(h.items.size(), 2u);
  EXPECT_EQ(std::get<PoseRand>(h.items[1]).poseClass, "tight");
  // Duplicate key or mismatched wrapped type name fails loudly.
  EXPECT_FALSE(SReflect::InsertAtPath(&h, kHolder, "items/PoseRand", unwrapped));
  picojson::value const wrongWrapped{
      picojson::object{{"PrefabRand", picojson::value{picojson::object{}}}}};
  TypeKeyedHolder h2;
  EXPECT_FALSE(SReflect::InsertAtPath(&h2, kHolder, "items/PoseRand", wrongWrapped));

  int editCount = 0;
  SReflect::Diff(
      kHolder, &h2, &h, [&](std::string const&, SReflect::EditOp, picojson::value const&) {
        ++editCount;
      });
  EXPECT_GT(editCount, 0);
  ASSERT_TRUE(SReflect::RemoveAtPath(&h, kHolder, "items/PoseRand"));
  EXPECT_EQ(h.items.size(), 1u);
}

} // namespace
} // namespace SReflectPathEditTest

namespace {

struct ElementWithUnreflected {
  std::string name;
  int hiddenTag = 0; // Intentionally NOT reflected.

  SR_BeginStruct(ElementWithUnreflected);
  SRA_ArrayKey("name");
  SR_Field(name);
  SR_EndStruct();
};

// Minimal resizable ArrayTypeInfo overriding ONLY
// CanResize/GetNumElements/SetNumElements/GetElement (same surface as mochi::DynamicArrayTypeInfo),
// exercising base ArrayTypeInfo::InsertElement/EraseElement.
struct MinimalResizableArrayTypeInfo final : SReflect::ArrayTypeInfo {
  bool resizable = true;
  [[nodiscard]] bool CanResize() const override {
    return resizable;
  }
  size_t GetNumElements(void const* obj) const override {
    return static_cast<std::vector<ElementWithUnreflected> const*>(obj)->size();
  }
  bool SetNumElements(void* obj, size_t n) const override {
    if (!resizable) {
      return false;
    }
    auto& v = *static_cast<std::vector<ElementWithUnreflected>*>(obj);
    v.resize(n);
    return true;
  }
  void* GetElement(void* obj, size_t i) const override {
    return &(*static_cast<std::vector<ElementWithUnreflected>*>(obj))[i];
  }
  void const* GetElement(void const* obj, size_t i) const override {
    return &(*static_cast<std::vector<ElementWithUnreflected> const*>(obj))[i];
  }
  [[nodiscard]] bool IsMemCopySafe() const override {
    return false;
  }
};

} // namespace

TEST(SReflectPathEdit, DefaultArrayInsertAndErasePreserveUnreflectedMembersAndAliasing) {
  static auto* const info = SReflect::MakeDynamicArrayTypeInfo<
      MinimalResizableArrayTypeInfo,
      std::vector<ElementWithUnreflected>,
      ElementWithUnreflected>("MinimalResizable", true);
  info->resizable = true;

  std::vector<ElementWithUnreflected> arr;
  arr.shrink_to_fit();

  ElementWithUnreflected const a{.name = "a", .hiddenTag = 101};
  ElementWithUnreflected const b{.name = "b", .hiddenTag = 202};
  ElementWithUnreflected const c{.name = "c", .hiddenTag = 303};
  ASSERT_TRUE(info->InsertElement(&arr, 0, &b));
  ASSERT_TRUE(info->InsertElement(&arr, 0, &a));
  ASSERT_TRUE(info->InsertElement(&arr, 1, &c));
  ASSERT_EQ(arr.size(), 3u);
  EXPECT_EQ(arr[0].name, "a");
  EXPECT_EQ(arr[0].hiddenTag, 101);
  EXPECT_EQ(arr[1].name, "c");
  EXPECT_EQ(arr[1].hiddenTag, 303);
  EXPECT_EQ(arr[2].name, "b");
  EXPECT_EQ(arr[2].hiddenTag, 202);

  // Force reallocation on aliased insert: shrink_to_fit so size == capacity, then insert &arr[0].
  arr.shrink_to_fit();
  ASSERT_TRUE(info->InsertElement(&arr, 2, info->GetElement(&arr, 0)));
  ASSERT_EQ(arr.size(), 4u);
  EXPECT_EQ(arr[2].name, "a");
  EXPECT_EQ(arr[2].hiddenTag, 101);
  EXPECT_EQ(arr[3].name, "b");
  EXPECT_EQ(arr[3].hiddenTag, 202);

  // Erase middle element and check remaining unreflected tags survive.
  ASSERT_TRUE(info->EraseElement(&arr, 1));
  ASSERT_EQ(arr.size(), 3u);
  EXPECT_EQ(arr[0].hiddenTag, 101);
  EXPECT_EQ(arr[1].hiddenTag, 101);
  EXPECT_EQ(arr[2].hiddenTag, 202);

  // Out-of-bounds and non-resizable return false leaving arr unchanged.
  EXPECT_FALSE(info->InsertElement(&arr, 99, &a));
  EXPECT_FALSE(info->EraseElement(&arr, 99));
  info->resizable = false;
  EXPECT_FALSE(info->InsertElement(&arr, 0, &a));
  EXPECT_FALSE(info->EraseElement(&arr, 0));
  EXPECT_EQ(arr.size(), 3u);
}

namespace {

struct ThrowingCopyTracker {
  std::unordered_set<void const*> live;
  int doubleDestructs = 0;
  int copyCalls = 0;
  int throwOnCopy = -1;
};

ThrowingCopyTracker* gThrowingTracker = nullptr;

struct ThrowingCopyElement {
  std::string name;

  ThrowingCopyElement() {
    if (gThrowingTracker != nullptr) {
      gThrowingTracker->live.insert(this);
    }
  }
  explicit ThrowingCopyElement(std::string n) : name(std::move(n)) {
    if (gThrowingTracker != nullptr) {
      gThrowingTracker->live.insert(this);
    }
  }
  ThrowingCopyElement(ThrowingCopyElement const& other) : name(other.name) {
    if (gThrowingTracker != nullptr) {
      ++gThrowingTracker->copyCalls;
      if (gThrowingTracker->copyCalls == gThrowingTracker->throwOnCopy) {
        throw std::runtime_error("injected copy failure");
      }
      gThrowingTracker->live.insert(this);
    }
  }
  ThrowingCopyElement& operator=(ThrowingCopyElement const&) = default;
  ~ThrowingCopyElement() {
    if (gThrowingTracker != nullptr) {
      if (gThrowingTracker->live.erase(this) == 0) {
        ++gThrowingTracker->doubleDestructs;
      }
    }
  }

  SR_BeginStruct(ThrowingCopyElement);
  SRA_ArrayKey("name");
  SR_Field(name);
  SR_EndStruct();
};

struct ThrowingResizableArrayTypeInfo final : SReflect::ArrayTypeInfo {
  bool failShrink = false;
  [[nodiscard]] bool CanResize() const override {
    return true;
  }
  size_t GetNumElements(void const* obj) const override {
    return static_cast<std::vector<ThrowingCopyElement> const*>(obj)->size();
  }
  bool SetNumElements(void* obj, size_t n) const override {
    auto& v = *static_cast<std::vector<ThrowingCopyElement>*>(obj);
    if (failShrink && n < v.size()) {
      return false;
    }
    v.resize(n);
    return true;
  }
  void* GetElement(void* obj, size_t i) const override {
    return &(*static_cast<std::vector<ThrowingCopyElement>*>(obj))[i];
  }
  void const* GetElement(void const* obj, size_t i) const override {
    return &(*static_cast<std::vector<ThrowingCopyElement> const*>(obj))[i];
  }
  [[nodiscard]] bool IsMemCopySafe() const override {
    return false;
  }
};

} // namespace

TEST(SReflectPathEdit, DefaultArrayInsertAndEraseAreExceptionSafeAndVectorBoolReturnsFalse) {
  static auto* const info = SReflect::MakeDynamicArrayTypeInfo<
      ThrowingResizableArrayTypeInfo,
      std::vector<ThrowingCopyElement>,
      ThrowingCopyElement>("ThrowingResizable", true);
  info->failShrink = false;

  // 1) Throwing during InsertElement shift must never double-destroy any slot on unwind.
  {
    ThrowingCopyTracker tracker;
    gThrowingTracker = &tracker;
    {
      std::vector<ThrowingCopyElement> arr;
      arr.reserve(8);
      arr.emplace_back("a");
      arr.emplace_back("b");
      arr.emplace_back("c");
      ThrowingCopyElement const x{"x"};
      // Copy 1 = AlignedElementTmp, Copy 2 = shift slot 2->3 -> throw right after slot 3 destroyed!
      tracker.copyCalls = 0;
      tracker.throwOnCopy = 2;
      EXPECT_THROW((void)info->InsertElement(&arr, 0, &x), std::runtime_error);
      tracker.throwOnCopy = -1;
    }
    gThrowingTracker = nullptr;
    EXPECT_EQ(tracker.doubleDestructs, 0);
    EXPECT_TRUE(tracker.live.empty());
  }

  // 2) Throwing during EraseElement shift must never double-destroy any slot on unwind.
  {
    ThrowingCopyTracker tracker;
    gThrowingTracker = &tracker;
    {
      std::vector<ThrowingCopyElement> arr;
      arr.reserve(8);
      arr.emplace_back("a");
      arr.emplace_back("b");
      arr.emplace_back("c");
      // Copy 1 = saved element 0, Copy 2 = shift slot 1->0 -> throw right after slot 0 destroyed!
      tracker.copyCalls = 0;
      tracker.throwOnCopy = 2;
      EXPECT_THROW((void)info->EraseElement(&arr, 0), std::runtime_error);
      tracker.throwOnCopy = -1;
    }
    gThrowingTracker = nullptr;
    EXPECT_EQ(tracker.doubleDestructs, 0);
    EXPECT_TRUE(tracker.live.empty());
  }

  // 3) EraseElement returning false on failed SetNumElements shrink rolls back obj unchanged.
  {
    std::vector<ThrowingCopyElement> arr;
    arr.emplace_back("a");
    arr.emplace_back("b");
    arr.emplace_back("c");
    info->failShrink = true;
    EXPECT_FALSE(info->EraseElement(&arr, 0));
    info->failShrink = false;
    ASSERT_EQ(arr.size(), 3u);
    EXPECT_EQ(arr[0].name, "a");
    EXPECT_EQ(arr[1].name, "b");
    EXPECT_EQ(arr[2].name, "c");
  }

  // 4) std::vector<bool> InsertElement and EraseElement return false without throwing.
  {
    auto const& vbType = SReflect::GetTypeInfo<std::vector<bool>>();
    std::vector<bool> bits{true, false};
    bool const val = true;
    EXPECT_FALSE(vbType.InsertElement(&bits, 0, &val));
    EXPECT_FALSE(vbType.EraseElement(&bits, 0));
    EXPECT_EQ(bits, (std::vector<bool>{true, false}));
  }

  // 5) std::vector InsertElement/EraseElement enforce bounds checks and return false.
  {
    auto const& vecType = SReflect::GetTypeInfo<std::vector<int>>();
    std::vector<int> nums{1, 2, 3};
    int const v = 9;
    EXPECT_FALSE(vecType.InsertElement(&nums, 4, &v));
    EXPECT_FALSE(vecType.InsertElement(&nums, 0, nullptr));
    EXPECT_FALSE(vecType.EraseElement(&nums, 3));
    EXPECT_EQ(nums, (std::vector<int>{1, 2, 3}));
  }
}
