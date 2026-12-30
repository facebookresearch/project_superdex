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

#include "tuner_scene.h"

#include "scene_context.h"
#include "scene_simulation.h"

#include <mochi_core/test/log_suppression.h>
#include <mochi_core/test/mochi_test_helpers.h>
#include <superdex_robotics/scene/bot_scene.h>
#include <superdex_robotics/superdex_robotics.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace superdex::web {
namespace {

using mochi::real;
using mochi::Real3;

std::string PaperCups(std::string const& file) {
  return mochi::test::GetAssetPath("prefabs/paper_cups/" + file);
}

std::unique_ptr<TunerScene> LoadScene(
    std::string const& path,
    TunerSceneOptions const& options = {}) {
  std::string error;
  std::unique_ptr<TunerScene> scene = TunerScene::Load(path, options, error);
  EXPECT_NE(scene, nullptr) << error;
  return scene;
}

void StepFor(TunerScene& scene, double duration) {
  long const steps = std::lround(duration / scene.GetTimeStep());
  for (long i = 0; i < steps; ++i) {
    scene.Step();
  }
}

int FindBody(TunerScene const& scene, std::string const& name) {
  auto const& bodies = scene.GetBodies();
  auto const it = std::find_if(
      bodies.begin(), bodies.end(), [&](TunerBody const& body) { return body.name == name; });
  return it == bodies.end() ? -1 : static_cast<int>(it - bodies.begin());
}

std::vector<Real3> Positions(TunerScene const& scene) {
  std::vector<Real3> positions;
  positions.reserve(scene.GetBodies().size());
  for (int i = 0; i < static_cast<int>(scene.GetBodies().size()); ++i) {
    positions.push_back(scene.GetBodyPose(i).GetTranslation());
  }
  return positions;
}

real LargestMove(std::vector<Real3> const& from, std::vector<Real3> const& to) {
  real largest = 0_r;
  for (size_t i = 0; i < from.size(); ++i) {
    largest = std::max(largest, mochi::Norm(to[i] - from[i]));
  }
  return largest;
}

// The body highest above the ground, and of the lowest bodies the one nearest the middle.
int Highest(TunerScene const& scene) {
  std::vector<Real3> const positions = Positions(scene);
  auto const it = std::max_element(
      positions.begin(), positions.end(), [](Real3 a, Real3 b) { return a[2] < b[2]; });
  return static_cast<int>(it - positions.begin());
}

int LowestNearTheMiddle(TunerScene const& scene) {
  std::vector<Real3> const positions = Positions(scene);
  real lowest = positions[0][2];
  for (Real3 const& p : positions) {
    lowest = std::min(lowest, p[2]);
  }
  Real3 const middle = scene.GetBounds().GetCenter();
  auto const sideways = [&](int i) {
    return std::hypot(positions[i][0] - middle[0], positions[i][1] - middle[1]);
  };
  int best = -1;
  for (int i = 0; i < static_cast<int>(positions.size()); ++i) {
    if (positions[i][2] < lowest + 0.01_r && (best < 0 || sideways(i) < sideways(best))) {
      best = i;
    }
  }
  return best;
}

TEST(TunerScene, LoadsAPrefabWithItsRenderModels) {
  std::unique_ptr<TunerScene> scene = LoadScene(PaperCups("paper_cup_pyramid.mochi_prefab"));
  ASSERT_NE(scene, nullptr);
  ASSERT_EQ(scene->GetBodies().size(), 10u);
  for (TunerBody const& body : scene->GetBodies()) {
    EXPECT_TRUE(std::filesystem::exists(body.renderModelFile)) << body.name;
  }
  EXPECT_GE(FindBody(*scene, "Cup"), 0);
}

// A rigid actor's own scale scales its render model but not the model's offset, as it scales its
// collider.
TEST(TunerScene, RenderModelsFollowTheActorsScale) {
  std::filesystem::path const cups =
      std::filesystem::path(PaperCups("paper_cup.mochi_prefab")).parent_path();
  std::filesystem::path const path =
      std::filesystem::path(testing::TempDir()) / "scaled_cup.mochi_prefab";
  std::ofstream(path) << R"({"actors": {"rigid": [{"name": "Cup", "shape": ")"
                      << (cups / "collision/paper_cup.mochi.h5").generic_string()
                      << R"(", "renderModel": ")"
                      << (cups / "render/paper_cup_render_cube.glb").generic_string()
                      << R"(", "scale": [2, 3, 0.5], "renderModelTranslation": [0.01, 0.02, 0.03],
                         "renderModelScale": [1, 1, 2]}]}})";
  std::unique_ptr<TunerScene> scene = LoadScene(path.string());
  ASSERT_NE(scene, nullptr);
  int const cup = FindBody(*scene, "Cup");
  ASSERT_GE(cup, 0);
  TunerBody const& body = scene->GetBodies()[cup];
  EXPECT_TRUE(
      mochi::test::NearEqualSpan(
          body.actorFromRenderModel.GetTranslation(), Real3{0.01_r, 0.02_r, 0.03_r}));
  EXPECT_TRUE(mochi::test::NearEqualSpan(body.renderModelScale, Real3{2_r, 3_r, 1_r}));
}

TEST(TunerScene, LoadsArticulatedLinksWithTheirRenderModels) {
  std::unique_ptr<TunerScene> scene =
      LoadScene(mochi::test::GetAssetPath("prefabs/puzzle_cube/tuning/solve.superdex_tuner"));
  ASSERT_NE(scene, nullptr);
  ASSERT_FALSE(scene->GetBodies().empty());
  for (TunerBody const& body : scene->GetBodies()) {
    EXPECT_GE(body.link, 0) << body.name;
    EXPECT_TRUE(std::filesystem::exists(body.renderModelFile)) << body.name;
  }
  std::vector<mochi::TransformRT> poses;
  scene->GetBodyPoses(poses);
  ASSERT_EQ(poses.size(), scene->GetBodies().size());
  EXPECT_EQ(poses[1].GetTranslation(), scene->GetBodyPose(1).GetTranslation());
}

TEST(TunerScene, GivesEachBodyTheSurfaceItCollidesWithInItsFrame) {
  std::unique_ptr<TunerScene> scene =
      LoadScene(mochi::test::GetAssetPath("prefabs/puzzle_cube/tuning/solve.superdex_tuner"));
  ASSERT_NE(scene, nullptr);
  std::vector<real> positions;
  std::vector<int> triangles;
  for (int body = 0; body < static_cast<int>(scene->GetBodies().size()); ++body) {
    scene->GetBodyCollisionMesh(body, positions, triangles);
    ASSERT_FALSE(triangles.empty()) << scene->GetBodies()[body].name;
    EXPECT_EQ(triangles.size() % 3, 0u);
    // Within the body's bounds, which come from the same shape.
    mochi::Aabb const bounds = scene->GetBodyBoundsLocal(body);
    for (size_t node = 0; node < positions.size(); node += 3) {
      Real3 const p{positions[node], positions[node + 1], positions[node + 2]};
      for (int axis = 0; axis < 3; ++axis) {
        EXPECT_GE(p[axis], bounds.GetMin()[axis] - 0.001_r);
        EXPECT_LE(p[axis], bounds.GetMax()[axis] + 0.001_r);
      }
    }
  }
}

TEST(TunerScene, PlaysATunerFileAtItsTimeStep) {
  std::unique_ptr<TunerScene> scene = LoadScene(PaperCups("tuning/rest_pyramid.superdex_tuner"));
  ASSERT_NE(scene, nullptr);
  EXPECT_EQ(scene->GetTimeStep(), 0.005);
  std::vector<Real3> const start = Positions(*scene);
  StepFor(*scene, 2.0);
  EXPECT_NEAR(scene->GetSimulationTime(), 2.0, 1e-6);
  // The pyramid starts at rest, and stays up.
  EXPECT_LT(LargestMove(start, Positions(*scene)), 0.001_r); // 1 mm
}

TEST(TunerScene, PlaysTheTunerFilesLoads) {
  std::unique_ptr<TunerScene> scene = LoadScene(PaperCups("tuning/stack.superdex_tuner"));
  ASSERT_NE(scene, nullptr);
  int const pulled = FindBody(*scene, "cup_3/Paper_Cup");
  ASSERT_GE(pulled, 0);
  // The stack tuner pulls the top cup 150 mm straight up between 1.6 s and 2.6 s.
  StepFor(*scene, 1.5);
  real const nestedHeight = scene->GetBodyPose(pulled).GetTranslation()[2];
  StepFor(*scene, 1.2);
  EXPECT_GT(scene->GetBodyPose(pulled).GetTranslation()[2] - nestedHeight, 0.12_r);
}

// The 2x2 speed cube is one articulation whose core links touch its corners: those contacts are the
// cube's own, left out unless asked for.
TEST(TunerScene, RecordsSelfContactsOnlyWhenAsked) {
  auto const contacts = [](bool selfContacts) {
    std::unique_ptr<TunerScene> scene =
        LoadScene(mochi::test::GetAssetPath("prefabs/speed_cube_2x2/tuning/snap.superdex_tuner"));
    mochi::Error error;
    scene->RecordContacts(error, selfContacts);
    EXPECT_TRUE(error.IsOK()) << error.ToString();
    FrameQueue frames;
    scene->SetFrameSink([&frames](SceneFrame&& frame) { frames.Push(std::move(frame)); });
    for (int i = 0; i < 10; ++i) {
      scene->Step();
    }
    return frames.GetNewest()->contacts.size();
  };
  size_t const withoutSelf = contacts(false);
  EXPECT_GT(contacts(true), withoutSelf);
}

TEST(TunerScene, PicksTheBodyUnderARay) {
  std::unique_ptr<TunerScene> scene = LoadScene(PaperCups("tuning/rest_pyramid.superdex_tuner"));
  ASSERT_NE(scene, nullptr);
  // Straight down onto the top of the pyramid: its top cup.
  mochi::Aabb const bounds = scene->GetBounds();
  Real3 const origin{bounds.GetCenter()[0], bounds.GetCenter()[1], bounds.GetMax()[2] + 0.5_r};
  SceneDescription const description = scene->Describe();
  std::vector<mochi::TransformRT> poses;
  scene->GetBodyPoses(poses);
  auto const pick = [&](Real3 const& from, real& outDistance) {
    Real3 localPoint;
    return PickBody(
        description.draggable,
        description.boundsLocal,
        poses,
        from,
        Real3{0_r, 0_r, -1_r},
        outDistance,
        localPoint);
  };
  real distance = 0_r;
  EXPECT_EQ(pick(origin, distance), Highest(*scene));
  EXPECT_NEAR(distance, 0.5_r, 0.01_r);
  EXPECT_EQ(pick(Real3{1_r, 1_r, 1_r}, distance), -1);
}

TEST(TunerScene, DragLiftsACupAndHoldsItsOrientation) {
  std::unique_ptr<TunerScene> scene = LoadScene(PaperCups("tuning/rest_pyramid.superdex_tuner"));
  ASSERT_NE(scene, nullptr);
  int const cup = Highest(*scene);
  mochi::TransformRT const start = scene->GetBodyPose(cup);
  Real3 const grabPoint{0.02_r, 0.01_r, 0_r}; // off center, in the cup's frame
  Real3 const target = start.TransformPoint(grabPoint) + Real3{0_r, 0_r, 0.1_r};
  scene->SetDrag(cup, grabPoint, target);
  StepFor(*scene, 1.0);
  Real3 attachment;
  Real3 hand;
  ASSERT_TRUE(scene->GetDrag(attachment, hand));
  EXPECT_LT(mochi::Norm(hand - target), 1e-4_r);
  EXPECT_LT(mochi::Norm(attachment - target), 0.005_r);
  mochi::Quaternion const turn =
      scene->GetBodyPose(cup).GetRotation() * start.GetRotation().GetConjugate();
  EXPECT_LT(turn.GetAngle(), 0.05_r);
  scene->ClearDrag();
  EXPECT_FALSE(scene->GetDrag(attachment, hand));
}

TEST(TunerScene, DragPullsALoadedCupOutOfThePyramid) {
  // Cups knocked over by the drag can leave the linear solver unconverged for a step.
  auto const quiet = mochi::test::SuppressLogWarning();
  TunerSceneOptions options;
  options.timeStep = 1.0 / 240.0;
  std::unique_ptr<TunerScene> scene =
      LoadScene(PaperCups("tuning/rest_pyramid.superdex_tuner"), options);
  ASSERT_NE(scene, nullptr);
  // A middle cup of the bottom row, under the rows above: out of the pyramid's plane.
  int const cup = LowestNearTheMiddle(*scene);
  ASSERT_GE(cup, 0);
  mochi::Aabb const bounds = scene->GetBounds();
  Real3 const extent = bounds.GetMax() - bounds.GetMin();
  Real3 const out = extent[0] < extent[1] ? Real3{1_r, 0_r, 0_r} : Real3{0_r, 1_r, 0_r};
  Real3 const start = scene->GetBodyPose(cup).GetTranslation();
  for (int i = 1; i <= 240; ++i) {
    scene->SetDrag(cup, Real3{}, start + out * (0.15_r * static_cast<real>(i) / 240_r));
    scene->Step();
  }
  StepFor(*scene, 0.5);
  EXPECT_GT(mochi::Dot(scene->GetBodyPose(cup).GetTranslation() - start, out), 0.12_r);
}

// The key's height after 0.5 s and after 1 s of the MIDI keyboard's feel tuner, with the white
// key's load driven at `magnitude` for the first 0.5 s, or scripted when it is 0.
std::pair<real, real> KeyHeights(real magnitude) {
  std::unique_ptr<TunerScene> scene =
      LoadScene(mochi::test::GetAssetPath("prefabs/midi/tuning/feel.superdex_tuner"));
  auto const& bodies = scene->GetBodies();
  auto const it = std::find_if(bodies.begin(), bodies.end(), [](TunerBody const& body) {
    return body.name.ends_with("key_c4");
  });
  EXPECT_NE(it, bodies.end());
  int const key = static_cast<int>(it - bodies.begin());
  std::string error;
  if (magnitude > 0_r) {
    EXPECT_TRUE(scene->DriveLoad("white_key", magnitude, error)) << error;
  }
  StepFor(*scene, 0.5);
  real const pressed = scene->GetBodyPose(key).GetTranslation()[2];
  if (magnitude > 0_r) {
    EXPECT_TRUE(scene->ReleaseLoad("white_key", error)) << error;
  }
  StepFor(*scene, 0.5);
  return {pressed, scene->GetBodyPose(key).GetTranslation()[2]};
}

TEST(TunerScene, ADrivenLoadReplacesItsScriptUntilReleased) {
  // The script ramps the push on the key from 0 to 1.5 N over 3 s: press it with 3 N at once.
  auto const [scriptedPressed, scriptedReleased] = KeyHeights(0_r);
  auto const [drivenPressed, drivenReleased] = KeyHeights(3_r);
  EXPECT_LT(drivenPressed, scriptedPressed - 0.001_r);
  EXPECT_NEAR(drivenReleased, scriptedReleased, 0.0005_r);
}

TEST(TunerScene, ADrivenPosePathMovesItsBodyToAPosition) {
  std::unique_ptr<TunerScene> scene = LoadScene(PaperCups("tuning/stack.superdex_tuner"));
  ASSERT_NE(scene, nullptr);
  int const cup = FindBody(*scene, "cup_3/Paper_Cup");
  ASSERT_GE(cup, 0);
  ASSERT_EQ(scene->GetLoads().size(), 1u);
  Real3 const point = scene->GetLoads()[0].pointLocal; // where the load holds the cup
  Real3 const target = scene->GetBodyPose(cup).TransformPoint(point) + Real3{0_r, 0_r, 0.15_r};
  std::string error;
  // The script waits until 1.5 s; the driven load lifts the cup at once.
  ASSERT_TRUE(scene->DriveLoadTo("pull", target, error)) << error;
  StepFor(*scene, 0.8);
  EXPECT_LT(mochi::Norm(scene->GetBodyPose(cup).TransformPoint(point) - target), 0.01_r);
}

TEST(TunerScene, DrivingFailsForAMissingLoadOrTheWrongKind) {
  std::unique_ptr<TunerScene> scene = LoadScene(PaperCups("tuning/stack.superdex_tuner"));
  ASSERT_NE(scene, nullptr);
  std::string error;
  EXPECT_FALSE(scene->DriveLoad("pull", 1_r, error));
  EXPECT_FALSE(scene->DriveLoadTo("missing", Real3{}, error));
  EXPECT_FALSE(scene->ReleaseLoad("missing", error));
  EXPECT_FALSE(error.empty());
}

TEST(TunerScene, FailsToLoadAMissingFileOrABadOverride) {
  std::string error;
  std::string const missing =
      mochi::test::GetAssetsDir() + "prefabs/paper_cups/missing.superdex_tuner";
  EXPECT_EQ(TunerScene::Load(missing, {}, error), nullptr);
  EXPECT_FALSE(error.empty());
  TunerSceneOptions options;
  options.prefabOverrides = {{"no.such.path", "1"}};
  error.clear();
  EXPECT_EQ(TunerScene::Load(PaperCups("tuning/rest.superdex_tuner"), options, error), nullptr);
  EXPECT_FALSE(error.empty());
}

// The mean z of a deformable actor's drawn nodes, and checks that they match its surface's indices.
real MeanNodeHeight(TunerScene const& scene, int deformable) {
  std::vector<real> positions;
  std::vector<real> normals;
  scene.GetDeformableNodes(deformable, positions, normals);
  std::vector<int> const& indices = scene.GetDeformables()[deformable].indices;
  int const maxIndex = *std::max_element(indices.begin(), indices.end());
  EXPECT_EQ(positions.size(), 3 * static_cast<size_t>(maxIndex + 1));
  real sum = 0_r;
  for (size_t i = 2; i < positions.size(); i += 3) {
    sum += positions[i];
  }
  return 3_r * sum / static_cast<real>(positions.size());
}

TEST(TunerScene, DrawsASoftActorsVisualMeshWithItsRenderModel) {
  std::unique_ptr<TunerScene> scene =
      LoadScene(mochi::test::GetAssetPath("prefabs/kitchen/sponge/tuning/lift.superdex_tuner"));
  ASSERT_NE(scene, nullptr);
  ASSERT_EQ(scene->GetDeformables().size(), 1u);
  TunerDeformable const& pad = scene->GetDeformables()[0];
  EXPECT_EQ(pad.name, "sponge/pad");
  EXPECT_FALSE(pad.isRod);
  // The pad's tetrahedral mesh embeds its render model as its visual mesh.
  EXPECT_EQ(pad.surface, DeformableSurface::Visual);
  EXPECT_TRUE(pad.renderModelFile.ends_with("render/sponge_pad.glb")) << pad.renderModelFile;
  EXPECT_TRUE(std::filesystem::exists(pad.renderModelFile));
  ASSERT_FALSE(pad.indices.empty());
  EXPECT_EQ(pad.indices.size() % 3, 0u);
  real const startHeight = MeanNodeHeight(*scene, 0);
  // The tuner lifts the grip 10 cm by 1 s; the pad hangs from it.
  StepFor(*scene, 1.2);
  EXPECT_NEAR(MeanNodeHeight(*scene, 0) - startHeight, 0.1_r, 0.02_r);
  std::vector<real> positions;
  std::vector<real> normals;
  scene->GetDeformableNodes(0, positions, normals);
  EXPECT_EQ(normals.size(), positions.size());
}

TEST(TunerScene, WithTheScriptOffOnlyDrivenLoadsAct) {
  std::unique_ptr<TunerScene> scene =
      LoadScene(mochi::test::GetAssetPath("prefabs/kitchen/sponge/tuning/lift.superdex_tuner"));
  ASSERT_NE(scene, nullptr);
  std::string error;
  ASSERT_TRUE(scene->SetScriptEnabled(false, error)) << error;
  EXPECT_FALSE(scene->IsScriptEnabled());
  int const grip = FindBody(*scene, "sponge/grip");
  ASSERT_GE(grip, 0);
  real const restHeight = scene->GetBodyPose(grip).GetTranslation()[2];
  // The script would lift the grip 10 cm by now.
  StepFor(*scene, 1.2);
  real const settledHeight = scene->GetBodyPose(grip).GetTranslation()[2];
  EXPECT_NEAR(settledHeight, restHeight, 0.01_r);

  // The tuner file's 30 N press, by hand, squashes the pad a few millimeters.
  ASSERT_TRUE(scene->DriveLoad("press", 30_r, error)) << error;
  StepFor(*scene, 0.5);
  EXPECT_LT(scene->GetBodyPose(grip).GetTranslation()[2], settledHeight - 0.002_r);
  // Released, it stays off with the script and the pad springs back.
  ASSERT_TRUE(scene->ReleaseLoad("press", error)) << error;
  StepFor(*scene, 0.5);
  EXPECT_NEAR(scene->GetBodyPose(grip).GetTranslation()[2], settledHeight, 0.001_r);
}

TEST(TunerScene, DragPullsASoftActorByTheNodesAroundTheGrabbedOne) {
  std::unique_ptr<TunerScene> scene =
      LoadScene(mochi::test::GetAssetPath("prefabs/kitchen/sponge/tuning/lift.superdex_tuner"));
  ASSERT_NE(scene, nullptr);
  std::string error;
  ASSERT_TRUE(scene->SetScriptEnabled(false, error)) << error;
  StepFor(*scene, 0.2);
  // The pad's side, below the grip, at its middle.
  mochi::Aabb const pad = scene->GetDeformableBounds(0);
  Real3 const grabbed{pad.GetCenter()[0], pad.GetMin()[1], pad.GetCenter()[2]};
  int const node = scene->FindNearestNode(0, grabbed);
  ASSERT_GE(node, 0);
  scene->SetDeformableDrag(0, node, grabbed + Real3{0_r, 0_r, 0.08_r});
  StepFor(*scene, 1.0);
  Real3 attachment;
  Real3 hand;
  ASSERT_TRUE(scene->GetDrag(attachment, hand));
  // The pad, and the grip tied to it, are lifted.
  EXPECT_GT(attachment[2], grabbed[2] + 0.04_r);
  scene->ClearDrag();
  EXPECT_FALSE(scene->GetDrag(attachment, hand));
}

TEST(TunerScene, DragSwingsALinkOnItsJointButNotOneWeldedToTheWorld) {
  std::unique_ptr<TunerScene> scene =
      LoadScene(mochi::test::GetAssetPath("prefabs/kitchen/tuning/rest.superdex_tuner"));
  ASSERT_NE(scene, nullptr);
  int const box = FindBody(*scene, "cabinet/cabinet/box");
  int const door = FindBody(*scene, "cabinet/cabinet/door_left");
  ASSERT_GE(box, 0);
  ASSERT_GE(door, 0);
  EXPECT_FALSE(scene->IsDraggable(box));
  ASSERT_TRUE(scene->IsDraggable(door));
  // Pull the door's free edge 15 cm out from the wall (+X).
  mochi::Aabb const bounds = scene->GetBodyBoundsLocal(door);
  Real3 const edge = bounds.GetCenter();
  Real3 const start = scene->GetBodyPose(door).TransformPoint(edge);
  scene->SetDrag(door, edge, start + Real3{0.15_r, 0_r, 0_r});
  StepFor(*scene, 1.5);
  Real3 attachment;
  Real3 hand;
  ASSERT_TRUE(scene->GetDrag(attachment, hand));
  EXPECT_GT(attachment[0], start[0] + 0.05_r);
}

std::string PickPlaceRed() {
  return mochi::test::GetAssetPath("tasks/box_and_blocks/pick_place_red.superdex_tuner");
}

// Load @p load's mean tracking error over @p duration s, from @p from s on.
real MeanTrackingError(TunerScene& scene, int load, double from, double duration) {
  StepFor(scene, from);
  long const steps = std::lround(duration / scene.GetTimeStep());
  real sum = 0_r;
  for (long i = 0; i < steps; ++i) {
    scene.Step();
    sum += scene.GetLoadTrackingError(load);
  }
  return sum / static_cast<real>(steps);
}

TEST(TunerScene, LoadsASuperDexSceneTunerWithItsRobotsLinksAndRenderModels) {
  std::unique_ptr<TunerScene> scene = LoadScene(PickPlaceRed());
  ASSERT_NE(scene, nullptr);
  EXPECT_EQ(scene->GetTimeStep(), 0.01);
  EXPECT_EQ(scene->GetDuration(), 12.0);
  int withRenderModels = 0;
  for (TunerBody const& body : scene->GetBodies()) {
    withRenderModels += body.link >= 0 && std::filesystem::exists(body.renderModelFile) ? 1 : 0;
  }
  // The FR3's eight links fr3_link0 to fr3_link7 have render models, and so do the gripper's.
  EXPECT_GE(withRenderModels, 8);
  // Its links above the first joint swing; its base is welded to the workbench.
  int const base = FindBody(*scene, "fr3_v2_2f_85/fr3_link0");
  int const forearm = FindBody(*scene, "fr3_v2_2f_85/fr3_link5");
  ASSERT_GE(base, 0);
  ASSERT_GE(forearm, 0);
  EXPECT_FALSE(scene->IsDraggable(base));
  EXPECT_TRUE(scene->IsDraggable(forearm));
}

// The SuperDex scene the tuner file above plays, on its own: its robots and their controllers,
// without the tuner file's task or loads.
TEST(TunerScene, LoadsASuperDexSceneOnItsOwn) {
  std::unique_ptr<TunerScene> scene =
      LoadScene(mochi::test::GetAssetPath("tasks/box_and_blocks/box_and_blocks.superdex_scene"));
  ASSERT_NE(scene, nullptr);
  EXPECT_FALSE(scene->GetBodies().empty());
  EXPECT_GE(FindBody(*scene, "fr3_v2_2f_85/fr3_link5"), 0);
  EXPECT_TRUE(scene->GetLoads().empty());
}

// The viewer draws its own ground.
TEST(TunerScene, LeavesOutTheGroundPlane) {
  // Outside Lab, the G1's Lab controllers are skipped with a warning.
  auto const quiet = mochi::test::SuppressLogWarning();
  std::unique_ptr<TunerScene> scene = LoadScene(
      mochi::test::GetAssetPath(
          "tasks/g1_velocity_flat/g1_velocity_full_collision.superdex_scene"));
  ASSERT_NE(scene, nullptr);
  EXPECT_GE(FindBody(*scene, "unitree_g1_29dof_full_collision/pelvis"), 0);
  EXPECT_LT(FindBody(*scene, "StaticPlane"), 0);
  // So it frames the robot, not the plane's bounds.
  EXPECT_LT(mochi::Norm(scene->GetBounds().GetSize()), 10_r);
}

// A skinned hand draws its skin, posed by its links, in place of the render models of the links it
// stands in for; the links it covers do not collide.
TEST(TunerScene, DrawsABotsSkin) {
  // Outside Lab, the hand's Lab controllers are skipped with a warning.
  auto const quiet = mochi::test::SuppressLogWarning();
  std::unique_ptr<TunerScene> scene = LoadScene(
      mochi::test::GetAssetPath("tasks/wuji_reorient/wuji_reorient_skinned.superdex_scene"));
  ASSERT_NE(scene, nullptr);
  ASSERT_EQ(scene->GetSkins().size(), 1u);
  TunerSkin const& skin = scene->GetSkins()[0];
  EXPECT_TRUE(std::filesystem::exists(skin.renderModelFile)) << skin.renderModelFile;
  EXPECT_FALSE(skin.boneLinks.empty());
  EXPECT_FALSE(skin.triangles.empty());
  auto const& bodies = scene->GetBodies();
  auto const skinned = [&](TunerBody const& body) { return body.actor == skin.actor; };
  EXPECT_TRUE(std::any_of(bodies.begin(), bodies.end(), [&](TunerBody const& body) {
    return skinned(body) && body.renderModelFile.empty();
  }));
  EXPECT_TRUE(std::any_of(bodies.begin(), bodies.end(), [&](TunerBody const& body) {
    return skinned(body) && !body.collides;
  }));
}

// SuperDex Lab's hand tasks fall along -Y.
TEST(TunerScene, TurnsTheWorldZUpWhenGravityPointsDownY) {
  auto const quiet = mochi::test::SuppressLogWarning();
  std::unique_ptr<TunerScene> handScene = LoadScene(
      mochi::test::GetAssetPath("tasks/wuji_reorient/wuji_reorient_skinned.superdex_scene"));
  ASSERT_NE(handScene, nullptr);
  Real3 const up = handScene->GetZUpFromWorld().TransformDirection(Real3{0_r, 1_r, 0_r});
  EXPECT_NEAR(mochi::Norm(up - Real3{0_r, 0_r, 1_r}), 0_r, 1e-6_r);
  std::unique_ptr<TunerScene> armScene =
      LoadScene(mochi::test::GetAssetPath("tasks/box_and_blocks/box_and_blocks.superdex_scene"));
  ASSERT_NE(armScene, nullptr);
  Real3 const z = armScene->GetZUpFromWorld().TransformDirection(Real3{0_r, 0_r, 1_r});
  EXPECT_NEAR(mochi::Norm(z - Real3{0_r, 0_r, 1_r}), 0_r, 1e-6_r);
}

// A SuperDex scene that the test owns and steps, as a lab env owns and steps its own.
class OwnedSuperDexScene {
 public:
  explicit OwnedSuperDexScene(std::string const& path) {
    mochi::Error error;
    bots = std::make_unique<robotics::BotScene>(
        robotics::LoadBotScene(scene, path, GetSceneContext(), _robotics, error));
    EXPECT_TRUE(error.IsOK()) << error.ToString();
  }
  ~OwnedSuperDexScene() {
    bots.reset();
    robotics::DestroyRoboticsContext(_robotics);
    GetSceneContext()->DestroyScene(scene);
  }
  OwnedSuperDexScene(OwnedSuperDexScene const&) = delete;
  OwnedSuperDexScene& operator=(OwnedSuperDexScene const&) = delete;

  mochi::Scene* scene = GetSceneContext()->CreateScene("owned");
  std::unique_ptr<robotics::BotScene> bots;

 private:
  robotics::RoboticsContext* _robotics = robotics::CreateRoboticsContext();
};

TEST(TunerScene, AttachesToASceneThatSomethingElseSteps) {
  OwnedSuperDexScene owned(
      mochi::test::GetAssetPath("tasks/box_and_blocks/box_and_blocks.superdex_scene"));
  int stepped = 0;
  std::unique_ptr<TunerScene> scene =
      TunerScene::Attach(*owned.bots, 0.01, [&](TunerScene& attached) {
        owned.scene->Step(attached.GetTimeStep());
        ++stepped;
      });
  int const forearm = FindBody(*scene, "fr3_v2_2f_85/fr3_link5");
  ASSERT_GE(forearm, 0);
  EXPECT_TRUE(scene->IsDraggable(forearm));
  StepFor(*scene, 0.1);
  EXPECT_EQ(stepped, 10);
  EXPECT_NEAR(scene->GetSimulationTime(), 0.1, 1e-9);
  // The owner steps at its own rate.
  EXPECT_FALSE(scene->SetTimeStep(0.005));
  // The scene outlives the view of it.
  int const actors = owned.scene->GetNumActors();
  scene.reset();
  EXPECT_EQ(owned.scene->GetNumActors(), actors);
}

// A lab steps a decision of several physics steps at a time, ahead of the time it is drawn at.
TEST(TunerScene, RecordsAFrameAfterEachPhysicsStep) {
  OwnedSuperDexScene owned(
      mochi::test::GetAssetPath("tasks/box_and_blocks/box_and_blocks.superdex_scene"));
  std::unique_ptr<TunerScene> scene = TunerScene::Attach(*owned.bots, 0.01, [](TunerScene&) {});
  FrameQueue frames;
  EXPECT_EQ(frames.Find(0.0), nullptr);
  scene->SetFrameSink([&frames](SceneFrame&& frame) { frames.Push(std::move(frame)); });
  EXPECT_EQ(frames.GetSize(), 1u); // the frame now
  scene->RecordSteps(0.0);
  for (int i = 0; i < 4; ++i) {
    owned.scene->Step(0.0025);
  }
  ASSERT_NE(frames.Find(0.0), nullptr);
  EXPECT_EQ(frames.Find(0.0)->time, 0.0);
  EXPECT_NEAR(frames.Find(0.0049)->time, 0.005, 1e-12);
  EXPECT_NEAR(frames.Find(1.0)->time, 0.01, 1e-12);
  EXPECT_EQ(frames.Find(1.0)->bodies.size(), scene->GetBodies().size());
  // A decision that starts at 0.005 s, as after a reset that stepped on its own, takes the frames
  // after it over.
  scene->RecordSteps(0.005);
  EXPECT_EQ(frames.Find(1.0)->time, 0.005);
  owned.scene->Step(0.0025);
  EXPECT_NEAR(frames.Find(1.0)->time, 0.0075, 1e-12);
  EXPECT_NEAR(frames.Find(0.0025)->time, 0.0025, 1e-12);
  // Views draw at their time or later: the frames before the last one at or before it go.
  frames.ForgetBefore(0.006);
  EXPECT_NEAR(frames.Find(0.0)->time, 0.005, 1e-12);
  scene->SetFrameSink(nullptr);
  owned.scene->Step(0.0025);
  EXPECT_NEAR(frames.GetNewest()->time, 0.0075, 1e-12);
}

// What a view draws with: the bodies, which can be dragged, their bounds and collision surfaces.
TEST(TunerScene, DescribesWhatAViewDrawsItWith) {
  std::unique_ptr<TunerScene> scene = LoadScene(PaperCups("tuning/stack.superdex_tuner"));
  ASSERT_NE(scene, nullptr);
  SceneDescription const description = scene->Describe();
  ASSERT_EQ(description.bodies.size(), scene->GetBodies().size());
  ASSERT_EQ(description.draggable.size(), description.bodies.size());
  ASSERT_EQ(description.collisionMeshes.size(), description.bodies.size());
  int const cup = FindBody(*scene, "cup_3/Paper_Cup");
  ASSERT_GE(cup, 0);
  EXPECT_TRUE(description.draggable[cup]);
  EXPECT_FALSE(description.collisionMeshes[cup].triangles.empty());
  EXPECT_GT(description.boundsLocal[cup].GetSize()[2], 0.05_r);
  EXPECT_EQ(description.timeStep, scene->GetTimeStep());
  EXPECT_EQ(description.duration, scene->GetDuration());
  ASSERT_EQ(description.loads.size(), scene->GetLoads().size());
  EXPECT_EQ(description.loads[0].name, scene->GetLoads()[0].name.c_str());
  EXPECT_GT(description.loads[0].magnitude, 0.0);
  EXPECT_TRUE(description.timeStepChanges);
}

TEST(TunerScene, RefusesAFileThatIsNoTunerFilePrefabOrScene) {
  std::string error;
  EXPECT_EQ(
      TunerScene::Load(
          mochi::test::GetAssetPath("tasks/box_and_blocks/box_and_blocks.superdex_task"),
          {},
          error),
      nullptr);
  EXPECT_NE(error.find(".superdex_scene"), std::string::npos) << error;
}

TEST(TunerScene, RefusesPrefabOverridesForASuperDexSceneOnItsOwn) {
  TunerSceneOptions options;
  options.prefabOverrides = {{"scene.gravity", "[0, 0, 5]"}};
  std::string error;
  EXPECT_EQ(
      TunerScene::Load(
          mochi::test::GetAssetPath("tasks/box_and_blocks/box_and_blocks.superdex_scene"),
          options,
          error),
      nullptr);
  EXPECT_FALSE(error.empty());
}

TEST(TunerScene, RobotsFollowTheirControllerInputs) {
  // The task's script: the FR3 and its gripper pick the red block out of one compartment of the box
  // and place it in the other, 30 cm along y. The tool keeps on average within 4 cm of its
  // waypoints.
  std::unique_ptr<TunerScene> scene = LoadScene(PickPlaceRed());
  ASSERT_NE(scene, nullptr);
  ASSERT_EQ(scene->GetLoads()[0].name, "arm");
  int const block = FindBody(*scene, "box_and_blocks/Block_red/Block_red");
  ASSERT_GE(block, 0);
  real const start = scene->GetBodyPose(block).GetTranslation()[1];
  EXPECT_LT(MeanTrackingError(*scene, 0, 1.5, 7.0), 0.04_r);
  StepFor(*scene, 1.0); // the gripper let go at 7.5 s
  EXPECT_GT(scene->GetBodyPose(block).GetTranslation()[1], start + 0.2_r);
  // A controller plays only as scripted.
  std::string error;
  EXPECT_FALSE(scene->DriveLoad("arm", 1_r, error));
  EXPECT_FALSE(error.empty());
}

TEST_IF(MOCHI_INTERNAL, TunerScene, DrawsARodsContactSkin) {
  std::unique_ptr<TunerScene> scene;
  {
#if !MOCHI_USE_DOUBLE_PRECISION
    // Loading this cable triggers the contact stiffness warning in single precision.
    auto const quiet = mochi::test::SuppressLogWarning();
#endif // !MOCHI_USE_DOUBLE_PRECISION
    scene = LoadScene(
        mochi::test::GetAssetPath(
            "prefabs/internal/autonomous_craftsman/fixtures/bundling_fixtures/bundling_rods/"
            "cable_10mm/cable_10mm.superdex_prefab"));
  }
  ASSERT_NE(scene, nullptr);
  ASSERT_EQ(scene->GetDeformables().size(), 1u);
  TunerDeformable const& cable = scene->GetDeformables()[0];
  EXPECT_TRUE(cable.isRod);
  EXPECT_EQ(cable.surface, DeformableSurface::ContactSkin);
  EXPECT_GT(cable.radius, 0_r);
  // The cable lies on the ground, which is at its lowest point, and stays there.
  real const startHeight = MeanNodeHeight(*scene, 0);
  StepFor(*scene, 0.3);
  EXPECT_NEAR(MeanNodeHeight(*scene, 0), startHeight, 0.001_r);
  // Grabbed by its middle and lifted by that node.
  int const node = scene->FindNearestNode(0, Real3{0_r, 0_r, 0_r});
  ASSERT_GE(node, 0);
  scene->SetDeformableDrag(0, node, Real3{0_r, 0_r, 0.1_r});
  StepFor(*scene, 1.0);
  Real3 attachment;
  Real3 hand;
  ASSERT_TRUE(scene->GetDrag(attachment, hand));
  EXPECT_GT(attachment[2], 0.05_r);
}

} // namespace
} // namespace superdex::web
