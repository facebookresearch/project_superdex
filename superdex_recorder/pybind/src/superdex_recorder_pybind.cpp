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

#include <mochi_core/pybind/pybind_module_name.h>
#include <superdex_recorder/episode_reader.h>
#include <superdex_recorder/episode_restorer.h>
#include <superdex_recorder/frame_bank.h>
#include <superdex_recorder/physics_recorder.h>
#include <superdex_recorder/recorder.h>
#include <superdex_recorder/robot_shadow.h>
#include <superdex_recorder/robotics_recorder.h>
#include <superdex_recorder/skeleton_shadow.h>

#include <mochi_physics/pybind/core/pybind_core.h>
#include <superdex_robotics/superdex_robotics.h>
#include <superdex_robotics/utils/file_utils.h>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;

#define SUPERDEX_RECORDER_MODULE_NAME MOCHI_PYBIND_MODULE_NAME(superdex_recorder)

namespace {

template <typename Function>
void CallWithError(Function&& function) {
  mochi::Error error;
  function(error);
  if (!error.IsOK()) {
    throw mochi::MochiErrorException{error};
  }
}

template <typename Function>
auto CallWithErrorResult(Function&& function) {
  mochi::Error error;
  auto result = function(error);
  if (!error.IsOK()) {
    throw mochi::MochiErrorException{error};
  }
  return result;
}

using RealArray = nb::ndarray<mochi::real const, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

/* A bank's size and precision, its actors (and whether a static one moves during episodes or its
 * pose varies across them) and its controllers' target fields. */
std::string DescribeFrameBank(
    std::filesystem::path const& path,
    superdex::recorder::FrameBank const& bank) {
  using namespace superdex::recorder;
  size_t numFrames = 0;
  for (BankEpisode const& episode : bank.episodes) {
    numFrames += episode.frames.size();
  }
  std::string text = path.string() + ": " + std::to_string(bank.episodes.size()) + " episodes, " +
      std::to_string(numFrames) + " frames, " + (sizeof(mochi::real) == 4 ? "fp32" : "fp64") + "\n";
  BankEpisode const& first = bank.episodes[0];
  for (size_t a = 0; a < first.actors.size(); ++a) {
    BankActor const& actor = first.actors[a];
    text += "  actor " + std::string{actor.path} + ": " + (actor.isStatic ? "static " : "") +
        std::string{actor.type};
    if (actor.isStatic) {
      bool const varies =
          std::any_of(bank.episodes.begin(), bank.episodes.end(), [&](BankEpisode const& other) {
            return other.actors.size() != first.actors.size() ||
                !(other.actors[a].rootRotations == actor.rootRotations) ||
                !(other.actors[a].rootTranslations == actor.rootTranslations);
          });
      bool const moves =
          std::any_of(bank.episodes.begin(), bank.episodes.end(), [&](BankEpisode const& other) {
            return a < other.actors.size() && other.actors[a].rootTranslations.size() > 3;
          });
      text += moves ? ", moves during episodes"
          : varies  ? ", pose varies across episodes"
                    : ", one pose in every episode";
    }
    text += "\n";
  }
  for (BankController const& controller : first.controllers) {
    text += "  controller " + std::string{controller.id} + ":";
    for (BankTarget const& target : controller.targets) {
      text += " " + std::string{target.name};
    }
    text += "\n";
  }
  return text;
}

mochi::Span<mochi::real const> AsSpan(RealArray const& values) {
  return {values.data(), values.size()};
}

superdex::recorder::SampleTime
Sample(uint64_t frame, double simulationTimeSec, std::optional<double> wallTimeSec) {
  return {.frame = frame, .simulationTimeSec = simulationTimeSec, .wallTimeSec = wallTimeSec};
}

/* Binds an EpisodeReader method that reads one component of one entity. */
template <auto Read>
auto ReadComponent() {
  return [](superdex::recorder::EpisodeReader const& self,
            std::string const& entityPath,
            std::string const& component) {
    return CallWithErrorResult(
        [&](mochi::Error& error) { return (self.*Read)(entityPath, component, error); });
  };
}

} // namespace

// NOLINTNEXTLINE(performance-unnecessary-value-param)
NB_MODULE(SUPERDEX_RECORDER_MODULE_NAME, module) {
  nb::set_leak_warnings(false);
  nb::module_::import_("superdex.physics");
  nb::module_::import_("superdex.robotics");

  using namespace superdex::recorder;

  nb::class_<RecorderConfig>(
      module, "RecorderConfig", "Output directory and per-series buffering limits for recordings.")
      .def(
          nb::new_([](std::filesystem::path outputDirectory,
                      size_t chunkMaxBytes,
                      double chunkMaxDurationSec) {
            return RecorderConfig{
                .outputDirectory = std::move(outputDirectory),
                .chunkMaxBytes = chunkMaxBytes,
                .chunkMaxDurationSec = chunkMaxDurationSec};
          }),
          "Set the output directory and chunk limits; begin_episode validates the settings.",
          nb::arg("output_directory"),
          nb::arg("chunk_max_bytes") = RecorderConfig{}.chunkMaxBytes,
          nb::arg("chunk_max_duration_sec") = RecorderConfig{}.chunkMaxDurationSec)
      .def_rw(
          "output_directory",
          &RecorderConfig::outputDirectory,
          "Directory created when an episode begins, containing committed .rrd files.")
      .def_rw(
          "chunk_max_bytes",
          &RecorderConfig::chunkMaxBytes,
          "Buffered-byte threshold per series, at most 1 GB; a chunk can exceed it by one sample. "
          "Zero disables this limit and buffer reuse.")
      .def_rw(
          "chunk_max_duration_sec",
          &RecorderConfig::chunkMaxDurationSec,
          "Chunk span in simulation time [s], finite and non-negative. Zero disables this limit; "
          "with both limits disabled, rows are written at commit.");

  nb::class_<EpisodeMetadata>(
      module, "EpisodeMetadata", "Application-provided string properties stored with an episode.")
      .def(
          nb::new_([](std::map<std::string, std::string> properties) {
            return EpisodeMetadata{std::move(properties)};
          }),
          "Copy string properties; begin_episode rejects empty keys and stores values unchanged.",
          nb::arg("properties") = std::map<std::string, std::string>{});

  nb::class_<Episode>(
      module,
      "Episode",
      "A transactional recording that owns its sample series. Commit explicitly to publish the "
      "file; leaving a context without committing discards it. Recording failures raise "
      "superdex.physics.Error.")
      .def(
          "commit_sync",
          [](Episode& self) {
            CallWithError([&](mochi::Error& error) { self.CommitSync(error); });
          },
          "Finish buffered writes and publish the .rrd file before returning. "
          "Stop recording first.")
      .def(
          "commit_async",
          [](Episode& self) {
            CallWithError([&](mochi::Error& error) { self.CommitAsync(error); });
          },
          "Start publication in the background after recording has stopped. Use wait_for_commit "
          "to report background failures; releasing the episode waits for completion.")
      .def(
          "wait_for_commit",
          [](Episode& self) {
            CallWithError([&](mochi::Error& error) { self.WaitForCommit(error); });
          },
          "Wait for a started commit and raise any background error. Call from the committing "
          "thread; waiting before commit is an error.",
          nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro(
          "is_commit_finished",
          &Episode::IsCommitFinished,
          "True after successful synchronous commit or finished asynchronous commit, even if "
          "publication failed. Use wait_for_commit to check the result.")
      .def(
          "abort",
          [](Episode& self, std::string const& reason) {
            CallWithError([&](mochi::Error& error) { self.Abort(reason, error); });
          },
          "Discard the temporary recording and log the reason. A committed or discarded episode "
          "cannot be aborted; stop recording before calling.",
          nb::arg("reason"))
      .def_prop_ro("episode_id", &Episode::GetEpisodeId, "The episode UUID used in its filename.")
      .def_prop_ro(
          "output_path",
          [](Episode const& self) { return self.GetOutputPath(); },
          "Final .rrd path; the file appears only after successful commit.")
      .def_prop_ro("is_active", &Episode::IsActive, "Whether the episode still accepts writes.")
      .def(
          "get_wall_time_sec",
          &Episode::GetWallTimeSec,
          "Monotonic time [s] since this episode began, for record's optional wall_time_sec.")
      .def(
          "__enter__",
          [](Episode& self) -> Episode& { return self; },
          "Return this episode; a context does not commit automatically.",
          nb::rv_policy::reference)
      .def(
          "__exit__",
          [](Episode& self, nb::handle, nb::handle exception, nb::handle) {
            if (!self.IsActive()) {
              return false;
            }

            mochi::Error error;
            self.Abort("episode context exited without commit", error);
            if (!error.IsOK()) {
              if (exception.is_none()) {
                throw mochi::MochiErrorException{error};
              }
              exception.attr("add_note")("Episode cleanup also failed: " + error.ToString());
            }
            return false;
          },
          "Abort an active episode without suppressing the context's exception.",
          nb::arg("exception_type").none(),
          nb::arg("exception").none(),
          nb::arg("traceback").none());

  nb::class_<Recorder>(
      module,
      "Recorder",
      "Starts independent transactional episodes in one directory. Reuse a recorder across "
      "episodes to reuse chunk buffers; episodes can outlive it.")
      .def(
          nb::init<RecorderConfig>(),
          "Copy the configuration; validation occurs when begin_episode opens a recording.",
          nb::arg("config"))
      .def(
          "begin_episode",
          [](Recorder const& self, EpisodeMetadata const& metadata) {
            return CallWithErrorResult(
                [&](mochi::Error& error) { return self.BeginEpisode(metadata, error); });
          },
          "Create the output directory if needed and return a new episode. Invalid settings, "
          "empty property keys and file-opening failures raise superdex.physics.Error.",
          nb::arg("metadata") = EpisodeMetadata{});

  nb::class_<PhysicsRecorderConfig>(
      module, "PhysicsRecorderConfig", "Optional contact channels and scene actor binding names.")
      .def(nb::init<>(), "Use default channels: contact forces are not recorded.")
      .def_rw(
          "record_contact_forces",
          &PhysicsRecorderConfig::recordContactForces,
          "Record contact forces [N] and viewer arrows. Only rigid, articulated and rod "
          "contact bodies are supported; enabling this with other bodies is an error.")
      .def_rw(
          "contact_force_visualization_scale_meters_per_newton",
          &PhysicsRecorderConfig::contactForceVisualizationScaleMetersPerNewton,
          "Viewer arrow length per force [m/N]. Must be finite and positive when contact "
          "recording is enabled; does not scale stored forces.")
      .def_rw(
          "spawn_names",
          &PhysicsRecorderConfig::spawnNames,
          "Pairs of actor handles and non-empty task spawn names, stored for binding actors in "
          "rebuilt scenes. Original runtime names are also retained.");

  nb::class_<PhysicsRecorder>(
      module,
      "PhysicsRecorder",
      "Records the scene actors present at construction: rigid, articulated, soft and rod states, "
      "plus geometry and physical parameters. Static poses are sampled initially and when they "
      "change; nested soft "
      "deformation and actors added later are not recorded. Keep the scene alive while in use.")
      .def(
          nb::new_([](Episode& episode, mochi::Scene& scene, PhysicsRecorderConfig const& config) {
            return CallWithErrorResult([&](mochi::Error& error) {
              return std::make_unique<PhysicsRecorder>(episode, scene, config, error);
            });
          }),
          "Register current actors and configured channels, retaining Python references to the "
          "episode and scene. Initialization failures raise superdex.physics.Error.",
          nb::arg("episode"),
          nb::arg("scene"),
          nb::arg("config") = PhysicsRecorderConfig{},
          nb::keep_alive<0, 2>(),
          nb::keep_alive<0, 3>())
      .def(
          "record",
          [](PhysicsRecorder& self,
             uint64_t frame,
             double simulationTimeSec,
             std::optional<double> wallTimeSec) {
            CallWithError([&](mochi::Error& error) {
              self.Record(Sample(frame, simulationTimeSec, wallTimeSec), error);
            });
          },
          "Sample current state after a step, using its frame and total simulation time [s]. "
          "An initial pre-step sample is allowed; contact samples start after time advances past "
          "construction. Frames must increase and times must not decrease. wall_time_sec is "
          "optional elapsed episode time [s]; use it consistently. Destroyed actors raise "
          "superdex.physics.Error.",
          nb::arg("frame"),
          nb::arg("simulation_time_sec"),
          nb::arg("wall_time_sec") = nb::none());

  // Native episode reader, which the parity tests compare with Rerun's own reader.
  nb::class_<EpisodeComponent>(module, "_EpisodeComponent")
      .def_ro("entity_path", &EpisodeComponent::entityPath)
      .def_ro("component", &EpisodeComponent::component)
      .def_ro("is_static", &EpisodeComponent::isStatic);
  nb::class_<ScalarRows>(module, "_ScalarRows")
      .def_ro("frames", &ScalarRows::frames)
      .def_ro("simulation_times_ns", &ScalarRows::simulationTimesNs)
      .def_ro("offsets", &ScalarRows::offsets)
      .def_ro("values", &ScalarRows::values);
  nb::class_<EpisodeReader>(module, "_EpisodeReader")
      .def(
          nb::new_([](std::filesystem::path const& path) {
            return CallWithErrorResult(
                [&](mochi::Error& error) { return EpisodeReader::Open(path, error); });
          }),
          nb::arg("path"))
      .def("components", &EpisodeReader::GetComponents)
      .def(
          "read_static_texts",
          ReadComponent<&EpisodeReader::ReadStaticTexts>(),
          nb::arg("entity_path"),
          nb::arg("component"))
      .def(
          "read_static_scalars",
          ReadComponent<&EpisodeReader::ReadStaticScalars>(),
          nb::arg("entity_path"),
          nb::arg("component"))
      .def(
          "read_scalars",
          ReadComponent<&EpisodeReader::ReadScalars>(),
          nb::arg("entity_path"),
          nb::arg("component"));

  // Native core of the Python EpisodeRestorer.
  nb::class_<RecordedActor>(module, "_RecordedActor")
      .def_ro("path", &RecordedActor::path)
      .def_ro("handle", &RecordedActor::handle)
      .def_prop_ro(
          "is_articulated",
          [](RecordedActor const& actor) { return actor.type == mochi::ActorType::Articulated; })
      .def_ro("is_static", &RecordedActor::isStatic);
  module.def(
      "_bind_recorded_actors",
      [](mochi::Scene& scene, EpisodeReader const& recording) {
        return CallWithErrorResult(
            [&](mochi::Error& error) { return BindRecordedActors(scene, recording, error); });
      },
      nb::arg("scene"),
      nb::arg("recording"));
  nb::class_<EpisodeRestorer>(module, "_EpisodeRestorer")
      .def(
          nb::new_([](mochi::Scene& scene, EpisodeReader const& recording) {
            return CallWithErrorResult([&](mochi::Error& error) {
              return EpisodeRestorer::Create(scene, recording, error);
            });
          }),
          nb::arg("scene"),
          nb::arg("recording"),
          nb::keep_alive<0, 1>())
      .def_prop_ro("frames", &EpisodeRestorer::GetFrames)
      .def("actors", &EpisodeRestorer::GetActors)
      .def(
          "restore_frame",
          [](EpisodeRestorer& self, size_t frameIndex) {
            CallWithError([&](mochi::Error& error) { self.RestoreFrame(frameIndex, error); });
          },
          nb::arg("frame_index"));

  // Native cores of superdex.recorder.frame_bank.
  module.def(
      "_pack_frame_bank",
      [](std::vector<std::filesystem::path> const& recordings, std::filesystem::path const& out) {
        CallWithError([&](mochi::Error& error) {
          SaveFrameBank(PackFrameBank({recordings.data(), recordings.size()}, error), out, error);
        });
      },
      nb::arg("recordings"),
      nb::arg("out"),
      nb::call_guard<nb::gil_scoped_release>());
  module.def(
      "_describe_frame_bank",
      [](std::filesystem::path const& path) {
        auto const bank =
            CallWithErrorResult([&](mochi::Error& error) { return LoadFrameBank(path, error); });
        return DescribeFrameBank(path, *bank);
      },
      nb::arg("path"));

  // Content hash that the Unreal recorder stores for the scene archive and task files.
  module.def(
      "_hash_file",
      [](std::string const& path) {
        auto const hash = CallWithErrorResult(
            [&](mochi::Error& error) { return superdex::robotics::HashGenericFile(path, error); });
        return std::string{hash.c_str(), hash.size()};
      },
      nb::arg("path"));

  nb::class_<RoboticsRecorder>(
      module,
      "RoboticsRecorder",
      "Records the robot's current controllers and applied joint effort alongside physics. "
      "The robot and its robotics context must remain alive; controllers added later are not "
      "registered.")
      .def(
          nb::new_([](Episode& episode, superdex::robotics::Bot& robot) {
            return CallWithErrorResult([&](mochi::Error& error) {
              return std::make_unique<RoboticsRecorder>(episode, robot, error);
            });
          }),
          "Register controller constants and streams, retaining the episode and robot. Another "
          "recorder with the same articulated actor name in this episode is an error.",
          nb::arg("episode"),
          nb::arg("robot"),
          nb::keep_alive<0, 2>(),
          nb::keep_alive<0, 3>())
      .def(
          "record",
          [](RoboticsRecorder& self,
             uint64_t frame,
             double simulationTimeSec,
             std::optional<double> wallTimeSec) {
            CallWithError([&](mochi::Error& error) {
              self.Record(Sample(frame, simulationTimeSec, wallTimeSec), error);
            });
          },
          "Record controller outputs and the effort applied for the next step, using the current "
          "physics frame and simulation time [s]. Frames must increase; optional "
          "wall_time_sec is elapsed episode time [s]. Destroyed robots or registered controllers "
          "raise superdex.physics.Error.",
          nb::arg("frame"),
          nb::arg("simulation_time_sec"),
          nb::arg("wall_time_sec") = nb::none());

  nb::class_<RobotShadow>(
      module,
      "RobotShadow",
      "A named visualization pose copied from a robot's geometry and articulation. Recording a "
      "shadow does not change the simulated robot or create restorable actor state.")
      .def(
          nb::new_([](Episode& episode,
                      superdex::robotics::Bot& robot,
                      std::string id,
                      std::optional<size_t> subtreeRootLinkIndex,
                      std::array<uint8_t, 4> color) {
            return CallWithErrorResult([&](mochi::Error& error) {
              return std::make_unique<RobotShadow>(
                  episode,
                  robot,
                  RobotShadowConfig{std::move(id), subtreeRootLinkIndex, color},
                  error);
            });
          }),
          "Create a full-robot or subtree shadow. id must be non-empty and unique among this "
          "robot's shadows; color_rgba uses four 0-to-255 channels. Retains the episode and robot.",
          nb::arg("episode"),
          nb::arg("robot"),
          nb::arg("id"),
          nb::arg("subtree_root_link_index") = nb::none(),
          nb::arg("color_rgba") = RobotShadowConfig{}.colorRgba,
          nb::keep_alive<0, 2>(),
          nb::keep_alive<0, 3>())
      .def(
          "record",
          [](RobotShadow& self,
             uint64_t frame,
             double simulationTimeSec,
             mochi::TransformRT const& worldFromAnchor,
             RealArray const& jointPositions,
             std::optional<double> wallTimeSec) {
            CallWithError([&](mochi::Error& error) {
              self.Record(
                  Sample(frame, simulationTimeSec, wallTimeSec),
                  worldFromAnchor,
                  AsSpan(jointPositions),
                  error);
            });
          },
          "Record all robot DOFs in actor order, even for a subtree. world_from_anchor places "
          "the robot root or selected subtree root in world space, with translation [m]. "
          "joint_positions is a contiguous 1D CPU array at the active physics precision. "
          "A frame can repeat at a later simulation time; frame numbers and times must not "
          "decrease. simulation_time_sec and optional wall_time_sec are times [s].",
          nb::arg("frame"),
          nb::arg("simulation_time_sec"),
          nb::arg("world_from_anchor"),
          nb::arg("joint_positions"),
          nb::arg("wall_time_sec") = nb::none());

  nb::class_<SkeletonShadow>(
      module,
      "SkeletonShadow",
      "A named keypoint visualization attached to a robot's recording identity. It is not "
      "simulated or restored; points and parent connections are drawn in the viewer.")
      .def(
          nb::new_([](Episode& episode,
                      superdex::robotics::Bot& robot,
                      std::string id,
                      std::vector<std::string> keypointNames,
                      std::vector<int32_t> parentIndices,
                      std::string label,
                      std::array<uint8_t, 4> color,
                      float keypointRadiusMeters) {
            return CallWithErrorResult([&](mochi::Error& error) {
              return std::make_unique<SkeletonShadow>(
                  episode,
                  robot,
                  SkeletonShadowConfig{
                      .id = std::move(id),
                      .label = std::move(label),
                      .keypointNames = std::move(keypointNames),
                      .parentIndices = std::move(parentIndices),
                      .colorRgba = color,
                      .keypointRadiusMeters = keypointRadiusMeters},
                  error);
            });
          }),
          "Create a shadow with non-empty unique keypoint names and one parent per point "
          "(a preceding index or -1). id must be non-empty and unique among this robot's shadows. "
          "An empty label uses id; RGBA channels are 0 to 255. "
          "Radius [m] must be positive and finite. "
          "Retains the episode; the robot is used only at construction.",
          nb::arg("episode"),
          nb::arg("robot"),
          nb::arg("id"),
          nb::arg("keypoint_names"),
          nb::arg("parent_indices"),
          nb::arg("label") = "",
          nb::arg("color_rgba") = SkeletonShadowConfig{}.colorRgba,
          nb::arg("keypoint_radius_meters") = SkeletonShadowConfig{}.keypointRadiusMeters,
          nb::keep_alive<0, 2>())
      .def(
          "record",
          [](SkeletonShadow& self,
             uint64_t frame,
             double simulationTimeSec,
             nb::ndarray<mochi::real const, nb::c_contig, nb::device::cpu> const& worldKeypointsXyz,
             std::optional<double> wallTimeSec) {
            CallWithError([&](mochi::Error& error) {
              MOCHI_ERROR_IF_NOT(
                  (worldKeypointsXyz.ndim() == 1 && worldKeypointsXyz.size() % 3 == 0) ||
                      (worldKeypointsXyz.ndim() == 2 && worldKeypointsXyz.shape(1) == 3),
                  error,
                  "Skeleton shadow keypoints must be XYZ triples, as a flat or an (N, 3) array.");
              MOCHI_ERROR_RETURN(error);
              mochi::Span<mochi::real const> const xyz{
                  worldKeypointsXyz.data(), worldKeypointsXyz.size()};
              std::vector<mochi::Real3> keypoints(xyz.size() / 3);
              for (size_t i = 0; i < keypoints.size(); ++i) {
                keypoints[i] = {xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]};
              }
              self.Record(Sample(frame, simulationTimeSec, wallTimeSec), keypoints, error);
            });
          },
          "Record finite world-space XYZ positions [m], in keypoint-name order. Supply a "
          "contiguous CPU array at the active physics precision, flat or shaped (N, 3). Supply one "
          "position per keypoint. Unchanged samples are omitted. A frame can repeat at a later "
          "simulation time; frame numbers and times must not decrease. "
          "simulation_time_sec and optional wall_time_sec are times [s].",
          nb::arg("frame"),
          nb::arg("simulation_time_sec"),
          nb::arg("world_keypoints_xyz"),
          nb::arg("wall_time_sec") = nb::none())
      .def(
          "record_untracked",
          [](SkeletonShadow& self,
             uint64_t frame,
             double simulationTimeSec,
             std::optional<double> wallTimeSec) {
            CallWithError([&](mochi::Error& error) {
              self.RecordUntracked(Sample(frame, simulationTimeSec, wallTimeSec), error);
            });
          },
          "Hide the skeleton until the next tracked sample. A frame can repeat at a later "
          "simulation time; frame numbers and times must not decrease. simulation_time_sec "
          "and optional wall_time_sec are times [s].",
          nb::arg("frame"),
          nb::arg("simulation_time_sec"),
          nb::arg("wall_time_sec") = nb::none());
}
