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

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace superdex::control {

enum class CollisionShape {
  SweptSphere, /* a sphere (start == end) or capsule */
  Box, /* an oriented box centered at start (== end), radius 0 */
};

/* @brief A sphere (start == end) or capsule (every point within radius of the segment from start
 * to end), or a box, fixed in a model frame. */
struct CollisionBody {
  std::string name;
  /* A model frame, or "world" for the model root frame. */
  std::string frame;
  Eigen::Vector3d start = Eigen::Vector3d::Zero(); /* [m], in frame */
  Eigen::Vector3d end = Eigen::Vector3d::Zero();
  double radius = 0.0; /* [m], positive for a sphere or capsule, 0 for a box */
  CollisionShape shape = CollisionShape::SweptSphere;
  /* Box only: frame from box axes, and the half side lengths [m], positive. */
  Eigen::Quaterniond rotation = Eigen::Quaterniond::Identity();
  Eigen::Vector3d halfExtents = Eigen::Vector3d::Zero();
};

struct CollisionPair {
  std::string first;
  std::string second;
};

struct CollisionGeometry {
  std::vector<CollisionBody> bodies;
  /* Body names: only these pairs are checked. */
  std::vector<CollisionPair> pairs;
};

/* @brief Parses a collision geometry document. Every key is required unless marked optional, and
 * unknown keys are errors.
 *
 *   description                 optional free text
 *   provenance                  object describing how the geometry was made (source meshes and
 *                               their hashes, generator version); not interpreted
 *   bodies                      array of
 *     name, frame               strings; frame is a model frame or "world"
 *     type                      "sphere" with center, "capsule" with start and end, or "box" with
 *                               center and half_extents (3 numbers each, in frame [m]) and an
 *                               optional rotation (frame from box axes, a unit quaternion
 *                               x, y, z, w; default identity)
 *     radius                    [m]; not for a box
 *     provenance                optional object, not interpreted (e.g. the volume ratio)
 *   pairs                       array of {"first": name, "second": name}
 *
 * Returns nullopt and sets error, naming the offending key, when the document does not match this
 * schema, a radius or half extent is not positive, a rotation is not a unit quaternion, a name
 * repeats, or a pair names an unknown body, one body twice, or two boxes. Frames are checked
 * against the model when the geometry is used. */
[[nodiscard]] std::optional<CollisionGeometry> ParseCollisionGeometry(
    std::string_view json,
    std::string& error);

/* @brief Writes geometry as a collision geometry document, with an empty provenance.
 * ParseCollisionGeometry reads it back unchanged. */
[[nodiscard]] std::string SerializeCollisionGeometry(CollisionGeometry const& geometry);

/* @brief A sphere or capsule in world coordinates: the points within radius of the segment. */
struct SweptSphere {
  Eigen::Vector3d start = Eigen::Vector3d::Zero();
  Eigen::Vector3d end = Eigen::Vector3d::Zero();
  double radius = 0.0;
};

struct PrimitiveDistance {
  /* phi = |c_A - c_B| - r_A - r_B: the gap between the surfaces, negative when they overlap. */
  double distance = 0.0;
  /* The closest points c_A, c_B of the two core segments. */
  Eigen::Vector3d closestA = Eigen::Vector3d::Zero();
  Eigen::Vector3d closestB = Eigen::Vector3d::Zero();
  /* Unit (c_A - c_B) / |c_A - c_B|: the direction that separates A from B. */
  Eigen::Vector3d normal = Eigen::Vector3d::UnitX();
  /* The cores (nearly) touch, |c_A - c_B| < 1e-9, so the normal is the fallback given. */
  bool degenerate = false;
};

/* @brief Signed distances between primitives, with the closest core points and normal. When the
 * cores touch, the normal is fallbackNormal normalized (UnitX if it is zero); it is never NaN.
 * The capsule kernels follow Ericson, Real-Time Collision Detection, 5.1.9, including parallel
 * and zero-length segments. */
[[nodiscard]] PrimitiveDistance SphereSphereDistance(
    SweptSphere const& a,
    SweptSphere const& b,
    Eigen::Vector3d const& fallbackNormal);
[[nodiscard]] PrimitiveDistance SphereCapsuleDistance(
    SweptSphere const& sphere,
    SweptSphere const& capsule,
    Eigen::Vector3d const& fallbackNormal);
[[nodiscard]] PrimitiveDistance CapsuleCapsuleDistance(
    SweptSphere const& a,
    SweptSphere const& b,
    Eigen::Vector3d const& fallbackNormal);
/* @brief The kernel for the pair's shapes (a sphere has start == end). */
[[nodiscard]] PrimitiveDistance PrimitiveDistanceBetween(
    SweptSphere const& a,
    SweptSphere const& b,
    Eigen::Vector3d const& fallbackNormal);

/* @brief An oriented box in world coordinates. */
struct OrientedBox {
  Eigen::Vector3d center = Eigen::Vector3d::Zero();
  Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity(); /* world from box axes */
  Eigen::Vector3d halfExtents = Eigen::Vector3d::Zero(); /* [m], positive */
};

/* @brief Signed distance between a sphere or capsule A and a box B. closestA is the point of A's
 * core segment nearest the box (by signed distance, so the deepest one when the core enters it)
 * and closestB the nearest point of the box surface. Outside, distance = |closestA - closestB| -
 * radius and the normal points from closestB to closestA; when closestA lies on or inside the box,
 * the normal is the outward normal of the nearest face and distance is minus closestA's depth minus
 * the radius. Never degenerate. */
[[nodiscard]] PrimitiveDistance SweptSphereBoxDistance(
    SweptSphere const& a,
    OrientedBox const& box);

/* @brief Lower bounds on the distances above from each capsule's core midpoint and extent (half
 * its core length plus its radius): every point of a capsule lies within its extent of the
 * midpoint, and distances are 1-Lipschitz, so |m_a - m_b| - e_a - e_b <= PrimitiveDistanceBetween
 * and the box's signed distance at m less e <= SweptSphereBoxDistance. */
[[nodiscard]] inline double SweptSphereDistanceBound(
    Eigen::Vector3d const& midA,
    double extentA,
    Eigen::Vector3d const& midB,
    double extentB) {
  return (midA - midB).norm() - extentA - extentB;
}
[[nodiscard]] inline double
SweptSphereBoxDistanceBound(Eigen::Vector3d const& mid, double extent, OrientedBox const& box) {
  Eigen::Vector3d const q =
      (box.rotation.transpose() * (mid - box.center)).cwiseAbs() - box.halfExtents;
  return q.cwiseMax(0.0).norm() + std::min(q.maxCoeff(), 0.0) - extent;
}

/* @brief SweptSphereBoxDistance(...).distance for a sphere (center, radius), bit for bit, without
 * the witness points and normal. */
[[nodiscard]] double
SphereBoxDistance(Eigen::Vector3d const& center, double radius, OrientedBox const& box);

} // namespace superdex::control
