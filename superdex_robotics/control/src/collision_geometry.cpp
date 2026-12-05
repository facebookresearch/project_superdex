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

#include <superdex/control/collision_geometry.h>

#include "json_fields.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <string>
#include <utility>

namespace superdex::control {
namespace {

using detail::Fields;
using detail::Json;
using detail::SpecError;

// Below this core separation [m] the normal is undefined and the fallback is used.
constexpr double kDegenerateSeparation = 1e-9;
// Squared segment lengths [m^2] below this count as points.
constexpr double kPointLength = 1e-18;
// A box rotation's quaternion norm may differ from 1 by this much.
constexpr double kUnitTolerance = 1e-6;
// Golden-section steps over a segment's [0, 1]: each keeps 0.618 of the interval, so 80 leave less
// than 1e-16 of it.
constexpr int kGoldenSteps = 80;

void ReadBox(Fields& fields, CollisionBody& body) {
  body.shape = CollisionShape::Box;
  body.start = fields.Fixed("center", 3);
  body.end = body.start;
  body.halfExtents = fields.Fixed("half_extents", 3);
  if (fields.Has("rotation")) {
    Eigen::Vector4d const xyzw = fields.Fixed("rotation", 4);
    if (!xyzw.allFinite() || std::abs(xyzw.norm() - 1.0) > kUnitTolerance) {
      throw SpecError("body '" + body.name + "' rotation must be a unit quaternion x, y, z, w");
    }
    body.rotation = Eigen::Quaterniond(xyzw.w(), xyzw.x(), xyzw.y(), xyzw.z()).normalized();
  }
  if (!body.start.allFinite() || !body.halfExtents.allFinite() ||
      !(body.halfExtents.minCoeff() > 0.0)) {
    throw SpecError("body '" + body.name + "' needs a finite center and positive half_extents");
  }
}

CollisionBody ReadBody(Fields fields) {
  CollisionBody body;
  body.name = fields.String("name");
  body.frame = fields.String("frame");
  std::string const type = fields.String("type");
  if (type == "sphere") {
    body.start = fields.Fixed("center", 3);
    body.end = body.start;
  } else if (type == "capsule") {
    body.start = fields.Fixed("start", 3);
    body.end = fields.Fixed("end", 3);
  } else if (type == "box") {
    ReadBox(fields, body);
  } else {
    throw SpecError("body '" + body.name + R"(' type must be "sphere", "capsule" or "box")");
  }
  if (body.shape == CollisionShape::SweptSphere) {
    body.radius = fields.Number("radius");
    if (!(body.radius > 0.0) || !body.start.allFinite() || !body.end.allFinite()) {
      throw SpecError("body '" + body.name + "' needs finite points and a positive radius");
    }
  }
  if (fields.Has("provenance")) {
    (void)fields.Object("provenance");
  }
  fields.Finish();
  return body;
}

CollisionGeometry ReadGeometry(Json const& json) {
  Fields fields(json, "");
  fields.Skip("description");
  (void)fields.Object("provenance");
  CollisionGeometry geometry;
  std::set<std::string, std::less<>> names;
  std::set<std::string, std::less<>> boxes;
  for (Fields& body : fields.Objects("bodies")) {
    geometry.bodies.push_back(ReadBody(std::move(body)));
    CollisionBody const& read = geometry.bodies.back();
    if (!names.insert(read.name).second) {
      throw SpecError("body name '" + read.name + "' repeats");
    }
    if (read.shape == CollisionShape::Box) {
      boxes.insert(read.name);
    }
  }
  for (Fields& pair : fields.Objects("pairs")) {
    CollisionPair entry{.first = pair.String("first"), .second = pair.String("second")};
    pair.Finish();
    std::string const name = "pair (" + entry.first + ", " + entry.second + ")";
    if (names.count(entry.first) == 0 || names.count(entry.second) == 0 ||
        entry.first == entry.second) {
      throw SpecError(name + " must name two different bodies");
    }
    if (boxes.count(entry.first) != 0 && boxes.count(entry.second) != 0) {
      throw SpecError(name + " has two boxes; box-box distance is not supported");
    }
    geometry.pairs.push_back(std::move(entry));
  }
  fields.Finish();
  return geometry;
}

Json Point(Eigen::Vector3d const& point) {
  return Json(std::vector<double>{point.x(), point.y(), point.z()});
}

/* The closest point of segment [start, end] to point. */
Eigen::Vector3d ClosestOnSegment(SweptSphere const& segment, Eigen::Vector3d const& point) {
  Eigen::Vector3d const direction = segment.end - segment.start;
  double const length = direction.squaredNorm();
  if (length <= kPointLength) {
    return segment.start;
  }
  double const t = std::clamp((point - segment.start).dot(direction) / length, 0.0, 1.0);
  return segment.start + t * direction;
}

PrimitiveDistance Finish(
    Eigen::Vector3d const& closestA,
    Eigen::Vector3d const& closestB,
    double radii,
    Eigen::Vector3d const& fallbackNormal) {
  PrimitiveDistance result;
  result.closestA = closestA;
  result.closestB = closestB;
  Eigen::Vector3d const separation = closestA - closestB;
  double const length = separation.norm();
  result.distance = length - radii;
  if (length >= kDegenerateSeparation) {
    result.normal = separation / length;
  } else {
    result.degenerate = true;
    double const fallbackLength = fallbackNormal.norm();
    result.normal = fallbackLength > 0.0 && std::isfinite(fallbackLength)
        ? Eigen::Vector3d(fallbackNormal / fallbackLength)
        : Eigen::Vector3d::UnitX();
  }
  return result;
}

} // namespace

std::optional<CollisionGeometry> ParseCollisionGeometry(std::string_view json, std::string& error) {
  try {
    return ReadGeometry(Json::parse(json));
  } catch (SpecError const& exception) {
    error = std::string("collision geometry: ") + exception.what();
  } catch (Json::exception const& exception) {
    error = std::string("collision geometry is not valid JSON: ") + exception.what();
  }
  return std::nullopt;
}

std::string SerializeCollisionGeometry(CollisionGeometry const& geometry) {
  Json bodies = Json::array();
  for (CollisionBody const& body : geometry.bodies) {
    Json entry = {{"name", body.name}, {"frame", body.frame}};
    if (body.shape == CollisionShape::Box) {
      Eigen::Quaterniond const& q = body.rotation;
      entry["type"] = "box";
      entry["center"] = Point(body.start);
      entry["half_extents"] = Point(body.halfExtents);
      entry["rotation"] = Json(std::vector<double>{q.x(), q.y(), q.z(), q.w()});
      bodies.push_back(std::move(entry));
      continue;
    }
    entry["radius"] = body.radius;
    if (body.start == body.end) {
      entry["type"] = "sphere";
      entry["center"] = Point(body.start);
    } else {
      entry["type"] = "capsule";
      entry["start"] = Point(body.start);
      entry["end"] = Point(body.end);
    }
    bodies.push_back(std::move(entry));
  }
  Json pairs = Json::array();
  for (CollisionPair const& pair : geometry.pairs) {
    pairs.push_back({{"first", pair.first}, {"second", pair.second}});
  }
  return Json{{"provenance", Json::object()}, {"bodies", bodies}, {"pairs", pairs}}.dump(2);
}

PrimitiveDistance SphereSphereDistance(
    SweptSphere const& a,
    SweptSphere const& b,
    Eigen::Vector3d const& fallbackNormal) {
  return Finish(a.start, b.start, a.radius + b.radius, fallbackNormal);
}

PrimitiveDistance SphereCapsuleDistance(
    SweptSphere const& sphere,
    SweptSphere const& capsule,
    Eigen::Vector3d const& fallbackNormal) {
  return Finish(
      sphere.start,
      ClosestOnSegment(capsule, sphere.start),
      sphere.radius + capsule.radius,
      fallbackNormal);
}

PrimitiveDistance CapsuleCapsuleDistance(
    SweptSphere const& a,
    SweptSphere const& b,
    Eigen::Vector3d const& fallbackNormal) {
  // Ericson 5.1.9: minimize |a.start + s d1 - (b.start + t d2)| over s, t in [0, 1].
  Eigen::Vector3d const d1 = a.end - a.start;
  Eigen::Vector3d const d2 = b.end - b.start;
  Eigen::Vector3d const r = a.start - b.start;
  double const lengthA = d1.squaredNorm();
  double const lengthB = d2.squaredNorm();
  double const f = d2.dot(r);
  double s = 0.0;
  double t = 0.0;
  if (lengthA <= kPointLength && lengthB <= kPointLength) {
    // Both are points.
  } else if (lengthA <= kPointLength) {
    t = std::clamp(f / lengthB, 0.0, 1.0);
  } else {
    double const c = d1.dot(r);
    if (lengthB <= kPointLength) {
      s = std::clamp(-c / lengthA, 0.0, 1.0);
    } else {
      double const cross = d1.dot(d2);
      double const denominator = lengthA * lengthB - cross * cross;
      // Parallel segments: every s gives a closest pair once t is clamped, so start from s = 0.
      if (denominator > 1e-12 * lengthA * lengthB) {
        s = std::clamp((cross * f - c * lengthB) / denominator, 0.0, 1.0);
      }
      t = (cross * s + f) / lengthB;
      if (t < 0.0) {
        t = 0.0;
        s = std::clamp(-c / lengthA, 0.0, 1.0);
      } else if (t > 1.0) {
        t = 1.0;
        s = std::clamp((cross - c) / lengthA, 0.0, 1.0);
      }
    }
  }
  return Finish(a.start + s * d1, b.start + t * d2, a.radius + b.radius, fallbackNormal);
}

PrimitiveDistance PrimitiveDistanceBetween(
    SweptSphere const& a,
    SweptSphere const& b,
    Eigen::Vector3d const& fallbackNormal) {
  bool const sphereA = (a.end - a.start).squaredNorm() <= kPointLength;
  bool const sphereB = (b.end - b.start).squaredNorm() <= kPointLength;
  if (sphereA && sphereB) {
    return SphereSphereDistance(a, b, fallbackNormal);
  }
  if (sphereA) {
    return SphereCapsuleDistance(a, b, fallbackNormal);
  }
  if (sphereB) {
    PrimitiveDistance swapped = SphereCapsuleDistance(b, a, -fallbackNormal);
    std::swap(swapped.closestA, swapped.closestB);
    swapped.normal = -swapped.normal;
    return swapped;
  }
  return CapsuleCapsuleDistance(a, b, fallbackNormal);
}

namespace {

/* The signed distance of point p (box frame) to the box with halfExtents: negative inside. */
double BoxSignedDistance(Eigen::Vector3d const& p, Eigen::Vector3d const& halfExtents) {
  Eigen::Vector3d const q = p.cwiseAbs() - halfExtents;
  return q.cwiseMax(0.0).norm() + std::min(q.maxCoeff(), 0.0);
}

} // namespace

double SphereBoxDistance(Eigen::Vector3d const& center, double radius, OrientedBox const& box) {
  // SweptSphereBoxDistance's arithmetic at t = 0 (a sphere has no search). Its closestA adds
  // 0 * 0 to start, which can change only the sign of a zero coordinate; no step below sees it.
  Eigen::Vector3d const& h = box.halfExtents;
  Eigen::Vector3d const closestA = box.rotation.transpose() * (center - box.center);
  Eigen::Vector3d const q = closestA.cwiseAbs() - h;
  Eigen::Vector3d const closestB = closestA.cwiseMax(-h).cwiseMin(h);
  Eigen::Vector3d const separation = closestA - closestB;
  double const length = separation.norm();
  if (q.maxCoeff() > 0.0 && length >= kDegenerateSeparation) {
    return length - radius;
  }
  return std::min(q.maxCoeff(), 0.0) - radius;
}

PrimitiveDistance SweptSphereBoxDistance(SweptSphere const& a, OrientedBox const& box) {
  Eigen::Vector3d const& h = box.halfExtents;
  Eigen::Vector3d const start = box.rotation.transpose() * (a.start - box.center);
  Eigen::Vector3d const direction = box.rotation.transpose() * (a.end - a.start);
  auto const along = [&](double t) { return BoxSignedDistance(start + t * direction, h); };
  // The signed distance of a convex set is convex, so it is convex along the segment and the
  // golden-section search finds its minimum.
  double t = 0.0;
  if (direction.squaredNorm() > kPointLength) {
    double const ratio = 0.5 * (std::sqrt(5.0) - 1.0);
    double low = 0.0;
    double high = 1.0;
    double left = high - ratio * (high - low);
    double right = low + ratio * (high - low);
    double atLeft = along(left);
    double atRight = along(right);
    for (int step = 0; step < kGoldenSteps; ++step) {
      if (atLeft <= atRight) {
        high = right;
        right = left;
        atRight = atLeft;
        left = high - ratio * (high - low);
        atLeft = along(left);
      } else {
        low = left;
        left = right;
        atLeft = atRight;
        right = low + ratio * (high - low);
        atRight = along(right);
      }
    }
    t = 0.5 * (low + high);
    // The search never evaluates the ends; a minimum there is exact only if checked.
    double atT = along(t);
    for (double const end : {0.0, 1.0}) {
      double const atEnd = along(end);
      if (atEnd < atT) {
        t = end;
        atT = atEnd;
      }
    }
  }
  Eigen::Vector3d const closestA = start + t * direction;
  Eigen::Vector3d const q = closestA.cwiseAbs() - h;
  // The face nearest closestA, and its outward normal (box frame).
  Eigen::Index axis = 0;
  q.maxCoeff(&axis);
  Eigen::Vector3d faceNormal = Eigen::Vector3d::Zero();
  faceNormal[axis] = closestA[axis] < 0.0 ? -1.0 : 1.0;
  Eigen::Vector3d closestB = closestA.cwiseMax(-h).cwiseMin(h);
  Eigen::Vector3d normal = faceNormal;
  double distance = 0.0;
  Eigen::Vector3d const separation = closestA - closestB;
  double const length = separation.norm();
  if (q.maxCoeff() > 0.0 && length >= kDegenerateSeparation) {
    normal = separation / length;
    distance = length - a.radius;
  } else {
    closestB[axis] = faceNormal[axis] * h[axis];
    distance = std::min(q.maxCoeff(), 0.0) - a.radius;
  }
  PrimitiveDistance result;
  result.distance = distance;
  result.closestA = box.center + box.rotation * closestA;
  result.closestB = box.center + box.rotation * closestB;
  result.normal = box.rotation * normal;
  return result;
}

} // namespace superdex::control
