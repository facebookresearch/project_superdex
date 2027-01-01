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

#include "mochi_active_collisions.h"
#include "mochi_common_components.h"
#include "mochi_contact_pair_params.h"
#include "mochi_discretization_components.h"
#include "mochi_ecs.h"
#include "mochi_query.h"
#include "mochi_shape.h"
#include "mochi_simulation.h"
#include "mochi_snle.h"

#include <mochi_core/contact/contact_correspondence.h>
#include <mochi_core/contact/contact_partition.h>
#include <mochi_core/contact/contact_utils.h>
#include <mochi_core/element_operations/element_assembler.h>
#include <mochi_core/geometry/aabb.h>
#include <mochi_core/geometry/base_map.h>
#include <mochi_core/geometry/geometry_utils.h>
#include <mochi_core/geometry/sphere_tree.h>
#include <mochi_core/integration/integration_utils.h>
#include <mochi_core/linear_algebra/any_matrix.h>
#include <mochi_core/linear_algebra/sparse_matrix.h>
#include <mochi_core/utils/basic_utils.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/graph.h>
#include <mochi_core/utils/interval.h>
#include <mochi_core/utils/reflection.h>
#include <mochi_core/utils/task_scheduler.h>
#include <mochi_core/utils/vmatrix.h>
#include <mochi_physics/mochi_physics.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace mochi {

// Forwards
struct CArticulatedAsyncContactLinkResidual;
struct CGroupMemberInfo;
struct CIslandContactSnle;
struct CIslandDescendants;
struct CIslandDofInfo;
struct CIslandMemberInfo;
struct CQueryContactSamples;
struct CQuerySdfSurface;
struct CStaticPrescribedMotion;

/**************************************************************************
  ECS Collider Components
*/

/** @brief Contains information on the collider of an actor. */
struct CColliderInfo final : NoCopy {
  ColliderType type = ColliderType::None;
};

/** @brief A box collider component implemented using an Obb shape. */
struct CBoxCollider final : BoxCollider, NoCopy {};

/** @brief A sphere collider component implemented using a Sphere shape. */
struct CSphereCollider final : SphereCollider, NoCopy {};

/** @brief A mesh collider component implemented using a TriangularMesh. */
struct CMeshCollider final : MeshCollider, NoCopy {
  CMeshCollider(std::shared_ptr<TriangularMesh const> const& meshIn) : MeshCollider(meshIn) {}
};

/** @brief A collider component implemented using an infinite plane. */
struct CPlaneCollider final : PlaneCollider, NoCopy {};

/** @brief A collider defined by a signed distance field. */
struct CSdfCollider final : SdfCollider, NoCopy {};

/** @brief Component for point-cloud collider properties. */
struct CPointCloudColliderParams final : PointCloudColliderParams, NoCopy {
  /// @brief Dimension of the collider-side integral (2 for shell, 1 for rods). Set during actor
  /// initialization.
  int integralDim = 0;
};

/**
 * @brief Any actor with async contact can use this component. The semaphore will be incremented at
 * the start of assembly. It will be decremented (marked "done") once async contact is up-to-date
 * for that actor.
 */
struct CActorAsyncContactSemaphore final : NoCopy {
  std::unique_ptr<TaskSemaphore> asyncContactUpToDate = std::make_unique<TaskSemaphore>();
};

/**
 * @brief Pads an actor's conservative step bounds by `distance`, so that its conservative potential
 * colliders hold every collider within that distance of it at the end of the step (see
 * @ref QueryColliderDistances). This also merges the dynamic ones into its island.
 */
struct CConservativeStepBoundsPadding {
  real distance = 0_r;
};

/** @brief Indicates that a @ref GridSdf collider is being computed asynchronously. */
struct CSdfColliderPending final : SdfCollider, NoCopy {
  MOCHI_DECLARE_MOVE_ONLY(CSdfColliderPending);
  CSdfColliderPending() = default;

  // Get the resulting GridSdf:
  //    gridSdfShape->GetGridSdfSemaphore().Wait();
  //    auto sdf = gridSdfShape->GetGridSdf();
  std::shared_ptr<GridSdfShape const> gridSdfShape;
};

/**
 * @brief Mappings for an SDF collider. A mapping is current only while some actor's sync
 * conservative potential colliders hold the collider.
 */
template <TimeStep kStep>
struct CSdfMapping : std::unique_ptr<BaseMap>, NoCopy {};

/**
 * @brief Responses of the async contacts of a deformable actor at TimeStep::Current (see
 * @ref CActiveCollisions) in the last assembly that evaluated them, and their index by contact
 * element. Each async contact assembly evaluates them (see @ref deformable::EvaluateAsyncContacts)
 * before its contact element op integrates the responses of each element batch (see
 * @ref deformable::MakeBatchedAsyncContactOp).
 *
 * @note A contact element is an element of the contact integration discretization, e.g., a
 * boundary triangle for soft actors, a surface triangle for shell actors, or a centerline segment
 * for rods using centerline contact. For soft actors, this discretization is not the same as the
 * volume discretization. Contact sample s is quadrature point s % numQuads of contact element
 * s / numQuads.
 */
struct CDeformableAsyncContactResponses : NoCopy {
  // Consecutive contact points of a collision at the same contact element.
  struct ContactRange {
    int collision = 0; // Index of the collision in the active collisions
    Interval<int> points; // Indices of the points in the collision's ContactDetectionResult
  };

  // Responses of the contacts of a collision, by point, in the colliding actor's local frame (see
  // TransformContactForceToCollidingLocal). A collision without contacts keeps those of its last
  // evaluation, which no contact range refers to.
  struct CollisionResponses {
    ecs::Entity colliderEntity = {};

    // Requested energy, force and force derivative.
    CollisionResponseResult response = {};

    // Non-potential energy and force, if the collision reports them (see
    // ReportsContactNonPotentialTerms and HasNonPotentialTerms), else empty.
    CollisionResponseResult nonPotential = {};
  };

  // Rebuilds the index from the contacts of collisions, for numContactElements contact elements of
  // numQuads quadrature points. The contact ranges of each element are ordered by collision, then
  // point, so that the sums over the contacts of a quadrature point are deterministic.
  void BuildIndex(Span<ActiveCollision const> collisions, int numContactElements, int numQuads);

  // Matches the responses to collisions, sorted by collider (see CActiveCollisions): keeps those of
  // the colliders still in collisions, frees the others, and adds empty responses for the new
  // colliders.
  void MatchResponses(Span<ActiveCollision const> collisions);

  // Whether the responses are matched to collisions (see MatchResponses).
  [[nodiscard]] bool IsMatchedTo(Span<ActiveCollision const> collisions) const;

  // Whether the index has no contacts. The responses may still have entries, for the collisions
  // without contacts.
  [[nodiscard]] bool Empty() const {
    return _activeElements.empty();
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Span<ContactRange const> GetContactRanges(int element) const {
    return MakeConstSpan(_ranges).subspan(
        _rangeEnd[element] - _numRanges[element], _numRanges[element]);
  }

  /**
   * @brief Returns the active elements, the contact elements with at least one contact, in order of
   * first contact, to restrict the assembly to them.
   *
   * @warning An empty @ref AssemblyActiveSubset is interpreted by the assembler as "assemble all
   * elements", not "assemble none". Callers must check @ref Empty() first.
   */
  [[nodiscard]] AssemblyActiveSubset ViewActiveElementSubset() const {
    MOCHI_ASSERT(
        !Empty(),
        "Cannot view an empty active element subset: empty AssemblyActiveSubset means all elements.");
    return {MakeConstSpan(_activeElements), MakeConstSpan(_isActiveElement)};
  }

  // Responses of the contacts in the index (see GetContactRanges), by collision. Like a collider's
  // contact detection result, its responses keep their capacity while it is in the active
  // collisions (see MatchResponses).
  DynamicArray<CollisionResponses> responses;

  // Whether some non-potential response is nonzero.
  bool hasNonzeroNonPotential = false;

 private:
  // The contact ranges of contact element e are the _numRanges[e] ranges of _ranges that end at
  // _rangeEnd[e], both zero for the elements without contacts.
  DynamicArray<int> _numRanges;
  DynamicArray<int> _rangeEnd;
  DynamicArray<ContactRange> _ranges;

  DynamicArray<int> _activeElements;
  DynamicArray<bool> _isActiveElement;

  // Scratch of BuildIndex: the contact ranges in collision, then point order, with their elements.
  struct ElementContactRange {
    int element = 0;
    ContactRange range;
  };
  DynamicArray<ElementContactRange> _elementRanges;
};

using ContactDiscretizationReg =
    ecs::PartialRegistry<CFemSurfaceDiscretization const, CFemSegmentDiscretization const>;

// Calls visit with the discretization whose quadrature points are the deformable's contact samples.
// There is exactly one, and contact skins use the surface, even on rods.
template <typename Fn>
decltype(auto) VisitContactDiscretization(ContactDiscretizationReg reg, ecs::Entity e, Fn&& visit) {
  MOCHI_ASSERT_VERBOSE(
      reg.all_of<CFemSurfaceDiscretization>(e) != reg.all_of<CFemSegmentDiscretization>(e),
      "Expected exactly one contact discretization.");

  if (auto const* surface = reg.try_get<CFemSurfaceDiscretization const>(e)) {
    return visit(*surface);
  } else {
    return visit(reg.get<CFemSegmentDiscretization const>(e));
  }
}

// Reference geometry of the actor's contact samples, shared by all time slices.
struct CCollidingGeometry final : CollidingGeometry, NoCopy {};

// Quadrature weights of the contact samples in sample order: the area, or the length on rod
// centerlines, that each sample integrates. Independent of the pose and time slice. Read them
// through GetContactSampleWeights, which selects the face-scaled weights of actors with active
// faces. Subsampled rigid actors, whose active faces never change, don't have this component.
class CContactQuadratureWeights : public NoCopy {
 public:
  template <typename DiscretizationT>
  explicit CContactQuadratureWeights(DiscretizationT const& discretization)
      : _ownedWeights(ComputeQuadratureWeights(discretization)) {}

  // Views the weights of a rigid actor's shape, which the actor's CShape keeps alive.
  explicit CContactQuadratureWeights(RigidContactSamples const& shapeSamples)
      : _shapeWeights(shapeSamples.weights) {}

  [[nodiscard]] Span<real const> View() const {
    return _shapeWeights.empty() ? MakeConstSpan(_ownedWeights) : _shapeWeights;
  }

 private:
  DynamicArray<real> _ownedWeights;
  Span<real const> _shapeWeights; // Empty if the actor owns its weights
};

// Integration weights of the contact samples, in sample order. For actors with active faces, these
// are the quadrature weights scaled by the face weights, and only the active samples' are valid.
[[nodiscard]] inline Span<real const> GetContactSampleWeights(
    ecs::PartialRegistry<CActiveBoundaryFaces const, CContactQuadratureWeights const> reg,
    ecs::Entity e) {
  if (auto const* active = reg.try_get<CActiveBoundaryFaces const>(e)) {
    return active->ViewSampleWeights();
  }
  return reg.get<CContactQuadratureWeights const>(e).View();
}

/// @brief Potential contact points of an actor in local space.
struct ContactSamples : public NoCopy {
 private:
  std::vector<Real3> _deformablePositions; // Viewed by positions

 public:
  // Samples of a deformable actor, which owns their positions.
  ContactSamples(int numSamples)
      : _deformablePositions(numSamples), positions(_deformablePositions) {}

  // Views the samples of a rigid actor's shape, which the actor's CShape keeps alive.
  ContactSamples(RigidContactSamples const& shapeSamples)
      : positions(shapeSamples.positions), normals(shapeSamples.normals) {}

  // Positions of a deformable actor's samples, to update them.
  [[nodiscard]] Span<Real3> GetDeformablePositions() {
    return _deformablePositions;
  }

  /// @brief Physical position of each sample point
  Span<Real3 const> positions;

  // Rigid actors have precomputed contact sample normals because they never change. Soft actors
  // don't because computing all the normals would be expensive. Instead, soft actors compute the
  // normals on-demand after determining which points are actually in contact.
  Span<Real3 const> normals;

  /// @brief Physical positions and indices of the sample points on active boundary faces,
  /// satisfying activePositions[i] = positions[activeIndices[i]]. The last update populates them if
  /// the actor has a CActiveBoundaryFaces component, and empties them otherwise.
  std::vector<Real3> activePositions;
  std::vector<int> activeIndices;

  /// @brief Optional BSH tree to accelerate collision detection by culling only sample points that
  /// are potentially in contact. Subsampled rigid actors have their own, of the active samples.
  std::shared_ptr<SphereOctTree const> bsh;
};

// Columns of the contact Jacobians on each element of a contact skin: one per actor DoF that the
// skinning Jacobian rows of the element's nodes act on, in increasing order.
struct ContactSkinElementColumns {
  static constexpr int kNodesPerElement = 3;

  // CSR over elements: actor-local DoFs, one per column.
  DynamicArray<int> elementDofOffsets;
  DynamicArray<int> elementDofIndices;
  // CSR over (element, node) pairs: column of each entry of the node's skinning Jacobian row.
  DynamicArray<int> nodeEntryColumnOffsets;
  DynamicArray<int> nodeEntryColumns;

  [[nodiscard]] int NumElements() const {
    MOCHI_ASSERT_VERBOSE(!elementDofOffsets.empty(), "Element DoF offsets are not initialized.");
    return isize(elementDofOffsets) - 1;
  }

  [[nodiscard]] Span<int const> ElementDofIndices(int elementIndex) const {
    MOCHI_ASSERT_VERBOSE(elementIndex >= 0 && elementIndex < NumElements());
    int const begin = elementDofOffsets[elementIndex];
    int const end = elementDofOffsets[elementIndex + 1];
    MOCHI_ASSERT_VERBOSE(begin >= 0 && begin <= end && end <= isize(elementDofIndices));
    return {elementDofIndices.data() + begin, static_cast<size_t>(end - begin)};
  }

  [[nodiscard]] Span<int const> NodeEntryColumns(int elementIndex, int node) const {
    MOCHI_ASSERT_VERBOSE(elementIndex >= 0 && elementIndex < NumElements());
    MOCHI_ASSERT_VERBOSE(node >= 0 && node < kNodesPerElement);
    int const elementNode = elementIndex * kNodesPerElement + node;
    MOCHI_ASSERT_VERBOSE(elementNode + 1 < isize(nodeEntryColumnOffsets));
    int const begin = nodeEntryColumnOffsets[elementNode];
    int const end = nodeEntryColumnOffsets[elementNode + 1];
    MOCHI_ASSERT_VERBOSE(begin >= 0 && begin <= end && end <= isize(nodeEntryColumns));
    return {nodeEntryColumns.data() + begin, static_cast<size_t>(end - begin)};
  }
};

// Sparse Jacobian from embedded contact-skin nodes to actor DoFs (one row per skin node of Real3
// entries, in any order; entries for the same DoF add up), plus the contact Jacobian columns of the
// skin's elements. Rebuild the columns whenever the surface connectivity or the Jacobian's sparsity
// changes; value-only updates keep them valid.
//
// Note: only used by rods with a contact skin. Linear contact skins use
// CLinearContactSkinElementMap instead.
struct CContactSkinningData : public NoCopy {
  SparseMatrix<Real3> jacobian;
  ContactSkinElementColumns elementColumns;
};

// Constant map from each three-node contact-skin triangle to actor-local physics nodes. Row e of
// weights lists element e's physics nodes (sorted), each with its weight in the element's nodes.
struct CLinearContactSkinElementMap : public NoCopy {
  int samplesPerElement = 0;
  SparseMatrix<Real3> weights;

  // Index of each element's set of physics nodes among the distinct sets. A contact skin finer than
  // its physics mesh has many elements per set, e.g. all those embedded in one tetrahedron.
  DynamicArray<int> nodeSetIndices;
  int numNodeSets = 0;
  int maxPhysicsNodes = 0; // Largest number of physics nodes of any element

  [[nodiscard]] int NumElements() const {
    return weights.Rows();
  }

  [[nodiscard]] Span<int const> PhysicsNodeIndices(int elementIndex) const {
    return weights.Indices(elementIndex);
  }

  [[nodiscard]] Span<Real3 const> SkinNodeWeights(int elementIndex) const {
    return weights.Values(elementIndex);
  }

  [[nodiscard]] double AverageDofsPerElement() const {
    return static_cast<double>(kSpaceDim3) * weights.NumNonZeros() / NumElements();
  }
};

// Cached contact-skin node positions, pre-allocated during actor creation.
struct CDeformedContactSkinNodes : public NoCopy {
  DynamicArray<real> referencePositions;
  DynamicArray<real> positions;
};

/**
 * @brief Component that contains a vector of potential contact points of an actor in local space,
 * templatized according to TimeStep.
 *
 * @note Actors whose sample points are fixed (i.e. rigid actors) use
 * CContactSamples<TimeStep::Current> for all time slices. Actors with a deforming surface need
 * CContactSamples<TimeStep::Current> and CContactSamples<TimeStep::StageStart>. The latter holds
 * stage-start positions: each contact found at the current time is also evaluated at its
 * stage-start position, and ExperimentalEvalParams.explicitNormals = true detects contacts at stage
 * start too. Both hold collision detection's last evaluation, not the actor's state: during the
 * solve, an actor updates neither unless it has conservative potential colliders or is one.
 */
template <TimeStep kStep>
struct CContactSamples : public ContactSamples {};

// Displacement of a colliding actor's samples since stage start, in the space of a rigid collider:
// A p - A0 p0 = (A - A0) p0 + R (p - p0), with A = [R t]. A - A0 is formed in double, so the
// displacement is exactly zero for a stationary pair.
class StageDisplacement {
 public:
  // Inline, so that loops over contacts keep the matrices in registers.
  MOCHI_FORCE_INLINE StageDisplacement(
      PreciseTransformRT const& worldFromColliding,
      PreciseTransformRT const& worldFromCollidingStageStart,
      PreciseTransformRT const& worldFromCollider,
      PreciseTransformRT const& worldFromColliderStageStart,
      Span<Real3 const> samples,
      Span<Real3 const> samplesStageStart)
      : _samples(samples),
        _samplesStageStart(samplesStageStart),
        _samplesMove(samples.data() != samplesStageStart.data()) {
    auto const matT = ComputeColliderFromCollidingMatT(worldFromColliding, worldFromCollider);
    auto const matStageStartT =
        ComputeColliderFromCollidingMatT(worldFromCollidingStageStart, worldFromColliderStageStart);
    _colliderFromCollidingRotT[0] = StaticCast<Vec4r>(matT[0]);
    _colliderFromCollidingRotT[1] = StaticCast<Vec4r>(matT[1]);
    _colliderFromCollidingRotT[2] = StaticCast<Vec4r>(matT[2]);
    _deltaMatT = StaticCast<VMatrix4x4r>(matT - matStageStartT);
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Real3 operator()(int sampleIdx) const {
    Real3 const& sampleStageStart = _samplesStageStart[sampleIdx];
    Vec4r displacement = DotVecMat4x4(ToSimd(sampleStageStart, 1_r), _deltaMatT);
    if (_samplesMove) {
      displacement +=
          DotVecMat3x3(ToSimd(_samples[sampleIdx] - sampleStageStart), _colliderFromCollidingRotT);
    }
    return ToReal3(displacement);
  }

 private:
  // Transposed matrix of the transform between two poses, in double. Equal poses give bit-identical
  // matrices.
  [[nodiscard]] static VMatrix4x4d ComputeColliderFromCollidingMatT(
      PreciseTransformRT const& worldFromColliding,
      PreciseTransformRT const& worldFromCollider);

  Span<Real3 const> _samples;
  Span<Real3 const> _samplesStageStart;
  bool _samplesMove; // Rigid colliding actors share one sample array between time slices.
  VMatrix3x3r _colliderFromCollidingRotT;
  VMatrix4x4r _deltaMatT;
};

/** @brief All partitions of the contact points of an actor. */
struct CContactPartitions : public NoCopy {
  CContactPartitions(std::vector<ContactPartition>&& partitions)
      : _partitions(std::move(partitions)) {
    int numSamples = 0;
    for (int p = 0; p < isize(_partitions); ++p) {
      numSamples += isize(_partitions[p].GetIndices());
    }
    _sampleIdxToPartitionIdx.resize(numSamples, -1);
    for (int p = 0; p < isize(_partitions); ++p) {
      for (int sampleIdx : _partitions[p].GetIndices()) {
        MOCHI_ASSERT_VERBOSE(_sampleIdxToPartitionIdx[sampleIdx] == -1, "Not a partition.");
        _sampleIdxToPartitionIdx[sampleIdx] = p;
      }
    }
#if MOCHI_ASSERT_VERBOSE_ENABLED
    for (int sampleIdx : _sampleIdxToPartitionIdx) {
      MOCHI_ASSERT_VERBOSE(sampleIdx >= 0, "Not a partition.");
    }
#endif // MOCHI_ASSERT_VERBOSE_ENABLED
  }

  int SampleIdxToPartitionIdx(int sampleIdx) const {
    return _sampleIdxToPartitionIdx[sampleIdx];
  }

  auto const& operator[](int p) const {
    MOCHI_ASSERT_VERBOSE(p >= 0 && p < isize(_partitions), "Index out of range.");
    return _partitions[p];
  }

  auto size() const {
    return _partitions.size();
  }

 private:
  std::vector<ContactPartition> _partitions;
  DynamicArray<int> _sampleIdxToPartitionIdx;
};

/**
 * @brief Components for finding correspondences between two ContactDetectionResult at different
 * time slices.
 *
 * @note The purpose of the components is to avoid dynamic memory allocation, but their data is
 * volatile during the problem assembly. In the function AddStageStartCollisionDetection(), the
 * colliding actor uses the component every time it needs to check correspondence between current
 * and stage-start contacts for a particular collider. There are two components, for sync and async
 * contact, to avoid race conditions because they run in parallel. Parallelization across colliders
 * is not possible, because it would turn into race conditions.
 */
template <bool kIsSync>
class CContactCorrespondence : public ContactCorrespondence {
 public:
  using ContactCorrespondence::ContactCorrespondence;
};

/*
  For each contact pair, collection of data needed for contact assembly using contact Jacobians,
  either from the colliding or collider perspective. In sync contact, all actors (both colliding and
  collider) need JacData. In async contact, only some colliding actors need JacData. To reduce
  memory allocation and deallocation of the contact Jacobians, the JacData of a pair of actors in
  contact is recycled across assemblies until the actors are no longer in contact.
  - Contact Jacobians of the contact pair for the owning entity. They are used for assembly of
  implicit (sync) contact for all actors, and for async contact for some actors (i.e., articulated
  bodies with a skinned surface). The size of the array is defined by the number of different state
  slices (typically the number of different actors) that may define a contact point.
  - A scratch Jacobian, recycled with the contact Jacobians, with which differentiable maps exchange
  buffers.
  - A pointer to the result of the contact detection query. Null while the Jacobian awaits
  re-registration; Jacobians that remain null after registration are no longer in contact.
  - The other entity in the contact pair (not the owner).
  - The ID of the colliding actor's contact sample partition.
  - A flag indicating sync (true) or async (false) contact.
  - A flag indicating if the pair is assembled from contact sums.
*/
struct JacData {
 private:
  // The slice count is established by the owning actor on first use and remains fixed for the
  // lifetime of this JacData.
  DynamicArray<ContactJac> _jacs;
  ContactJac _jacScratch;

 public:
  // Members are ordered by decreasing alignment to minimize padding.
  ContactDetectionResult* query = nullptr;
  ecs::Entity otherEntity = {}; // The other entity in the contact pair (not the owner).
  int collidingPartitionId = 0; // ID of the colliding actor's contact sample partition.
  bool isSync = false;
  // True if the pair is assembled from contact sums. If true, the Jacobians hold only the DoFs and
  // JacAux (see DMapRigidStructure); their blocks are not written, so Jac(i) must not be read.
  bool useContactSums = false;

  JacData(
      bool isSyncIn,
      ContactDetectionResult* queryIn,
      bool useContactSumsIn,
      ecs::Entity otherEntityIn,
      int collidingPartitionIdIn)
      : query(queryIn),
        otherEntity(otherEntityIn),
        collidingPartitionId(collidingPartitionIdIn),
        isSync(isSyncIn),
        useContactSums(useContactSumsIn) {}

  MOCHI_DECLARE_MOVE_ONLY(JacData); // Avoid copies for performance reasons.

  Span<ContactJac> PrepareJacs(int numJacs) {
    MOCHI_ASSERT_VERBOSE(numJacs > 0, "Number of contact Jacobians must be positive.");
    MOCHI_ASSERT_VERBOSE(
        _jacs.empty() || isize(_jacs) == numJacs,
        "The number of contact Jacobian slices for a contact partition cannot change.");
    if (_jacs.empty()) {
      _jacs.resize(numJacs);
    }
    return _jacs;
  }

  [[nodiscard]] Span<ContactJac const> GetJacs() const {
    return _jacs;
  }

  // Scratch for DMap::GetJac(). Its contents are meaningless, but its buffers are part of the
  // recycled storage of the contact Jacobians.
  ContactJac& JacScratch() {
    return _jacScratch;
  }

  template <class FnT>
  void ForEachActiveJac(FnT const& fn) const {
    for (auto const& jac : _jacs) {
      if (jac.nContacts > 0) {
        fn(jac);
      }
    }
  }

  template <class ContainerT>
  void GetActiveJacs(ContainerT& outJacs) const {
    ForEachActiveJac([&](ContactJac const& jac) { outJacs.push_back(&jac); });
  }

  [[nodiscard]] bool HasSolverDoFs() const {
    return std::ranges::any_of(
        _jacs, [](ContactJac const& jac) { return jac.nContacts > 0 && jac.nDoFsState > 0; });
  }

  // Signal that the pair may no longer be in contact, before its contact Jacobian is registered and
  // set up again. Setup writes only the slices that receive contacts, so all recycled slices are
  // deactivated here, keeping their capacity.
  void Invalidate() {
    query = nullptr;
    for (auto& jac : _jacs) {
      jac.Resize(false, false, 0, 0);
    }
  }

  // Prepare a single slice with zero columns that preserves the contact count. Sync sparsity
  // construction needs a colliding Jacobian to pair with the collider Jacobian; the slice identity
  // is irrelevant because it contains no DoFs.
  void SetZeroDofJacobian() {
    MOCHI_ASSERT_VERBOSE(query != nullptr, "Missing contact query");
    auto& jac = PrepareJacs(1).front();
    jac.Resize(true, false, 0, isize(query->sampleIndices));
    jac.CompressIndices();
  }
};

enum class CollRole { Colliding = 0, Collider = 1 };

/**
 * @brief Component storing a vector of @ref JacData, templatized according to the collision role
 * (colliding or collider).
 */
template <CollRole kRole>
struct CCollJacs : public std::vector<JacData>, NoCopy {};

inline void ValidateContactParams(ContactParams const& params, Error& error) {
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.penaltyCoefficient) && params.penaltyCoefficient > 0_r,
      error,
      "Contact penalty coefficient (penaltyCoefficient) must be finite and positive.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.penaltySmoothingHalfDistance) && params.penaltySmoothingHalfDistance >= 0_r,
      error,
      "Contact penalty smoothing half-distance (penaltySmoothingHalfDistance) must be finite and not "
      "negative.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.penaltyThresholdDefault),
      error,
      "Contact penalty threshold (penaltyThresholdDefault) must be finite.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.penaltyThresholdExtraPadding) && params.penaltyThresholdExtraPadding >= 0_r,
      error,
      "Penalty threshold extra padding (penaltyThresholdExtraPadding) must be finite and not "
      "negative.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.collidingPenaltyThresholdPadding) &&
          params.collidingPenaltyThresholdPadding >= 0_r,
      error,
      "Colliding penalty threshold padding (collidingPenaltyThresholdPadding) must be finite and "
      "not negative.");
  MOCHI_ERROR_IF_NOT(
      params.maxAlignmentNormals >= -1_r && params.maxAlignmentNormals <= 1_r,
      error,
      "Maximum normal alignment (maxAlignmentNormals) must be in [-1, 1].");
  MOCHI_ERROR_IF_NOT(
      params.alignmentSmoothingFraction >= 0_r && params.alignmentSmoothingFraction <= 1_r,
      error,
      "Normal alignment smoothing fraction (alignmentSmoothingFraction) must be in [0, 1].");
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.coulombFrictionCoefficient) && params.coulombFrictionCoefficient >= 0_r,
      error,
      "Coulomb friction coefficient (coulombFrictionCoefficient) must be finite and not negative.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.viscousFrictionCoefficient) && params.viscousFrictionCoefficient >= 0_r,
      error,
      "Viscous friction coefficient (viscousFrictionCoefficient) must be finite and not negative.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.frictionFalloffVel) && params.frictionFalloffVel >= 0_r,
      error,
      "Friction falloff velocity (frictionFalloffVel) must be finite and not negative.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.preslidingDisplacement) && params.preslidingDisplacement > 0_r,
      error,
      "Friction presliding displacement (preslidingDisplacement) must be finite and "
      "positive.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.normalViscousDampingCoefficient) &&
          params.normalViscousDampingCoefficient >= 0_r,
      error,
      "Normal viscous damping coefficient (normalViscousDampingCoefficient) must be finite and not "
      "negative.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.distanceErrorBound),
      error,
      "Contact distance error bound (distanceErrorBound) must be finite.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.objScale) && params.objScale > 0_r,
      error,
      "Contact object scale (objScale) must be finite and strictly positive.");
  MOCHI_ERROR_IF_NOT(
      IsFinite(params.collidingPenaltyLengthScale) && params.collidingPenaltyLengthScale > 0_r,
      error,
      "Colliding penalty length scale (collidingPenaltyLengthScale) must be finite and positive.");
}

// Registry access of contact assembly, extended with the given access.
template <typename... ExtraAccessT>
using ContactAssemblyRegWith = ecs::PartialRegistry<
    CActiveBoundaryFaces const,
    CContactQuadratureWeights const,
    CContactPairParamsOverrideTable const,
    CContactParams const,
    CPointCloudColliderParams const,
    CColliderInfo const,
    CSdfMapping<TimeStep::Current> const,
    CFemSurfaceDiscretization const,
    TagStaticActor const,
    TagRigidActor const,
    TagShellActor const,
    TagUseDeformableContactSkin const,
    TagRodActor const,
    CRootTransform const,
    CStaticPrescribedMotion const,
    CRigidState<TimeStep::Current> const,
    CRigidState<TimeStep::StageStart> const,
    CRigidBodyInertia const,
    ExtraAccessT...>;

using ContactAssemblyReg = ContactAssemblyRegWith<>;

// Transform a collider-local contact force into the colliding actor's local frame.
[[nodiscard]] MOCHI_FORCE_INLINE Real3 TransformContactForceToCollidingLocal(
    VMatrix3x3r const& colliderFromCollidingRotation,
    Real3 const& force) {
  return ToReal3(DotVecMat3x3(ToSimd(force), colliderFromCollidingRotation));
}

// Transform a collider-local contact force derivative into the colliding actor's local frame.
[[nodiscard]] MOCHI_FORCE_INLINE VMatrix3x3r TransformContactDForceToCollidingLocal(
    VMatrix3x3r const& colliderFromCollidingRotation,
    VMatrix3x3r const& dforce) {
  return Dot3x3(
      Transpose3x3(colliderFromCollidingRotation), Dot3x3(dforce, colliderFromCollidingRotation));
}

[[nodiscard]] inline int CollidingIntegralDim(
    ContactAssemblyReg const& reg,
    ecs::Entity colliding) {
  // Rod actors with a contact skin integrate over a 2D surface. Rod actors using centerline
  // contact lump contact traction on the centerline, taking a 1D line integral. All other actor
  // types currently integrate contact on 2D surfaces.
  if (reg.all_of<TagRodActor>(colliding)) {
    return reg.all_of<TagUseDeformableContactSkin>(colliding) ? 2 : 1;
  }
  return 2;
  // NOTE: Contact with point masses would return 0 here, but it's not supported.
}

/**
 * @brief Returns the dimension of the collider-side integral for a given collider entity.
 *
 * Point-cloud colliders store their integral dimension in @ref CPointCloudColliderParams.
 * All other actor types evaluate the collider SDF at points without any collider-side
 * integration, so the dimension is 0.
 */
[[nodiscard]] inline int ColliderIntegralDim(ContactAssemblyReg const& reg, ecs::Entity collider) {
  auto const* pcParams = reg.try_get<CPointCloudColliderParams const>(collider);
  int const dim = pcParams ? pcParams->integralDim : 0;
  return dim;
}

/**
 * @brief Returns the collider-side penalty length scale for a given collider entity.
 *
 * Point-cloud colliders use their contact radius as the length scale.
 * All other collider types return 0, which has no effect when the collider integral dimension
 * is also 0.
 */
[[nodiscard]] inline real ColliderPenaltyLengthScale(
    ContactAssemblyReg const& reg,
    ecs::Entity collider) {
  auto const* pcParams = reg.try_get<CPointCloudColliderParams const>(collider);
  return pcParams ? pcParams->radius : 0_r;
}

/**
 * @brief Returns the colliding actor's @ref ContactParams::collidingPenaltyThresholdPadding if the
 * collider applies it, and 0 otherwise.
 *
 * Point-cloud and mapped SDF colliders ignore it.
 */
[[nodiscard]] inline real
GetCollidingPadding(ContactAssemblyReg const& reg, ecs::Entity colliding, ecs::Entity collider) {
  real const padding = reg.get<CContactParams const>(colliding).collidingPenaltyThresholdPadding;
  if (padding == 0_r) {
    return 0_r;
  }
  bool const ignoresPadding =
      reg.get<CColliderInfo const>(collider).type == ColliderType::PointCloud ||
      reg.all_of<CSdfMapping<TimeStep::Current>>(collider);
  return ignoresPadding ? 0_r : padding;
}

// Combines only the Coulomb friction, viscous friction and normal viscous damping coefficients of a
// pair (see CombineContactParams), which decide whether it has friction or damping. The other
// parameters, including those of the alignment gate, are the collider's, with the pair's override.
[[nodiscard]] inline ContactParams CombineDissipationCoefficients(
    ContactParams const& collidingParams,
    ContactParams const& colliderParams,
    ContactPairParamsOverride const* paramsOverride) {
  ContactParams pairParams = colliderParams;
  if (paramsOverride != nullptr) {
    pairParams = ApplyContactPairParamsOverride(pairParams, *paramsOverride);
  }

  // Friction coefficients: Use the geometric mean of the colliding and collider actors.
  if (paramsOverride == nullptr || !paramsOverride->coulombFrictionCoefficient) {
    pairParams.coulombFrictionCoefficient = Sqrt(
        collidingParams.coulombFrictionCoefficient * colliderParams.coulombFrictionCoefficient);
  }
  if (paramsOverride == nullptr || !paramsOverride->viscousFrictionCoefficient) {
    pairParams.viscousFrictionCoefficient = Sqrt(
        collidingParams.viscousFrictionCoefficient * colliderParams.viscousFrictionCoefficient);
  }
  if (paramsOverride == nullptr || !paramsOverride->normalViscousDampingCoefficient) {
    pairParams.normalViscousDampingCoefficient = Sqrt(
        collidingParams.normalViscousDampingCoefficient *
        colliderParams.normalViscousDampingCoefficient);
  }
  return pairParams;
}

// Elasto-plastic friction preference of a contact pair (see
// ContactParams::preferElastoPlasticFriction): the override's if it sets it, else whether both
// actors prefer it, even with a static collider.
[[nodiscard]] inline bool CombinePreferElastoPlasticFriction(
    ContactParams const& collidingParams,
    ContactParams const& colliderParams,
    ContactPairParamsOverride const* paramsOverride) {
  if (paramsOverride != nullptr && paramsOverride->preferElastoPlasticFriction) {
    return *paramsOverride->preferElastoPlasticFriction;
  }
  return collidingParams.preferElastoPlasticFriction && colliderParams.preferElastoPlasticFriction;
}

/**
 * @brief Combines contact parameters from two actors into a single set of contact parameters.
 *
 * This function implements the combination logic for friction coefficients, penalty coefficient,
 * friction falloff velocity and friction presliding displacement using geometric mean, and for the
 * elasto-plastic friction preference using logical and. Additional parameters can modify the
 * behavior for static colliders and rod actors.
 *
 * @param collidingParams Contact parameters from the colliding actor.
 * @param colliderParams Contact parameters from the collider actor.
 * @param paramsOverride Optional pair-specific parameter replacements.
 * @param isStaticCollider If true, use the colliding actor's penalty, falloff and presliding
 * values directly instead of taking the geometric mean.
 * @param collidingIntegralDim The dimension of the colliding-side contact integral (2 for surfaces,
 * 1 for rods).
 * @param colliderIntegralDim The dimension of the collider-side integral (stored in point-cloud
 * collider params, 0 for standard colliders with no collider-side integration).
 * @param colliderPenaltyLengthScale Length scale [m] for the collider-side dimensional correction.
 * For point-cloud colliders, this is the contact radius.
 * @param collidingPadding Colliding padding [m] added to the collider's penalty threshold, as
 * returned by @ref GetCollidingPadding.
 * @param logWarnings Whether to warn about incompatible friction coefficients.
 * @return Combined contact parameters for the pair.
 */
[[nodiscard]] inline ContactParams CombineContactParams(
    ContactParams const& collidingParams,
    ContactParams const& colliderParams,
    ContactPairParamsOverride const* paramsOverride,
    bool isStaticCollider,
    int collidingIntegralDim,
    int colliderIntegralDim,
    real colliderPenaltyLengthScale,
    real collidingPadding,
    bool logWarnings = true) {
  ContactParams pairParams =
      CombineDissipationCoefficients(collidingParams, colliderParams, paramsOverride);
  // Penalty coefficient, friction falloff velocity and friction presliding displacement: Use the
  // geometric mean if both actors are dynamic, and the colliding if the collider is static.
  if (paramsOverride == nullptr || !paramsOverride->penaltyCoefficient) {
    pairParams.penaltyCoefficient = isStaticCollider
        ? collidingParams.penaltyCoefficient
        : Sqrt(collidingParams.penaltyCoefficient * colliderParams.penaltyCoefficient);
  }
  if (paramsOverride == nullptr || !paramsOverride->frictionFalloffVel) {
    pairParams.frictionFalloffVel = isStaticCollider
        ? collidingParams.frictionFalloffVel
        : Sqrt(collidingParams.frictionFalloffVel * colliderParams.frictionFalloffVel);
  }
  if (paramsOverride == nullptr || !paramsOverride->preslidingDisplacement) {
    pairParams.preslidingDisplacement = isStaticCollider
        ? collidingParams.preslidingDisplacement
        : Sqrt(collidingParams.preslidingDisplacement * colliderParams.preslidingDisplacement);
  }
  pairParams.preferElastoPlasticFriction =
      CombinePreferElastoPlasticFriction(collidingParams, colliderParams, paramsOverride);

  bool const hasFrictionOverride = paramsOverride != nullptr &&
      (paramsOverride->coulombFrictionCoefficient || paramsOverride->viscousFrictionCoefficient);
  if (logWarnings && !hasFrictionOverride &&
      Max(collidingParams.coulombFrictionCoefficient, collidingParams.viscousFrictionCoefficient) >
          0_r &&
      Max(colliderParams.coulombFrictionCoefficient, colliderParams.viscousFrictionCoefficient) >
          0_r &&
      Max(pairParams.coulombFrictionCoefficient, pairParams.viscousFrictionCoefficient) == 0_r) {
    MOCHI_LOG_WARNING_ONCE(
        "Inconsistent friction coefficients between the contact pair. No friction will be applied.");
  }

  // If penalty tractions are integrated on some colliding manifold other than a 2D surface (e.g.,
  // lumping contact tractions on a thin rod's centerline), we need to correct the penalty factor
  // with a length scale raised to some power. Because quadrature occurs on the colliding body, the
  // colliding body determines the value of the integral's dimension and length scale used for
  // correction.
  real const collidingDimCorrection =
      Pow(collidingParams.collidingPenaltyLengthScale, 2 - collidingIntegralDim);
  pairParams.penaltyCoefficient *= collidingDimCorrection;

  // For point-cloud colliders, the penalty traction is integrated over the collider surface via
  // quadrature, requiring a dimensional correction analogous to the colliding-side correction
  // above. The collider body determines the value of the collider integral's dimension and length
  // scale used for correction.
  MOCHI_ASSERT_VERBOSE(
      colliderIntegralDim == 0 || colliderPenaltyLengthScale > 0_r,
      "Non-zero collider integral dimension requires a positive penalty length scale.");
  real const colliderDimCorrection = Pow(colliderPenaltyLengthScale, -colliderIntegralDim);
  pairParams.penaltyCoefficient *= colliderDimCorrection;

  // Must match the threshold used for collision detection (GetPairPenaltyThresholdDist), up to
  // rounding.
  pairParams.penaltyThresholdDefault += collidingPadding;

  // All other parameters are those of the collider.
  // TODO: Penalty distance threshold (except the colliding padding) and smoothing distance are
  // those of the collider. For static colliders, it may be beneficial to use those of the colliding
  // actor. That would require changes to (at least) the collision detection pipelines.

  return pairParams;
}

[[nodiscard]] inline ContactPairParamsOverride const* FindContactPairParamsOverride(
    ContactAssemblyReg const& reg,
    ecs::Entity colliding,
    ecs::Entity collider) {
  auto const& overrideTable = reg.ctx<CContactPairParamsOverrideTable const>();
  return overrideTable.Empty() ? nullptr : overrideTable.Find(colliding, collider);
}

inline ContactParams
GetContactPairParams(ContactAssemblyReg const& reg, ecs::Entity colliding, ecs::Entity collider) {
  MOCHI_ASSERT(
      reg.all_of<CContactParams>(colliding) && reg.all_of<CContactParams>(collider),
      "Colliding and collider actors must have contact params.");

  auto const& collidingParams = reg.get<CContactParams const>(colliding);
  auto const& colliderParams = reg.get<CContactParams const>(collider);
  bool const isStaticCollider = reg.all_of<TagStaticActor>(collider);
  int const collidingIntegralDim = CollidingIntegralDim(reg, colliding);
  int const colliderIntegralDim = ColliderIntegralDim(reg, collider);
  real const colliderPenaltyLengthScale = ColliderPenaltyLengthScale(reg, collider);
  return CombineContactParams(
      collidingParams,
      colliderParams,
      FindContactPairParamsOverride(reg, colliding, collider),
      isStaticCollider,
      collidingIntegralDim,
      colliderIntegralDim,
      colliderPenaltyLengthScale,
      GetCollidingPadding(reg, colliding, collider));
}

// Whether an assembly reports the non-potential terms of contact (see ReportsNonPotentialTerms and
// HasNonPotentialTerms): with implicit normals, whose friction and damping forces treat the normals
// and the load as constants when differentiating their energy, and whose penalty forces treat the
// weight of a smooth alignment gate as a constant, so their energy is in general not a potential of
// their force. Explicit normals lag the normals, the load and the alignment, so the energy of
// contact is a potential for a fixed contact set.
[[nodiscard]] inline bool ReportsContactNonPotentialTerms(
    AssemblyParams const& params,
    CSimulationParams const& simParams) {
  return ReportsNonPotentialTerms(params, simParams) && !simParams.experimentalEval.explicitNormals;
}

// Whether a contact assembly reports the trust margin of its contacts (see
// SnleProblem::trustMargin): the objective and residual assemblies of the current state with the
// exact contact friction Hessian.
[[nodiscard]] inline bool ReportsContactTrustMargin(AssemblyParams const& params) {
  return (params.assemObj || params.assemRes) && params.gradTarget == GradTarget::Current &&
      !params.fittedSaturationHessian.contactFriction;
}

/// @brief Returns `true` if the collider type warrants extra penalty-threshold padding.
inline constexpr bool ShouldAddPenaltyPadding(ColliderType type) {
  return type == ColliderType::None || type == ColliderType::PointCloud;
}

inline bool ValidCollidingNormals(ContactAssemblyReg const& reg, ecs::Entity colliding) {
  // Tags for actor types without valid normals at colliding samples should be added here.
  return !reg.any_of<TagShellActor, TagRodActor>(colliding);
}

// Whether a contact pair has non-potential terms (see HasNonPotentialTerms), without combining its
// other contact parameters (see GetContactPairParams).
[[nodiscard]] inline bool PairHasNonPotentialTerms(
    ContactAssemblyReg const& reg,
    ecs::Entity colliding,
    ecs::Entity collider) {
  return HasNonPotentialTerms(
      CombineDissipationCoefficients(
          reg.get<CContactParams const>(colliding),
          reg.get<CContactParams const>(collider),
          FindContactPairParamsOverride(reg, colliding, collider)),
      ValidCollidingNormals(reg, colliding));
}

// Whether the scene settings allow elasto-plastic friction (see
// ContactParams::preferElastoPlasticFriction): an integration method whose step ends at its last
// stage, from whose contacts the anchors advance. Otherwise, all contacts use velocity-regularized
// friction, and the friction anchor systems do not run.
[[nodiscard]] constexpr bool AllowsElastoPlasticFriction(SolverParams const& params) {
  return EndsAtLastStage(params.integrationMethod);
}

// Evaluation configuration shared by the contacts of a colliding actor, async and sync, whose
// ContactEvalConfig::elastoPlasticFriction says whether the scene allows elasto-plastic friction.
// Refine it for the contacts with each collider with MakeContactEvalConfigForCollider.
[[nodiscard]] inline ContactEvalConfig MakeContactEvalConfigForColliding(
    SolverParams const& params,
    ContactAssemblyReg reg,
    ecs::Entity colliding,
    bool psdDRes,
    bool useFittedHessian) {
  ExperimentalEvalParams const& experimentalEval = params.experimentalEval;
  return ContactEvalConfig{
      .psdDRes = psdDRes,
      .addPadding = ShouldAddPenaltyPadding(reg.get<CColliderInfo const>(colliding).type),
      .validCollidingNormals = ValidCollidingNormals(reg, colliding),
      .explicitNormals = experimentalEval.explicitNormals,
      .fadeFriction = experimentalEval.fadeFriction,
      .implicitNormalForceForDissipation = experimentalEval.implicitNormalForceForDissipation,
      .useFittedHessian = useFittedHessian,
      .elastoPlasticFriction = AllowsElastoPlasticFriction(params)};
}

// Evaluation configuration of the contacts of a colliding actor with a collider, from that of the
// colliding actor: elasto-plastic friction if the scene allows it, the collider keeps friction
// anchors, and the pair prefers it (pairParams, from GetContactPairParams).
[[nodiscard]] ContactEvalConfig MakeContactEvalConfigForCollider(
    ContactEvalConfig config,
    ContactAssemblyReg reg,
    ecs::Entity collider,
    ContactParams const& pairParams);

/**************************************************************************
  ECS contact-related pipelines
*/

void UpdateStageStartDataPipeline(ecs::Registry& reg, CIslandDescendants const& descendants);

template <TimeStep kTimeStep>
void CollisionDetectionPipeline(ecs::Registry& reg, CIslandDescendants const& descendants);

void ContactJacobiansPipeline(
    ecs::Registry& reg,
    GradTarget gradTarget,
    CIslandDescendants const& descendants,
    TaskSemaphore const& updateJacobianSem);

// Lowers each of inOutDistances to the SDF values that the contact queries at TimeStep::Current of
// the colliding actor's conservative potential colliders report for its point within maxDistance.
// A mapped SDF reports only the points within its contact bounds and its mapping's domain, so each
// distance is also lowered to the distance from its point to those bounds (zero inside them).
// Mapped SDFs use the maps of the last collision detection. The colliders must not be point clouds.
void QueryColliderDistances(
    ecs::Registry const& reg,
    ecs::Entity colliding,
    Span<Real3 const> pointsWorld,
    real maxDistance,
    Span<real> inOutDistances);

/**************************************************************************
  ECS contact-related systems
*/

template <bool kUpdateOnlyActiveFaces, typename DiscretizationType, int kNumFields>
void UpdateCollisionSamplePositionsFromNodeDisplacements(
    ColumnVectorView<real const> currSol,
    DiscretizationType const& boundaryDiscrVariant,
    CActiveBoundaryFaces const* activeBoundaryFaces,
    ContactSamples& outSamples);

// Updates the collision sample positions, having them match 1:1 the quadrature points of the
// given discretization. Used for colliding objects with a deforming surface.
template <typename DiscretizationType, TimeStep kTimeStep, int kNumFields>
void UpdateCollisionSamplePositions(
    ecs::RequiredTag<TagUseContact>,
    ecs::Excluded<TagUseDeformableContactSkin>,
    CFinalDisplacementRef<kTimeStep> const& currSol,
    DiscretizationType const& discretization,
    CActiveBoundaryFaces const* activeBoundaryFaces,
    CContactSamples<kTimeStep>& outSamples);

// Interpolates the collision samples of a deformable contact skin from its deformed skin nodes,
// which must already be up to date.
template <TimeStep kTimeStep>
void UpdateContactSkinSamplePositions(
    ecs::RequiredTag<TagUseDeformableContactSkin>,
    CFemSurfaceDiscretization const& surfaceDisc,
    CDeformedContactSkinNodes const& deformedNodes,
    CContactSamples<kTimeStep>& outSamples);

// Adds colliders found in TimeStep::StageStart to TimeStep::Current collisions.
template <bool kIsSync>
void AddMissingStageStartCollisions(
    CActiveCollisions<kIsSync, TimeStep::StageStart> const& stageStartCollisions,
    CActiveCollisions<kIsSync, TimeStep::Current>& outCurrentCollisions);

// Replaces the friction anchor offsets of the current contacts of a colliding actor that use
// elasto-plastic friction, the only ones with offsets, with those at the end of the step, i.e. of
// its last stage (see AdvanceAnchorOffsets), from which UpdateFrictionAnchors rebuilds the
// next-step anchors. A diverged step skips this advance: it releases the anchors.
void AdvanceFrictionAnchorOffsets(
    ContactAssemblyReg reg,
    ecs::Entity e,
    ecs::CtxGlobal<CSimulationParams const> simParams,
    CConvergenceStatus const* convergence,
    CActiveCollisions</*kIsSync*/ false, TimeStep::Current>& asyncCollisions,
    CActiveCollisions</*kIsSync*/ true, TimeStep::Current>& syncCollisions);

// Adds to TimeStep::Current collisions and contacts found in TimeStep::StageStart.
// This function is needed to ensure continuity of dissipative contact forces within a solve if
// implicitNormalForceForDissipation = false. For performance reasons, currently it is called only
// if explicitNormals = true, hence discontinuities may exist with implicitNormalForceForDissipation
// = false and explicitNormals = false.
template <bool kIsSync>
void AddStageStartCollisionDetection(
    ecs::Registry const& reg,
    ecs::Entity e,
    CContactSamples<TimeStep::Current> const& samples,
    CContactSamples<TimeStep::StageStart> const* samplesStageStartDeformable,
    CRootTransform const& root,
    CTimeIntegratorState const& intState,
    CActiveCollisions<kIsSync, TimeStep::StageStart> const& stageStartCollisions,
    CActiveCollisions<kIsSync, TimeStep::Current>& outCurrentCollisions,
    CContactCorrespondence<kIsSync>& correspondence);

// Update CQuerySdfSurface which is used for debug drawing of the SDF surface and its normals.
void UpdateQuerySdfSurface(
    CSdfCollider const& collider,
    CBoundingVolume const& bounds,
    CQuerySdfSurface& outQuery);

// Contact discretizations, and the tags of the deformable actors whose nodes have 3 displacements.
using QueryContactSamplesReg = ecs::PartialRegistry<
    CFemSurfaceDiscretization const,
    CFemSegmentDiscretization const,
    TagSoftActor const,
    TagShellActor const,
    TagSkinnedArticulatedActor const,
    TagBlendedActor const>;

// Update CQueryContactSamples, used for debug drawing, with the actor's contact samples at the
// queried pose. Deformable samples are interpolated from the displacements or, with a contact skin,
// from the skin nodes, so call it after the Current bounds update.
void UpdateQueryContactSamples(
    QueryContactSamplesReg reg,
    ecs::Entity e,
    CContactSamples<TimeStep::Current> const& samples,
    CFinalDisplacementRef<TimeStep::Current> const* displacements,
    CDeformedContactSkinNodes const* skin,
    ecs::OptionalTag<TagRigidActor> isRigid,
    ecs::OptionalTag<TagRodActor> isRod,
    CQueryContactSamples& outQuery);

// Update CQuerySdfDistances with the signed distances of the samples in contact.
void UpdateQuerySdfDistances(
    CContactSamples<TimeStep::Current> const& collidingSamples,
    CRootTransform const& rootTransform,
    CActiveCollisions</*kIsSync*/ false, TimeStep::Current> const* collisionsAsync,
    CActiveCollisions</*kIsSync*/ true, TimeStep::Current> const* collisionsSync,
    CConvergenceStatus const* convergenceStatus,
    CQuerySdfDistances& outQuerySdfDistances);

// Update components that store results for QueryType::ContactPoints and
// QueryType::NodeContactForces
void UpdateQueryActiveContactsWorldSpace(
    ecs::Registry const& reg, // Used for contact points with sync contact
    ecs::Entity e,
    ecs::RequiredTag<TagQueryActiveContacts>,
    CActiveCollisions</*kIsSync*/ false, TimeStep::Current> const& collisionsAsync,
    CActiveCollisions</*kIsSync*/ true, TimeStep::Current> const& collisionsSync,
    CCollJacs<CollRole::Collider> const* colliderJacs,
    CConvergenceStatus const* convergenceStatus,
    CQueryContactPoints* outQueryActiveContacts,
    CQueryNodeContactForces* outQueryNodeForces);

// Update the component that stores results for QueryType::ActorContactForces
void UpdateQueryActorContactForces(
    ecs::Registry const& reg,
    ecs::Entity e,
    CContactSamples<TimeStep::Current> const& samples,
    CActiveCollisions</*kIsSync*/ false, TimeStep::Current> const& collisionsAsync,
    CActiveCollisions</*kIsSync*/ true, TimeStep::Current> const& collisionsSync,
    CCollJacs<CollRole::Collider> const* colliderJacs,
    CRigidState<TimeStep::Current> const* rigidState,
    CConvergenceStatus const* convergenceStatus,
    ecs::OptionalTag<TagRigidActor> hasRigidActorTag,
    CQueryActorContactForces& outQueryActorForces);

// Assemble collision response into DoFs. The residuals of Jacobian slices with internal DoF offsets
// (articulated links and skinning bones) are written to outLinkRes instead of outRes, and must be
// projected to joint space later. outLinkRes holds 6 values per slice in jacs, at 6 * a for slice
// a, but only those of the slices with internal DoF offsets are written. outRes may be empty if no
// slice assembles into it. To assemble outDRes, each dforce of collisionResponse must be symmetric,
// and at most two slices, one per collision role, may have per-point DoFs. Consecutive points with
// the same per-point DoFs share one dresidual scatter.
void AssembleCollisionResponse(
    ContactDetectionResult const& contactQuery,
    CollisionResponseResult const& collisionResponse,
    Span<real const> intWeights,
    Span<ContactJac const*> jacs,
    Allocator* filoAllocator, // Will be used in first-in-last-out order
    double* outObj,
    ColumnVectorView<real> outRes,
    AnyMatrixView<real> outDRes,
    ColumnVectorView<real> outLinkRes);

// Assemble sync contact for all pairs of colliding actors within the island.
// Results are written to CIslandContactSnle and possibly to the sync
// CActiveCollisions<TimeStep::Current>. Link residuals are written to
// CArticulatedSyncContactLinkResidual instead, and are projected later by
// articulated::compound::ProjectFullResidual. The island residual is not registered if all the
// island actors are articulated links or non-blended articulated actors. The dresidual has blocks
// of blockSize (1, 3 or 4) DoFs.
void AssembleIslandSyncContact(
    AssemblyParams const& params,
    int blockSize,
    ecs::Registry& reg,
    CIslandDofInfo const& islandDofInfo,
    CIslandDescendants const& descendants,
    CIslandContactSnle& outContactSnle);

// Builds the element columns from contact-surface connectivity and skinning Jacobian sparsity.
void InitializeContactSkinElementColumns(
    CFemSurfaceDiscretization const& surfaceDisc,
    SparseMatrixView<Real3 const> skinningJacobian,
    ContactSkinElementColumns& outColumns);

// Sets up each query's colliding Jacobian: each contact gets one column per DoF of its sample's
// element (see ContactSkinElementColumns), padded with zero columns on the element's first DoF to
// the query's widest element.
void SetupContactSkinCollidingJacobians(
    ecs::RequiredTag<TagUseDeformableContactSkin>,
    CFemSurfaceDiscretization const& surfaceDisc,
    CRootTransform const& transform,
    CDofOffset const& dofOffset,
    CContactSkinningData const& skinningData,
    CCollJacs<CollRole::Colliding>& outJacobians);

// Assemble async contact for a single colliding actor whose contact samples are tied to its DoFs
// through skinning/embedding (i.e. it carries CSkinnedContactSnle). Currently used for articulated
// actors with skinned contact meshes, nested soft actors configured as colliding actors, and
// deformable actors that use contact-skin contact, through their linear element map if they have
// one. Results are written to CSkinnedContactSnle,
// except for link residuals, which are written to CArticulatedAsyncContactLinkResidual and are
// projected later by articulated::compound::ProjectFullResidual. The island-sized residual is not
// registered for non-blended articulated actors, whose slices all have link residuals. The
// dresidual has blocks of blockSize (1, 3 or 4) DoFs.
void AssembleAsyncSkinnedContact(
    AssemblyParams const& params,
    int blockSize,
    ecs::RequiredTag<TagSkinnedContact>,
    ecs::OptionalTag<TagQueryActiveContacts> queryActiveContacts,
    ecs::Registry const& reg,
    ecs::Entity e,
    ecs::CtxGlobal<CSimulationParams const> simParams,
    CActiveCollisions</*kIsSync*/ false, TimeStep::Current>& activeCollisions,
    CIslandMemberInfo const& islandMember, // TODO: Need a better way to determine the size of
                                           // the interaction residual
    CTimeIntegratorState const& intState,
    CCollJacs<CollRole::Colliding> const& collJacs,
    CLinearContactSkinElementMap const* linearElementMap,
    CSkinnedContactSnle& outContactSnle,
    CArticulatedAsyncContactLinkResidual* outLinkResidual);

Aabb ExpandConservativeBoundsWithContactPadding(
    Aabb bounds,
    ecs::PartialRegistry<CContactParams const, CConservativeStepBoundsPadding const> reg,
    ecs::Entity e);

inline real GetColliderPadding(ContactParams const& contactParams) {
  return contactParams.GetPenaltyThresholdDist(/* addPadding */ true) +
      contactParams.distanceErrorBound;
}

// Boundary padding of a collider's grid SDF: the most conservative penalty threshold distance. A
// negative threshold detects contact only inside the mesh, so the grid needs no padding, like the
// contact bounds (see ExpandColliderBoundsForContact).
[[nodiscard]] inline real GetGridSdfPadding(ContactParams const& contactParams) {
  return Max(0_r, contactParams.GetPenaltyThresholdDist(/* addPadding */ true));
}

/// @brief Returns the contact detection threshold [m] between a colliding actor and a collider.
[[nodiscard]] inline real GetPairPenaltyThresholdDist(
    ContactAssemblyReg const& reg,
    ecs::Entity colliding,
    ecs::Entity collider) {
  bool const addPadding = ShouldAddPenaltyPadding(reg.get<CColliderInfo const>(colliding).type);
  return reg.get<CContactParams const>(collider).GetPenaltyThresholdDist(addPadding) +
      GetCollidingPadding(reg, colliding, collider);
}

// Padding [m] that covers the rounding of bounds placed in real with `pose`. Narrow phase composes
// poses in double, so culling without it could drop pairs in contact. Where the translation
// dominates the shape's coordinates, placing a plane, the worst case, errs by several epsilon of
// it. The rest is a margin for padding and testing the bounds.
[[nodiscard]] inline real GetRoundingPadding(TransformRT const& pose) {
  return 8_r * std::numeric_limits<real>::epsilon() * Norm(pose.GetTranslation());
}

// Expand a collider's bounding volume to include contact penalty falloff, plus `extraPadding`,
// added to the signed collider padding before clamping at zero: the colliding padding, so that
// sample points outside receive zero contact penalty (see GetCollidingPadding), the rounding
// padding of placed bounds (see GetRoundingPadding), or their sum.
template <class ShapeT>
auto ExpandColliderBoundsForContact(
    ShapeT const& colliderBounds,
    ContactParams const& colliderContactParams,
    real extraPadding) {
  // Eroding collider bounds is not conservative when padding a rotated colliding volume, and it
  // inverts them past their extents.
  return ExpandShape(
      colliderBounds, Max(0_r, GetColliderPadding(colliderContactParams) + extraPadding));
}

// Warn if an entity has moved outside of its own CConservativeStepBounds.
// If so, collision detection may be incorrect because CPotentialColliders may be incomplete.
void CheckConservativeStepBounds(ecs::Registry const& reg, ecs::Entity e);

/** @brief Build the dof-to-dof connectivity induced by contact between Actors.
 *
 * @param reg
 * @param actors Members of the compound entity.
 * @return The dof-to-dof connectivity from contact.
 */
template <int kBlockSize, bool kIsSync>
Graph<int, int> MakeContactGraph(ecs::Registry const& reg, Span<ecs::Entity const> actors);

/**************************************************************************
  ECS collider-related systems
*/

// If we have an CSdfColliderPending then wait for initialization to complete, then transfer the
// GridSdf to a CSdfCollider.
void WaitForPendingSdfCollider(
    mochi::CActorInfo const& actorInfo,
    mochi::CSdfColliderPending& pendingComp,
    mochi::CSdfCollider& finalComp);

// Log warnings for SdfCollider diagnostics (e.g. low resolution, non-closed mesh).
void LogSdfColliderDiagnostics(SdfCollider const& collider, std::string const& actorName);

// Log warnings for MeshCollider diagnostics (e.g. non-closed mesh).
void LogMeshColliderDiagnostics(MeshCollider const& collider, std::string const& actorName);

} // namespace mochi

namespace mochi::contact {

/**
  Contact Simulation
*/

// Tag the actor as colliding and install the samples and geometry from one source. Rigid actors
// view their shape's samples. Deformables own the weights and both time slices of positions.
template <typename Source>
CContactSamples<TimeStep::Current>&
EmplaceContactSamples(ecs::Registry& reg, ecs::Entity e, Source const& source) {
  reg.emplace<CCollidingGeometry>(e, source.geometry);
  reg.emplace<TagUseContact>(e);

  if constexpr (std::is_same_v<Source, RigidContactSamples>) {
    return reg.emplace<CContactSamples<TimeStep::Current>>(e, source);
  } else {
    int const count = isize(reg.emplace<CContactQuadratureWeights>(e, source).View());
    reg.emplace<CContactSamples<TimeStep::StageStart>>(e, count);
    return reg.emplace<CContactSamples<TimeStep::Current>>(e, count);
  }
}

// Flags the potential sync colliders, the colliders that some actor's
// CConservativePotentialColliders</*kIsSync*/ true> holds, so that their islands compute their
// contact bounds and update their mapped SDFs and spatial hash tables.
// UpdateConservativePotentialColliders calls it once it has emplaced their bounds; call it again
// after editing sync lists.
void FlagPotentialSyncColliders(ecs::Registry& reg);

// Call this at the beginning of each simulation step to update CConservativePotentialColliders for
// all actors. Must come AFTER CConservativeStepBounds has been updated.
void UpdateConservativePotentialColliders(ecs::Registry& reg);

// Returns the axis on which the centers of the finite boxes vary most, along which
// UpdateConservativePotentialColliders sweeps, or 0 (x) if no box is finite.
[[nodiscard]] size_t SelectSweepAxis(Span<Aabb const> bounds);

// Warns if contact is so stiff that rounding of the contact distance may keep the solver from
// converging. With a collider, this checks the actor's contact with it, using the pair's
// parameters. Without one, it checks the actor's own contact parameters, but assumes the default
// smoothing distance if the actor isn't a collider, because contact uses the collider's.
// TODO: Static actors aren't checked, except fixed articulated links at creation. Soft actors
// nested in a skeleton and blended skins aren't checked at creation, because they get their contact
// after ValidateNewActor, which runs the check.
void WarnIfTooStiff(Actor const& actor, Actor const* collider = nullptr);

void InitializeOnce(ecs::Registry& reg);

} // namespace mochi::contact
