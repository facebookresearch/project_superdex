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
#include <mochi_core/utils/constants.h>
#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/graph.h>
#include <mochi_core/utils/reflection.h>
#include <mochi_core/utils/task_scheduler.h>
#include <mochi_core/utils/vmatrix.h>
#include <mochi_physics/mochi_physics.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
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
 * @brief Denotes an entity as requiring SDF samples from all colliders at least maxDistance away.
 * This is used by dynamic hyper reduction (and will likely be used by other systems in the future)
 * to query the SDF (or a lower bound thereof) in order to determine distance to closest surface.
 *
 * @warning Far SDF queries can race or read stale state:
 * - Each island's far pass reads colliders of other islands while those islands step (a data race).
 *   Dynamic ones also trip the verbose assert "Wrong contact type for this collider".
 * - It uses the last detection pass's maps, samples and bounds, which can differ from the step-end
 *   state if the step doesn't end at the integrator's last stage or the last stage diverged.
 * - After a conservative step-bound misprediction, it can sample a map not updated since its
 *   collider was last listed (see @ref CSdfMapping), in sleeping islands too.
 *
 * @todo Address this by running the far pass on step-end samples, bounds and maps against every
 * collider within maxDistance, without reading islands that are still stepping.
 */
struct CRequiresFarSdfEvaluation {
  real maxDistance = 0.0_r;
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
 * conservative potential colliders hold the collider; far SDF queries may read it otherwise (see
 * @ref CRequiresFarSdfEvaluation).
 */
template <TimeStep kStep>
struct CSdfMapping : std::unique_ptr<BaseMap>, NoCopy {};

/**
 * @brief Collection of response data for all points in the async
 * CActiveCollisions<TimeStep::Current>, used by deformable actors in async contact assembly.
 */
struct CDeformablePointAsyncCollisionsResponse {
  static constexpr int kInvalidIndex = kSentinelIndex;
  static_assert(kInvalidIndex < 0, "Invalid index must be negative.");

 private:
  /** @brief Storage for the evaluation of contact response samples in SoA format. Some arrays may
   * be empty if the corresponding data was not computed. */
  DynamicArray<double> _energies;
  DynamicArray<Real3> _gradients;
  DynamicArray<Matrix3x3r> _hessians;

  /** @brief Contact sample indices that produced response data. */
  DynamicArray<int> _sampleIndices;

  /** @brief Lookup from contact sample index to response data index. Entries are @ref kInvalidIndex
   * for samples that produced no response. */
  DynamicArray<int> _responseIndexFromSampleIndex;

  /** @brief Number of contact quadrature samples associated with each contact integration element.
   */
  int _numQuadsPerContactElement = 0;

  /**
   * @brief Contact integration elements with at least one sample that produced async contact
   * response.
   *
   * @note A contact element is an element of the contact integration discretization, e.g., a
   * boundary trace for soft actors, a surface triangle for shell actors, or a centerline segment
   * for rods using centerline contact. For soft actors, this discretization is not the same as the
   * volume discretization.
   * @note "Active" here means active for the current contact response. This is distinct from
   * hyper-reduction active elements/faces, which are preselected sample-mesh elements used to
   * limit assembly. For ROMs with hyper-reduction, active contact elements are a subset of the
   * hyper-reduction active boundary faces.
   * @note Indices are unique but not necessarily sorted.
   */
  DynamicArray<int> _activeContactElementIndices;

  /**
   * @brief Membership mask for @ref _activeContactElementIndices.
   *
   * @note _isActiveContactElement[e] is true iff contact integration element e has at least one
   * sample that produced async contact response in the current assembly.
   */
  DynamicArray<bool> _isActiveContactElement;

  /** @brief The non-potential parts of the energies and gradients (see @ref
   * AddContactSampleResponse and @ref HasNonPotentialTerms) if the assembly reports them (see @ref
   * ReportsContactNonPotentialTerms), with an entry per response sample, zero for samples without
   * them. Empty otherwise. */
  DynamicArray<double> _nonPotentialEnergies;
  DynamicArray<Real3> _nonPotentialGradients;

  /** @brief Whether the assembly reports non-potential terms, and whether some sample reports
   * nonzero ones. */
  bool _reportsNonPotential = false;
  bool _hasReportedNonPotential = false;

  /** @brief Scratch for the non-potential terms of one collider's contacts (see
   * @ref ComputeCollisionResponse), kept across assemblies to reuse its allocation. */
  CollisionResponseResult _nonPotentialScratch;

 public:
  [[nodiscard]] MOCHI_FORCE_INLINE bool Empty() const {
    return _sampleIndices.empty();
  }

  [[nodiscard]] MOCHI_FORCE_INLINE int GetResponseIndexFromSampleIndex(int sampleIndex) const {
    return _responseIndexFromSampleIndex[sampleIndex];
  }

  [[nodiscard]] MOCHI_FORCE_INLINE double GetEnergy(int responseIndex) const {
    return _energies[responseIndex];
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Real3 const& GetGradient(int responseIndex) const {
    return _gradients[responseIndex];
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Matrix3x3r const& GetHessian(int responseIndex) const {
    return _hessians[responseIndex];
  }

  [[nodiscard]] MOCHI_FORCE_INLINE double GetNonPotentialEnergy(int responseIndex) const {
    return _nonPotentialEnergies[responseIndex];
  }

  [[nodiscard]] MOCHI_FORCE_INLINE Real3 const& GetNonPotentialGradient(int responseIndex) const {
    return _nonPotentialGradients[responseIndex];
  }

  // Whether some sample reported nonzero non-potential terms (see GetNonPotentialEnergy).
  [[nodiscard]] bool HasReportedNonPotentialTerms() const {
    return _hasReportedNonPotential;
  }

  [[nodiscard]] CollisionResponseResult& NonPotentialScratch() {
    return _nonPotentialScratch;
  }

  void Clear() {
    _numQuadsPerContactElement = 0;
    _responseIndexFromSampleIndex.clear();
    _sampleIndices.clear();
    _energies.clear();
    _gradients.clear();
    _hessians.clear();
    _activeContactElementIndices.clear();
    _isActiveContactElement.clear();
    _nonPotentialEnergies.clear();
    _nonPotentialGradients.clear();
    _reportsNonPotential = false;
    _hasReportedNonPotential = false;
  }

  // reportsNonPotential: whether the assembly reports non-potential terms (see
  // GetNonPotentialEnergy).
  void
  Reset(int numContactElements, int numQuadsPerContactElement, bool reportsNonPotential = false) {
    MOCHI_ASSERT_VERBOSE(
        numContactElements >= 0, "Number of contact elements must be non-negative.");
    MOCHI_ASSERT_VERBOSE(
        numQuadsPerContactElement > 0,
        "Number of quadrature points per contact element must be positive.");
    int const numSamples = numContactElements * numQuadsPerContactElement;
    _numQuadsPerContactElement = numQuadsPerContactElement;

    if (isize(_responseIndexFromSampleIndex) == numSamples) {
      // Clear only the entries touched by the previous collision response.
      for (int sampleIndex : _sampleIndices) {
        _responseIndexFromSampleIndex[sampleIndex] = kInvalidIndex;
      }
    } else {
      _responseIndexFromSampleIndex.clear();
      _responseIndexFromSampleIndex.resize(numSamples, kInvalidIndex);
    }
    _sampleIndices.clear();
    _energies.clear();
    _gradients.clear();
    _hessians.clear();

    if (isize(_isActiveContactElement) == numContactElements) {
      // Clear only the entries touched by the previous collision response.
      for (int e : _activeContactElementIndices) {
        _isActiveContactElement[e] = false;
      }
      MOCHI_ASSERT_VERBOSE(
          std::ranges::all_of(_isActiveContactElement, [](bool active) { return !active; }),
          "Active contact element mask must be fully cleared before reuse.");
    } else {
      _isActiveContactElement.clear();
      _isActiveContactElement.resize(numContactElements, false);
    }
    _activeContactElementIndices.clear();
    _activeContactElementIndices.reserve(numContactElements);

    _nonPotentialEnergies.clear();
    _nonPotentialGradients.clear();
    _reportsNonPotential = reportsNonPotential;
    _hasReportedNonPotential = false;
  }

  // Add response data for a contact sample. If data is provided more than once for the same sample
  // index, the values are accumulated. The non-potential energy and gradient, the part of the
  // response from non-potential terms (see HasNonPotentialTerms), require a Reset with
  // reportsNonPotential.
  void AddContactSampleResponse(
      int sampleIndex,
      double const* energy,
      Real3 const* gradient,
      VMatrix3x3r const* hessian,
      double const* nonPotentialEnergy = nullptr,
      Real3 const* nonPotentialGradient = nullptr) {
    MOCHI_ASSERT_VERBOSE(sampleIndex >= 0, "Contact sample index must be non-negative.");
    MOCHI_ASSERT_VERBOSE(
        sampleIndex < isize(_responseIndexFromSampleIndex),
        "Contact sample index is outside the response lookup range.");
    MOCHI_ASSERT_VERBOSE(
        _numQuadsPerContactElement > 0,
        "Number of quadrature points per contact element must be positive.");
    MOCHI_ASSERT_VERBOSE(
        (nonPotentialEnergy == nullptr) == (nonPotentialGradient == nullptr) &&
            (!nonPotentialEnergy || _reportsNonPotential),
        "The non-potential energy and gradient must be given together, after a Reset with reportsNonPotential.");

    int responseIndex = _responseIndexFromSampleIndex[sampleIndex];
    if (responseIndex == kInvalidIndex) {
      responseIndex = isize(_sampleIndices);
      _sampleIndices.push_back(sampleIndex);
      _responseIndexFromSampleIndex[sampleIndex] = responseIndex;
      if (energy) {
        _energies.push_back(*energy);
      }
      if (gradient) {
        _gradients.push_back(*gradient);
      }
      if (hessian) {
        _hessians.push_back(ToNdArray3x3(*hessian));
      }
      if (_reportsNonPotential) {
        _nonPotentialEnergies.push_back(nonPotentialEnergy ? *nonPotentialEnergy : 0.0);
        _nonPotentialGradients.push_back(nonPotentialGradient ? *nonPotentialGradient : Real3{});
      }
    } else {
      if (energy) {
        _energies[responseIndex] += *energy;
      }
      if (gradient) {
        _gradients[responseIndex] += *gradient;
      }
      if (hessian) {
        _hessians[responseIndex] += ToNdArray3x3(*hessian);
      }
      if (nonPotentialEnergy) {
        _nonPotentialEnergies[responseIndex] += *nonPotentialEnergy;
        _nonPotentialGradients[responseIndex] += *nonPotentialGradient;
      }
    }
    if (nonPotentialEnergy && (*nonPotentialEnergy != 0.0 || *nonPotentialGradient != Real3{})) {
      _hasReportedNonPotential = true;
    }

    int const contactElementIndex = sampleIndex / _numQuadsPerContactElement;
    MOCHI_ASSERT_VERBOSE(
        contactElementIndex < isize(_isActiveContactElement),
        "Contact sample index maps outside the contact element range.");
    if (!_isActiveContactElement[contactElementIndex]) {
      _isActiveContactElement[contactElementIndex] = true;
      _activeContactElementIndices.push_back(contactElementIndex);
    }
  }

  void ValidateInvariants([[maybe_unused]] Span<bool const> allowedContactElementMask = {}) const {
#if MOCHI_ASSERT_VERBOSE_ENABLED
    MOCHI_ASSERT_VERBOSE(
        IsUnique(MakeConstSpan(_activeContactElementIndices)),
        "Active contact element indices must be unique.");
    auto const activeCount = static_cast<int>(std::ranges::count(_isActiveContactElement, true));
    MOCHI_ASSERT_VERBOSE(
        activeCount == isize(_activeContactElementIndices),
        "Active contact element mask is inconsistent with active contact element indices.");
    MOCHI_ASSERT_VERBOSE(
        _sampleIndices.empty() == _activeContactElementIndices.empty(),
        "Contact response samples and active contact elements must be either both empty or both non-empty.");
    MOCHI_ASSERT_VERBOSE(
        _energies.empty() || isize(_energies) == isize(_sampleIndices),
        "Contact response energies must be empty or match the number of response samples.");
    MOCHI_ASSERT_VERBOSE(
        _gradients.empty() || isize(_gradients) == isize(_sampleIndices),
        "Contact response gradients must be empty or match the number of response samples.");
    MOCHI_ASSERT_VERBOSE(
        _hessians.empty() || isize(_hessians) == isize(_sampleIndices),
        "Contact response hessians must be empty or match the number of response samples.");
    MOCHI_ASSERT_VERBOSE(
        isize(_nonPotentialEnergies) == (_reportsNonPotential ? isize(_sampleIndices) : 0) &&
            isize(_nonPotentialGradients) == isize(_nonPotentialEnergies),
        "Contact response non-potential terms must match the number of response samples if reported, and be empty otherwise.");
    if (!allowedContactElementMask.empty()) {
      MOCHI_ASSERT_VERBOSE(
          isize(allowedContactElementMask) == isize(_isActiveContactElement),
          "Allowed contact element mask size must match the number of contact elements.");
      for (int contactElementIndex : _activeContactElementIndices) {
        MOCHI_ASSERT_VERBOSE(
            allowedContactElementMask[contactElementIndex],
            "Active contact element is outside the allowed contact element set.");
      }
    }
#endif // MOCHI_ASSERT_VERBOSE_ENABLED
  }

  /**
   * @brief Returns the contact-active element subset (active element indices and membership mask)
   * used to restrict assembly to elements with at least one active contact sample.
   *
   * @warning An empty @ref AssemblyActiveSubset is interpreted by the assembler as "assemble all
   * elements", not "assemble none". This method must therefore never be called on an empty
   * response. Otherwise assembly would silently process every element instead of skipping them.
   * Callers must check @ref Empty() first.
   */
  [[nodiscard]] AssemblyActiveSubset ViewActiveContactElementSubset() const {
    MOCHI_ASSERT(
        !_activeContactElementIndices.empty(),
        "Cannot view an empty active contact element subset: empty AssemblyActiveSubset means all elements.");
    return {MakeConstSpan(_activeContactElementIndices), MakeConstSpan(_isActiveContactElement)};
  }
};

/// @brief Contains a vector of potential contact points of an actor in local space.
struct ContactSamples : public NoCopy {
  /// @brief Non-default constructor for sizing of members used by all actor types.
  ContactSamples(int numSamples) {
    weights.resize(numSamples);
    positions.resize(numSamples);
  }

  /// @brief Quadrature weights for surface integration
  /// The weights carry the area info.
  std::vector<real> weights;

  /// @brief Physical position of sample point
  std::vector<Real3> positions;

  // Rigid actors store their contact sample normals because they never change. Soft actors don't
  // because computing all the normals would be expensive. Instead, soft actors compute the
  // normals on-demand after determining which points are actually in contact.
  std::optional<std::vector<Real3>> normals;

  /// @brief Physical positions and indices of the sample points on active boundary faces,
  /// satisfying activePositions[i] = positions[activeIndices[i]]. Only populated if the actor has
  /// CActiveBoundaryFaces component. Empty otherwise.
  std::vector<Real3> activePositions;
  std::vector<int> activeIndices;

  /// @brief Optional BSH tree to accelerate collision detection by culling only sample points that
  /// are potentially in contact.
  std::optional<SphereOctTree> bsh;
};

// Sparse Jacobian from embedded contact-skin nodes to actor DoFs (one row per skin node, one Real3
// entry per DoF), plus, for rod contact skins, its column coalescing map. Rebuild the map whenever
// the surface connectivity or the Jacobian's sparsity changes; value-only updates keep it valid.
struct CContactSkinningData : public NoCopy {
  SparseMatrix<Real3> jacobian;
  ContactJacColumnCoalescingMap columnCoalescingMap;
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
 * CContactSamples<TimeStep::Current> and CContactSamples<TimeStep::StageStart>. The latter is
 * updated every stage: each contact found at the current time is also evaluated at its stage-start
 * position, and ExperimentalEvalParams.explicitNormals = true detects contacts at stage start too.
 */
template <TimeStep kStep>
struct CContactSamples : public ContactSamples {};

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
  entt::entity otherEntity = {}; // The other entity in the contact pair (not the owner).
  int collidingPartitionId = 0; // ID of the colliding actor's contact sample partition.
  bool isSync = false;
  // True if the pair is assembled from contact sums. If true, the Jacobians hold only the DoFs and
  // JacAux (see DMapRigidStructure); their blocks are not written, so Jac(i) must not be read.
  bool useContactSums = false;

  JacData(
      bool isSyncIn,
      ContactDetectionResult* queryIn,
      bool useContactSumsIn,
      entt::entity otherEntityIn,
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
    entt::entity colliding) {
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
[[nodiscard]] inline int ColliderIntegralDim(ContactAssemblyReg const& reg, entt::entity collider) {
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
    entt::entity collider) {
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
GetCollidingPadding(ContactAssemblyReg const& reg, entt::entity colliding, entt::entity collider) {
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
 * @return Combined contact parameters for the pair.
 */
inline ContactParams CombineContactParams(
    ContactParams const& collidingParams,
    ContactParams const& colliderParams,
    ContactPairParamsOverride const* paramsOverride,
    bool isStaticCollider,
    int collidingIntegralDim,
    int colliderIntegralDim,
    real colliderPenaltyLengthScale,
    real collidingPadding) {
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
  if (!hasFrictionOverride &&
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
    entt::entity colliding,
    entt::entity collider) {
  auto const& overrideTable = reg.ctx<CContactPairParamsOverrideTable const>();
  return overrideTable.Empty() ? nullptr : overrideTable.Find(colliding, collider);
}

inline ContactParams
GetContactPairParams(ContactAssemblyReg const& reg, entt::entity colliding, entt::entity collider) {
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

inline bool ValidCollidingNormals(ContactAssemblyReg const& reg, entt::entity colliding) {
  // Tags for actor types without valid normals at colliding samples should be added here.
  return !reg.any_of<TagShellActor, TagRodActor>(colliding);
}

// Whether a contact pair has non-potential terms (see HasNonPotentialTerms), without combining its
// other contact parameters (see GetContactPairParams).
[[nodiscard]] inline bool PairHasNonPotentialTerms(
    ContactAssemblyReg const& reg,
    entt::entity colliding,
    entt::entity collider) {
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
    entt::entity colliding,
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
    entt::entity collider,
    ContactParams const& pairParams);

/**************************************************************************
  ECS contact-related pipelines
*/

void UpdateStageStartDataPipeline(entt::registry& reg, CIslandDescendants const& descendants);

template <TimeStep kTimeStep>
void CollisionDetectionPipeline(entt::registry& reg, CIslandDescendants const& descendants);

void ContactJacobiansPipeline(
    entt::registry& reg,
    GradTarget gradTarget,
    CIslandDescendants const& descendants,
    TaskSemaphore const& updateJacobianSem);

// Collision detection for far SDF queries.
// Handles both async and sync contact.
void FarSdfCollisionDetection(
    ecs::Included<TagUseContact, CRequiresFarSdfEvaluation>,
    entt::registry& reg,
    entt::entity ent);

/**************************************************************************
  ECS contact-related systems
*/

template <bool kUpdateOnlyActiveFaces, typename DiscretizationType, int kNumFields>
void UpdateCollisionSamplePositionsFromNodeDisplacements(
    ColumnVectorView<real const> currSol,
    DiscretizationType const& boundaryDiscrVariant,
    CActiveBoundaryFaces const* activeBoundaryFaces,
    ContactSamples& outSamples);

void UpdateCollisionSamplePositionsFromNodePositions(
    Span<Real3 const> nodePositions,
    CFemSurfaceDiscretization const& surfaceDiscretization,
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
    entt::entity e,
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
    entt::registry const& reg,
    entt::entity e,
    CContactSamples<TimeStep::Current> const& samples,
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

// Update CQueryContactSamples which is used for debug drawing of contact samples.
void UpdateQueryContactSamples(
    CContactSamples<TimeStep::Current> const& samplePositions,
    CQueryContactSamples& outQuery);

// Update CQuerySdfFarDistances which is used for recording distance to far away objects.
void UpdateQuerySdfDistances(
    CContactSamples<TimeStep::Current> const& collidingSamples,
    CRootTransform const& rootTransform,
    CActiveCollisions</*kIsSync*/ false, TimeStep::Current> const* collisionsAsync,
    CActiveCollisions</*kIsSync*/ true, TimeStep::Current> const* collisionsSync,
    CRequiresFarSdfEvaluation const* farSdfEval,
    CConvergenceStatus const* convergenceStatus,
    CQuerySdfDistances& outQuerySdfDistances);

// Update components that store results for QueryType::ContactPoints and
// QueryType::NodeContactForces
void UpdateQueryActiveContactsWorldSpace(
    entt::registry const& reg, // Used for contact points with sync contact
    entt::entity e,
    ecs::RequiredTag<TagQueryActiveContacts>,
    // System is incompatible with things that require a final SDF pass
    ecs::Excluded<CRequiresFarSdfEvaluation>,
    CActiveCollisions</*kIsSync*/ false, TimeStep::Current> const& collisionsAsync,
    CActiveCollisions</*kIsSync*/ true, TimeStep::Current> const& collisionsSync,
    CCollJacs<CollRole::Collider> const* colliderJacs,
    CConvergenceStatus const* convergenceStatus,
    CQueryContactPoints* outQueryActiveContacts,
    CQueryNodeContactForces* outQueryNodeForces);

// Update the component that stores results for QueryType::ActorContactForces
void UpdateQueryActorContactForces(
    entt::registry const& reg,
    entt::entity e,
    // System is incompatible with things that require a final SDF pass
    ecs::Excluded<CRequiresFarSdfEvaluation>,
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
// slice assembles into it.
void AssembleCollisionResponse(
    ContactDetectionResult const& contactQuery,
    CollisionResponseResult const& collisionResponse,
    Span<real const> intWeights,
    Span<ContactJac const*> jacs,
    int numCollidingJacs, // The colliding Jacobians go first in jacs.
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
// island actors are articulated links or non-blended articulated actors.
void AssembleIslandSyncContact(
    AssemblyParams const& params,
    bool useBlockSparse3x3,
    entt::registry& reg,
    CIslandDofInfo const& islandDofInfo,
    CIslandDescendants const& descendants,
    CIslandContactSnle& outContactSnle);

// Builds the column coalescing map from contact-surface connectivity and skinning Jacobian
// sparsity.
void InitializeContactSkinningColumnCoalescingMap(
    CFemSurfaceDiscretization const& surfaceDisc,
    CContactSkinningData& outSkinning);

// Builds the constant sparse Jacobian for a node-based linear contact-skin embedding.
void InitializeLinearContactSkinningJacobian(
    LinearMeshEmbedding const& embedding,
    int numPhysicsNodes,
    Span<int const> skinNodeIndices,
    CContactSkinningData& outSkinning);

// Sets up colliding Jacobians through DMap<DQuad, DMapRTConst, DMapSparseSkinning>.
void SetupContactSkinCollidingJacobians(
    ecs::RequiredTag<TagUseDeformableContactSkin>,
    ecs::Excluded<CLinearContactSkinElementMap>,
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
// registered for non-blended articulated actors, whose slices all have link residuals.
void AssembleAsyncSkinnedContact(
    AssemblyParams const& params,
    bool useBlockSparse3x3,
    ecs::RequiredTag<TagSkinnedContact>,
    ecs::OptionalTag<TagQueryActiveContacts> queryActiveContacts,
    entt::registry const& reg,
    entt::entity e,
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
    ecs::PartialRegistry<CContactParams const, CRequiresFarSdfEvaluation const> reg,
    entt::entity e);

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
    entt::entity colliding,
    entt::entity collider) {
  bool const addPadding = ShouldAddPenaltyPadding(reg.get<CColliderInfo const>(colliding).type);
  return reg.get<CContactParams const>(collider).GetPenaltyThresholdDist(addPadding) +
      GetCollidingPadding(reg, colliding, collider);
}

// Expand a collider's bounding volume to include contact penalty falloff. Any point outside of this
// volume should receive zero contact penalty. Callers that test points rather than a padded
// colliding volume pass the colliding padding too (see GetCollidingPadding).
template <class ShapeT>
auto ExpandColliderBoundsForContact(
    ShapeT const& colliderBounds,
    ContactParams const& colliderContactParams,
    real collidingPadding = 0_r) {
  // Eroding collider bounds is not conservative when padding a rotated colliding volume, and it
  // inverts them past their extents.
  return ExpandShape(
      colliderBounds, Max(0_r, GetColliderPadding(colliderContactParams) + collidingPadding));
}

// Warn if an entity has moved outside of its own CConservativeStepBounds.
// If so, collision detection may be incorrect because CPotentialColliders may be incomplete.
void CheckConservativeStepBounds(entt::registry const& reg, entt::entity e);

/** @brief Build the dof-to-dof connectivity induced by contact between Actors.
 *
 * @param reg
 * @param actors Members of the compound entity.
 * @return The dof-to-dof connectivity from contact.
 */
template <int kBlockSize, bool kIsSync>
Graph<int, int> MakeContactGraph(entt::registry const& reg, Span<entt::entity const> actors);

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

// Flags the potential sync colliders, the colliders that some actor's
// CConservativePotentialColliders</*kIsSync*/ true> holds, so that their islands compute their
// contact bounds and update their mapped SDFs. UpdateConservativePotentialColliders calls it once
// it has emplaced their bounds; call it again after editing sync lists.
void FlagPotentialSyncColliders(entt::registry& reg);

// Call this at the beginning of each simulation step to update CConservativePotentialColliders for
// all actors. Must come AFTER CConservativeStepBounds has been updated.
void UpdateConservativePotentialColliders(entt::registry& reg);

// Returns the axis on which the centers of the finite boxes vary most, along which
// UpdateConservativePotentialColliders sweeps, or 0 (x) if no box is finite.
[[nodiscard]] size_t SelectSweepAxis(Span<Aabb const> bounds);

void InitializeOnce(entt::registry& reg);

} // namespace mochi::contact
