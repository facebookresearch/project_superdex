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

#include <mochi_core/articulated_body/articulated_body.h>
#include <mochi_core/linear_algebra/krylov_interop.h>
#include <mochi_core/linear_algebra/matrix_operations.h>
#include <mochi_core/memory/filo_allocator.h>
#include <mochi_core/utils/array_utils.h>
#include <mochi_core/utils/dtransform.h>
#include <mochi_core/utils/lie.h>
#include <mochi_core/utils/rigid_body_utils.h>
#include <mochi_core/utils/rodrigues_utils.h>
#include <mochi_core/utils/sparsity_utils.h>

#include <algorithm>
#include <functional>
#include <limits>
#include <numeric>

// TODO[T217402682]
#if MOCHI_COMPILER_GCC
MOCHI_WARNING_IGNORE_GCC_CLANG(GCC diagnostic ignored "-Wstringop-overread")
#endif

namespace mochi {

// Writes the columns of the link's own joint, which are the trailing ones of the link's block.
static void SetJacobianSelfBlock(
    Span<TransformRT const> linkTransforms,
    Span<TransformRT const> jointTransforms,
    Span<ArticulatedRestTransform const> restTransforms,
    TransformRT const& worldFromRoot,
    int link,
    Real3 const& jointAxis,
    ArticulatedDofInfo const& dofInfo,
    int parent,
    RowMatrixView<real, RigidSize::kDAll> outLinkBlock) {
  // Skip if the joint has no DoFs, i.e., it is a hard joint
  if (dofInfo.GetSize() == 0) {
    return;
  }

  // Common link-joint Jacobian (dTLinkdTJoint = dRLinkdRJoint)
  Quaternion const& qOuter = restTransforms[link].parentFromOuter.GetRotation();
  Quaternion const& qParent = (parent != -1 ? linkTransforms[parent] : worldFromRoot).GetRotation();
  auto dXLinkdXJoint = ToVMatrix3x3(qParent * qOuter);

  // Set translation Jacobians. Joint translation affects only link translation.
  int const jointTransSize = dofInfo.transSize;
  int const jointTransCol = outLinkBlock.Cols() - dofInfo.GetSize();
  if (jointTransSize == 1) {
    outLinkBlock.Block<3, 1>(0, jointTransCol, 3, 1) =
        AsColumnVectorView<3>(DotMatVec3x3(dXLinkdXJoint, ToSimd(jointAxis)));
    outLinkBlock.Block<3, 1>(RigidSize::kDTrans, jointTransCol, 3, 1).SetZero();
  } else if (jointTransSize == 3) {
    outLinkBlock.Block<3, 3>(0, jointTransCol, 3, 3) = AsMatrixView(dXLinkdXJoint);
    outLinkBlock.Block<3, 3>(RigidSize::kDTrans, jointTransCol, 3, 3).SetZero();
  } else {
    MOCHI_ASSERT_VERBOSE(jointTransSize == 0, "Unexpected joint translation size");
  }

  int const jointRotSize = dofInfo.rotSize;
  if (jointRotSize <= 0) {
    return;
  }

  // Link-joint Jacobian dTLinkdRJoint
  Quaternion const& qJoint = jointTransforms[link].GetRotation();
  Vec4r tInner = restTransforms[link].innerFromBone.VGetTranslation();
  auto dTLinkdRJoint = Dot3x3(dXLinkdXJoint, lie::DMultRotVecDRot(qJoint * tInner));

  // Set rotation Jacobians. Joint rotation affects both link translation and rotation.
  int const jointRotCol = jointTransCol + jointTransSize;
  if (jointRotSize == 1) {
    outLinkBlock.Block<3, 1>(0, jointRotCol, 3, 1) =
        AsColumnVectorView<3>(DotMatVec3x3(dTLinkdRJoint, ToSimd(jointAxis)));
    outLinkBlock.Block<3, 1>(RigidSize::kDTrans, jointRotCol, 3, 1) =
        AsColumnVectorView<3>(DotMatVec3x3(dXLinkdXJoint, ToSimd(jointAxis)));
  } else {
    MOCHI_ASSERT_VERBOSE(jointRotSize == 3, "Unexpected joint rotation size");
    outLinkBlock.Block<3, 3>(0, jointRotCol, 3, 3) = AsMatrixView(dTLinkdRJoint);
    outLinkBlock.Block<3, 3>(RigidSize::kDTrans, jointRotCol, 3, 3) = AsMatrixView(dXLinkdXJoint);
  }
}

// Writes the columns of the parent's DoFs, which are the leading ones of the link's block. A
// rotation of the parent also translates the link, through the lever arm between their centers of
// mass.
static void PropagateParentBlock(
    VMatrix3x3r const& dTLinkdRParent,
    int numParentCols,
    real const* MOCHI_RESTRICT parentValues,
    int numLinkCols,
    real* MOCHI_RESTRICT outLinkValues) {
  RowMatrixView<real const, RigidSize::kDAll> const parentBlock(
      parentValues, RigidSize::kDAll, numParentCols);
  RowMatrixView<real, RigidSize::kDAll> outLinkBlock(outLinkValues, RigidSize::kDAll, numLinkCols);
  for (int col = 0; col < numParentCols; ++col) {
    for (int row = 0; row < RigidSize::kDTrans; ++row) {
      outLinkBlock(row, col) = parentBlock(row, col) +
          (dTLinkdRParent[row][0] * parentBlock(RigidSize::kDTrans, col) +
           dTLinkdRParent[row][1] * parentBlock(RigidSize::kDTrans + 1, col) +
           dTLinkdRParent[row][2] * parentBlock(RigidSize::kDTrans + 2, col));
    }
    for (int row = RigidSize::kDTrans; row < RigidSize::kDAll; ++row) {
      outLinkBlock(row, col) = parentBlock(row, col);
    }
  }
}

ArticulatedJacobian::ArticulatedJacobian(
    Span<int const> parents,
    Span<ArticulatedDofInfo const> dofInfo)
    : _parents(parents), _dofInfo(dofInfo.subspan(0, parents.size())) {
  MOCHI_ASSERT_VERBOSE(
      articulated::GetReducedDofsSize(dofInfo.subspan(NumLinks())) == 0,
      "Only the joints of the links may have DoFs.");
  _offsets.reserve(NumLinks() + 1);
  _offsets.push_back(0);
  for (int link = 0; link < NumLinks(); ++link) {
    int const parent = _parents[link];
    ArticulatedDofInfo const& joint = _dofInfo[link];
    MOCHI_ASSERT_VERBOSE(parent >= -1 && parent < link, "Links must be sorted parents first.");
    MOCHI_ASSERT_VERBOSE(joint.offset == _numDofs, "Joint DoFs must be laid out in link order.");

    // The link's list is its parent's, then its joint's DoFs.
    int const parentBegin = parent >= 0 ? _offsets[parent] : 0;
    int const parentEnd = parent >= 0 ? _offsets[parent + 1] : 0;
    int const begin = isize(_dofs);
    _dofs.resize_noinit(begin + (parentEnd - parentBegin) + joint.GetSize());
    int* const jointDofs =
        std::copy(_dofs.begin() + parentBegin, _dofs.begin() + parentEnd, _dofs.begin() + begin);
    std::iota(jointDofs, _dofs.end(), joint.offset);
    _offsets.push_back(isize(_dofs));
    _numDofs += joint.GetSize();
  }
  _values.resize_noinit(RigidSize::kDAll * isize(_dofs));
  _leverArms.resize_noinit(NumLinks());
}

void ArticulatedJacobian::Update(
    Span<Real3 const> jointAxes,
    Span<ArticulatedRestTransform const> restTransforms,
    TransformRT const& worldFromRoot,
    Span<TransformRT const> jointTransforms,
    Span<TransformRT const> linkTransforms) {
  int const numLinks = NumLinks();
  MOCHI_ASSERT_VERBOSE(
      isize(jointAxes) >= numLinks && isize(restTransforms) >= numLinks &&
          isize(jointTransforms) == numLinks && isize(linkTransforms) == numLinks,
      "Inconsistent sizes.");
  for (int link = 0; link < numLinks; ++link) {
    int const begin = _offsets[link];
    RowMatrixView<real, RigidSize::kDAll> linkBlock(
        _values.data() + RigidSize::kDAll * begin, RigidSize::kDAll, _offsets[link + 1] - begin);
    int const parent = _parents[link];
    if (parent >= 0) {
      _leverArms[link] =
          linkTransforms[link].VGetTranslation() - linkTransforms[parent].VGetTranslation();
      RowMatrixView<real const, RigidSize::kDAll> const parentBlock = Link(parent).block;
      PropagateParentBlock(
          lie::DMultRotVecDRot(_leverArms[link]),
          parentBlock.Cols(),
          parentBlock.Data(),
          linkBlock.Cols(),
          linkBlock.Data());
    }
    SetJacobianSelfBlock(
        linkTransforms,
        jointTransforms,
        restTransforms,
        worldFromRoot,
        link,
        jointAxes[link],
        _dofInfo[link],
        parent,
        linkBlock);
  }
}

void ArticulatedJacobian::Apply(
    ColumnVectorView<real const> reduced,
    ColumnVectorView<real> outFull) const {
  MOCHI_ASSERT_VERBOSE(reduced.Rows() == NumDofs(), "Invalid reduced size.");
  MOCHI_ASSERT_VERBOSE(outFull.Rows() == RigidSize::kDAll * NumLinks(), "Invalid full size.");
  MOCHI_ASSERT_VERBOSE(
      !krylov::HasOverlap(reduced.data(), reduced.Rows(), outFull.data(), outFull.Rows()),
      "Arguments must not alias.");
  for (int link = 0; link < NumLinks(); ++link) {
    auto const [block, dofs] = Link(link);
    for (int row = 0; row < RigidSize::kDAll; ++row) {
      real value = 0_r;
      for (int col = 0; col < isize(dofs); ++col) {
        value += block(row, col) * reduced[dofs[col]];
      }
      outFull[RigidSize::kDAll * link + row] = value;
    }
  }
}

void ArticulatedJacobian::AddTransposeProduct(
    ColumnVectorView<real const> full,
    ColumnVectorView<real> inOutReduced,
    ColumnVectorView<real> outSubtree) const {
  int const numLinks = NumLinks();
  bool const useLocal = outSubtree.Rows() == 0;
  MOCHI_ASSERT_VERBOSE(full.Rows() == RigidSize::kDAll * numLinks, "Invalid full size.");
  MOCHI_ASSERT_VERBOSE(inOutReduced.Rows() == NumDofs(), "Invalid reduced size.");
  MOCHI_ASSERT_VERBOSE(
      useLocal || outSubtree.Rows() == RigidSize::kDAll * numLinks, "Invalid subtree size.");
  MOCHI_ASSERT_VERBOSE(
      !krylov::HasOverlap(full.data(), full.Rows(), inOutReduced.data(), inOutReduced.Rows()) &&
          !krylov::HasOverlap(outSubtree.data(), outSubtree.Rows(), full.data(), full.Rows()) &&
          !krylov::HasOverlap(
              outSubtree.data(), outSubtree.Rows(), inOutReduced.data(), inOutReduced.Rows()),
      "Arguments must not alias.");

  // Stack memory for 100 links.
  MOCHI_FILO_STACK_ALLOCATOR(allocator, 100 * RigidSize::kDAll * sizeof(real));
  ColumnVector<real> localSubtree(useLocal ? full.Rows() : 0, &allocator);
  ColumnVectorView<real> subtree = useLocal ? AsView(localSubtree) : outSubtree;
  subtree = full;

  for (int link = numLinks - 1; link >= 0; --link) {
    ArticulatedDofInfo const& joint = _dofInfo[link];
    int const linkOffset = RigidSize::kDAll * link;
    int const jointDofCount = joint.GetSize();
    if (jointDofCount > 0) {
      // The joint's own DoFs are the trailing columns of the link's block.
      inOutReduced.MiddleRows(joint.offset, jointDofCount) +=
          Link(link).block.RightCols(jointDofCount).Transpose() *
          subtree.MiddleRows<RigidSize::kDAll>(linkOffset, RigidSize::kDAll);
    }

    int const parent = _parents[link];
    if (parent < 0) {
      continue;
    }
    int const parentOffset = RigidSize::kDAll * parent;
    Vec4r const force = Load<RigidSize::kDTrans, Vec4r>(&subtree[linkOffset]);
    Vec4r const torque = Load<RigidSize::kDRot, Vec4r>(&subtree[linkOffset + RigidSize::kDTrans]);
    Vec4r const torqueAboutParent = torque + Cross3(_leverArms[link], force);
    subtree.MiddleRows<RigidSize::kDTrans>(parentOffset, RigidSize::kDTrans) +=
        AsColumnVectorView<3>(force);
    subtree.MiddleRows<RigidSize::kDRot>(parentOffset + RigidSize::kDTrans, RigidSize::kDRot) +=
        AsColumnVectorView<3>(torqueAboutParent);
  }
}

void ArticulatedJacobian::AddLinkTransposeProduct(
    int link,
    ColumnVectorView<real const, RigidSize::kDAll> linkFull,
    ColumnVectorView<real> inOutReduced) const {
  MOCHI_ASSERT_VERBOSE(inOutReduced.Rows() == NumDofs(), "Invalid reduced size.");
  MOCHI_ASSERT_VERBOSE(
      !krylov::HasOverlap(
          linkFull.data(), RigidSize::kDAll, inOutReduced.data(), inOutReduced.Rows()),
      "Arguments must not alias.");
  auto const [block, dofs] = Link(link);
  for (int col = 0; col < isize(dofs); ++col) {
    inOutReduced[dofs[col]] += block.Col(col).Dot(linkFull);
  }
}

void ArticulatedJacobian::ToDense(RowMatrixView<real> out) const {
  MOCHI_ASSERT_VERBOSE(out.Rows() == RigidSize::kDAll * NumLinks(), "Invalid number of rows.");
  for (int link = 0; link < NumLinks(); ++link) {
    LinkToDense(link, out.MiddleRows<RigidSize::kDAll>(RigidSize::kDAll * link, RigidSize::kDAll));
  }
}

void ArticulatedJacobian::LinkToDense(int link, RowMatrixView<real, RigidSize::kDAll> out) const {
  MOCHI_ASSERT_VERBOSE(out.Cols() == NumDofs(), "Invalid number of columns.");
  out.SetZero();
  auto const [block, dofs] = Link(link);
  for (int row = 0; row < RigidSize::kDAll; ++row) {
    for (int col = 0; col < isize(dofs); ++col) {
      out(row, dofs[col]) = block(row, col);
    }
  }
}

} // namespace mochi

namespace mochi::articulated {

int GetReducedPoseSize(Span<ArticulatedPoseInfo const> poseInfo) {
  int size = 0;
  for (auto info : poseInfo) {
    size += info.GetSize();
  }
  return size;
}

int GetReducedDofsSize(Span<ArticulatedDofInfo const> dofInfo) {
  int size = 0;
  for (auto info : dofInfo) {
    size += info.GetSize();
  }
  return size;
}

void TransportInputOfLieJacobian(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedDofInfo const> dofInfo,
    ColumnVectorView<real const> u,
    RowMatrixView<real> outJacobian) {
  MOCHI_ASSERT_VERBOSE(u.Rows() == GetReducedDofsSize(dofInfo), "Invalid u size.");
  MOCHI_ASSERT_VERBOSE(outJacobian.Cols() == GetReducedDofsSize(dofInfo), "Invalid Jacobian size.");
  for (int joint = 0; joint < isize(jointTypes); ++joint) {
    // We only need to transport the rotation Jacobian of free and spherical joints
    if (jointTypes[joint] != ArticulatedJointType::Free &&
        jointTypes[joint] != ArticulatedJointType::Spherical) {
      continue; // Nothing to do
    }

    // Determine the rotation vector and the columns to transport
    int const dofOffset = dofInfo[joint].GetRotOffset();
    TransportInputOfLieJacobian(
        Load<RigidSize::kDRot, Vec4r>(u.data() + dofOffset),
        outJacobian.MiddleCols<RigidSize::kDRot>(dofOffset, RigidSize::kDRot));
  }
}

void InverseTransportInputOfLieJacobian(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedDofInfo const> dofInfo,
    ColumnVectorView<real const> u,
    RowMatrixView<real> outJacobian) {
  MOCHI_ASSERT_VERBOSE(u.Rows() == GetReducedDofsSize(dofInfo), "Invalid u size.");
  MOCHI_ASSERT_VERBOSE(outJacobian.Cols() == GetReducedDofsSize(dofInfo), "Invalid Jacobian size.");
  for (int joint = 0; joint < isize(jointTypes); ++joint) {
    if (jointTypes[joint] != ArticulatedJointType::Free &&
        jointTypes[joint] != ArticulatedJointType::Spherical) {
      continue;
    }

    int const dofOffset = dofInfo[joint].GetRotOffset();
    InverseTransportInputOfLieJacobian(
        Load<RigidSize::kDRot, Vec4r>(u.data() + dofOffset),
        outJacobian.MiddleCols<RigidSize::kDRot>(dofOffset, RigidSize::kDRot));
  }
}

void ChainFiniteRotationStepGradientToJointVelocities(
    Span<ArticulatedDofInfo const> dofInfo,
    Span<RigidBodyVel const> jointVelocities,
    real dt,
    ColumnVectorView<real> outGradient) {
  MOCHI_ASSERT_VERBOSE(isize(jointVelocities) == isize(dofInfo), "Invalid velocities size.");
  MOCHI_ASSERT_VERBOSE(outGradient.Rows() == GetReducedDofsSize(dofInfo), "Invalid gradient size.");
  for (int joint = 0; joint < isize(dofInfo); ++joint) {
    if (dofInfo[joint].rotSize == RigidSize::kDRot) {
      ChainFiniteRotationStepGradientToOmega(
          jointVelocities[joint],
          dt,
          MakeSpan(outGradient).subspan(dofInfo[joint].GetRotOffset(), RigidSize::kDRot));
    }
  }
}

void ChainJointVelocityGradientToFiniteRotationSteps(
    Span<ArticulatedDofInfo const> dofInfo,
    Span<RigidBodyVel const> jointVelocities,
    real dt,
    ColumnVectorView<real> outGradient) {
  MOCHI_ASSERT_VERBOSE(isize(jointVelocities) == isize(dofInfo), "Invalid velocities size.");
  MOCHI_ASSERT_VERBOSE(outGradient.Rows() == GetReducedDofsSize(dofInfo), "Invalid gradient size.");
  for (int joint = 0; joint < isize(dofInfo); ++joint) {
    if (dofInfo[joint].rotSize == RigidSize::kDRot) {
      ChainOmegaGradientToFiniteRotationStep(
          jointVelocities[joint],
          dt,
          MakeSpan(outGradient).subspan(dofInfo[joint].GetRotOffset(), RigidSize::kDRot));
    }
  }
}

void TransportOutputOfLieJacobian(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedDofInfo const> dofInfo,
    ColumnVectorView<real const> u,
    RowMatrixView<real> outJacobian) {
  MOCHI_ASSERT_VERBOSE(u.Rows() == GetReducedDofsSize(dofInfo), "Invalid u size.");
  MOCHI_ASSERT_VERBOSE(outJacobian.Rows() == GetReducedDofsSize(dofInfo), "Invalid Jacobian size.");
  for (int joint = 0; joint < isize(jointTypes); ++joint) {
    // We only need to transport the rotation Jacobian of free and spherical joints
    if (jointTypes[joint] != ArticulatedJointType::Free &&
        jointTypes[joint] != ArticulatedJointType::Spherical) {
      continue; // Nothing to do
    }

    // Determine the rotation vector and the rows to transport
    int const dofOffset = dofInfo[joint].GetRotOffset();
    TransportOutputOfLieJacobian(
        Load<RigidSize::kDRot, Vec4r>(u.data() + dofOffset),
        outJacobian.MiddleRows<RigidSize::kDRot>(dofOffset, RigidSize::kDRot));
  }
}

void TransportArticulatedGradientByRotationIncrement(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedDofInfo const> dofInfo,
    ColumnVectorView<real const> rotationIncrement,
    ColumnVectorView<real> outGradient) {
  MOCHI_ASSERT_VERBOSE(
      rotationIncrement.Rows() == GetReducedDofsSize(dofInfo), "Invalid increment size.");
  MOCHI_ASSERT_VERBOSE(outGradient.Rows() == rotationIncrement.Rows(), "Invalid gradient size.");
  for (int joint = 0; joint < isize(jointTypes); ++joint) {
    if (jointTypes[joint] != ArticulatedJointType::Free &&
        jointTypes[joint] != ArticulatedJointType::Spherical) {
      continue;
    }
    int const offset = dofInfo[joint].GetRotOffset();
    auto const rotation =
        Rodrigues(Load<RigidSize::kDRot, Vec4r>(rotationIncrement.data() + offset));
    auto const gradient = Load<RigidSize::kDRot, Vec4r>(outGradient.data() + offset);
    Store<RigidSize::kDRot>(outGradient.data() + offset, DotVecMat3x3(gradient, rotation));
  }
}

void ConvertExternalForcesToChartTerm(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedDofInfo const> dofInfo,
    ColumnVectorView<real const> delta,
    ColumnVectorView<real> outForces) {
  MOCHI_ASSERT_VERBOSE(delta.Rows() == GetReducedDofsSize(dofInfo), "Invalid increment size.");
  MOCHI_ASSERT_VERBOSE(outForces.Rows() == delta.Rows(), "Invalid force size.");
  for (int joint = 0; joint < isize(jointTypes); ++joint) {
    auto const& info = dofInfo[joint];
    if (jointTypes[joint] != ArticulatedJointType::Free &&
        jointTypes[joint] != ArticulatedJointType::Spherical) {
      outForces.MiddleRows(info.offset, info.GetSize()).SetZero();
      continue;
    }
    if (jointTypes[joint] == ArticulatedJointType::Free) {
      outForces.MiddleRows<RigidSize::kDTrans>(info.GetTransOffset(), RigidSize::kDTrans).SetZero();
    }
    int const offset = info.GetRotOffset();
    ConvertTorqueToChartTerm(
        Load<RigidSize::kDRot, Vec4r>(delta.data() + offset),
        Span(outForces.data() + offset, RigidSize::kDRot));
  }
}

void ChainArticulatedGradientDDeltaDOld(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedDofInfo const> dofInfo,
    Span<ArticulatedPoseInfo const> poseInfo,
    ColumnVectorView<real const> qNew,
    ColumnVectorView<real const> qOld,
    ColumnVectorView<real> inOutGrad) {
  MOCHI_ASSERT_VERBOSE(qNew.Rows() == GetReducedPoseSize(poseInfo), "Invalid pose size.");
  MOCHI_ASSERT_VERBOSE(qOld.Rows() == qNew.Rows(), "Invalid pose size.");
  MOCHI_ASSERT_VERBOSE(inOutGrad.Rows() == GetReducedDofsSize(dofInfo), "Invalid gradient size.");
  // Change the sign of the full gradient, which addresses translation and revolute dofs.
  inOutGrad *= -1_r;
  // Shift the rotation gradient of free and spherical joints
  for (int joint = 0; joint < isize(jointTypes); ++joint) {
    if (jointTypes[joint] != ArticulatedJointType::Free &&
        jointTypes[joint] != ArticulatedJointType::Spherical) {
      continue; // Nothing to do
    }

    // Fetch the rotations and the gradient to shift (which is negated)
    Quaternion rotNew(Load<RigidSize::kRot, Vec4r>(&qNew[poseInfo[joint].GetRotOffset()]));
    Quaternion rotOld(Load<RigidSize::kRot, Vec4r>(&qOld[poseInfo[joint].GetRotOffset()]));
    Vec4r grad = -Load<RigidSize::kDRot, Vec4r>(&inOutGrad[dofInfo[joint].GetRotOffset()]);
    ChainRotationGradientDDeltaDOld(rotNew, rotOld, grad);
    Store<RigidSize::kDRot>(&inOutGrad[dofInfo[joint].GetRotOffset()], grad);
  }
}

void ConvertPoseToDofs(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedDofInfo const> dofInfo,
    Span<ArticulatedPoseInfo const> poseInfo,
    ColumnVectorView<real const> pose,
    ColumnVectorView<real> outDofs) {
  MOCHI_ASSERT_VERBOSE(pose.Rows() == GetReducedPoseSize(poseInfo), "Invalid pose size.");
  MOCHI_ASSERT_VERBOSE(outDofs.Rows() == GetReducedDofsSize(dofInfo), "Invalid dofs size.");
  for (int i = 0; i < isize(jointTypes); ++i) {
    switch (jointTypes[i]) {
      case ArticulatedJointType::Free: {
        auto translation = Load<Vec4r>(&pose[poseInfo[i].GetTransOffset()]);
        Store(&outDofs[dofInfo[i].GetTransOffset()], translation);
      }
        [[fallthrough]];
      case ArticulatedJointType::Spherical: {
        auto quaternion =
            Quaternion(Load<RigidSize::kRot, Vec4r>(&pose[poseInfo[i].GetRotOffset()]));
        auto rotVector = quaternion.VToRotationVector();
        Store<RigidSize::kDRot>(&outDofs[dofInfo[i].GetRotOffset()], rotVector);
      } break;
      case ArticulatedJointType::Prismatic:
      case ArticulatedJointType::Revolute: {
        outDofs[dofInfo[i].offset] = pose[poseInfo[i].offset];
      } break;
      default:
        AssertJointTypeCount<6>();
    }
  }
}

void ConvertDofsToPose(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedDofInfo const> dofInfo,
    Span<ArticulatedPoseInfo const> poseInfo,
    ColumnVectorView<real const> dofs,
    ColumnVectorView<real> outPose) {
  MOCHI_ASSERT_VERBOSE(dofs.Rows() == GetReducedDofsSize(dofInfo), "Invalid dofs size.");
  MOCHI_ASSERT_VERBOSE(outPose.Rows() == GetReducedPoseSize(poseInfo), "Invalid pose size.");
  for (int i = 0; i < isize(jointTypes); ++i) {
    switch (jointTypes[i]) {
      case ArticulatedJointType::Free: {
        auto translation = Load<Vec4r>(&dofs[dofInfo[i].GetTransOffset()]);
        Store(&outPose[poseInfo[i].GetTransOffset()], translation);
      }
        [[fallthrough]];
      case ArticulatedJointType::Spherical: {
        auto rotVector = Load<RigidSize::kDRot, Vec4r>(&dofs[dofInfo[i].GetRotOffset()]);
        auto quaternion = Quaternion::FromRotationVector(rotVector);
        Store<RigidSize::kRot>(&outPose[poseInfo[i].GetRotOffset()], quaternion.data);
      } break;
      case ArticulatedJointType::Prismatic:
      case ArticulatedJointType::Revolute: {
        outPose[poseInfo[i].offset] = dofs[dofInfo[i].offset];
      } break;
      default:
        AssertJointTypeCount<6>();
    }
  }
}

void ConvertDofFlagsToPoseFlags(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedDofInfo const> dofInfo,
    Span<ArticulatedPoseInfo const> poseInfo,
    Span<bool const> dofs,
    Span<bool> outPose) {
  MOCHI_ASSERT_VERBOSE(isize(dofs) == GetReducedDofsSize(dofInfo), "Invalid dofs size.");
  MOCHI_ASSERT_VERBOSE(isize(outPose) == GetReducedPoseSize(poseInfo), "Invalid pose size.");
  for (int i = 0; i < isize(jointTypes); ++i) {
    switch (jointTypes[i]) {
      case ArticulatedJointType::Free: {
        // Copy translation indices
        int const src = dofInfo[i].GetTransOffset();
        int const dst = poseInfo[i].GetTransOffset();
        std::copy(&dofs[src], &dofs[src] + RigidSize::kDTrans, &outPose[dst]);
      }
        [[fallthrough]];
      case ArticulatedJointType::Spherical: {
        // Set rotation indices
        int const src = dofInfo[i].GetRotOffset();
        int const dst = poseInfo[i].GetRotOffset();
        MOCHI_ASSERT_VERBOSE(
            dofs[src] == dofs[src + 1] && dofs[src] == dofs[src + 2],
            "Rotation indices must be all or none");
        std::fill(&outPose[dst], &outPose[dst] + RigidSize::kRot, dofs[src]);
      } break;
      case ArticulatedJointType::Prismatic:
      case ArticulatedJointType::Revolute: {
        outPose[poseInfo[i].offset] = dofs[dofInfo[i].offset];
      } break;
      default:
        AssertJointTypeCount<6>();
    }
  }
}

void ReducedPoseDistance(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedPoseInfo const> poseInfo,
    ColumnVectorView<real const> poseA,
    ColumnVectorView<real const> poseB,
    Span<real> outTransDistances,
    Span<real> outRotDistances) {
  MOCHI_ASSERT_VERBOSE(poseA.Rows() == poseB.Rows(), "Inconsistent sizes.");
  MOCHI_ASSERT_VERBOSE(poseA.Rows() == GetReducedPoseSize(poseInfo), "Invalid reduced pose size.");
  MOCHI_ASSERT_VERBOSE(outTransDistances.size() == jointTypes.size(), "Invalid output size.");
  MOCHI_ASSERT_VERBOSE(outRotDistances.size() == jointTypes.size(), "Invalid output size.");

  for (int i = 0; i < isize(jointTypes); ++i) {
    auto const& jp = poseInfo[i];

    outTransDistances[i] = 0_r;
    outRotDistances[i] = 0_r;

    switch (jointTypes[i]) {
      case ArticulatedJointType::Free: {
        auto const startPosition = Load<RigidSize::kTrans, Vec4r>(&poseA[jp.GetTransOffset()]);
        auto const endPosition = Load<RigidSize::kTrans, Vec4r>(&poseB[jp.GetTransOffset()]);
        outTransDistances[i] = Norm<3>(endPosition - startPosition);
        [[fallthrough]];
      }
      case ArticulatedJointType::Spherical: {
        auto const startRotation =
            Quaternion(Load<RigidSize::kRot, Vec4r>(&poseA[jp.GetRotOffset()]));
        auto const endRotation =
            Quaternion(Load<RigidSize::kRot, Vec4r>(&poseB[jp.GetRotOffset()]));
        outRotDistances[i] = (endRotation * startRotation.GetConjugate()).GetAngle();
        break;
      }
      case ArticulatedJointType::Revolute: {
        auto const startAngle = poseA[jp.GetRotOffset()];
        auto const endAngle = poseB[jp.GetRotOffset()];
        outRotDistances[i] = Abs(endAngle - startAngle);
        break;
      }
      case ArticulatedJointType::Prismatic: {
        auto const startDistance = poseA[jp.GetTransOffset()];
        auto const endDistance = poseB[jp.GetTransOffset()];
        outTransDistances[i] = Abs(endDistance - startDistance);
        break;
      }
      case ArticulatedJointType::Hard:
      case ArticulatedJointType::Cycle: {
        // Nothing to do.
        break;
      }
      default:
        AssertJointTypeCount<6>();
    }
  }
}

void AddLieDeltaToReducedPose(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedDofInfo const> dofInfo,
    Span<ArticulatedPoseInfo const> poseInfo,
    ColumnVectorView<real const> pose,
    ColumnVectorView<real const> delta,
    ColumnVectorView<real> outPose) {
  MOCHI_ASSERT_VERBOSE(pose.Rows() == outPose.Rows(), "Inconsistent sizes.");
  MOCHI_ASSERT_VERBOSE(delta.Rows() == GetReducedDofsSize(dofInfo), "Inconsistent sizes.");

  for (int i = 0; i < isize(jointTypes); ++i) {
    auto const& jp = poseInfo[i];
    auto const& jd = dofInfo[i];
    MOCHI_ASSERT_VERBOSE(jp.offset + jp.GetSize() <= pose.Rows(), "Inconsistent sizes.");
    MOCHI_ASSERT_VERBOSE(jd.offset + jd.GetSize() <= delta.Rows(), "Inconsistent sizes.");
    switch (jointTypes[i]) {
      case ArticulatedJointType::Free: {
        auto const pos = Load<Vec4r>(&pose[jp.GetTransOffset()]);
        auto const deltaPos = Load<Vec4r>(&delta[jd.GetTransOffset()]);
        // Do not store Vec4r[3], to allow "pose" and "outPose" to be the same container.
        Store<RigidSize::kTrans>(&outPose[jp.GetTransOffset()], pos + deltaPos);
        [[fallthrough]];
      }
      case ArticulatedJointType::Spherical: {
        auto const rot = Quaternion(Load<RigidSize::kRot, Vec4r>(&pose[jp.GetRotOffset()]));
        auto const deltaRot = Quaternion::FromRotationVector(
            Load<RigidSize::kDRot, Vec4r>(&delta[jd.GetRotOffset()]));
        Store<RigidSize::kRot>(&outPose[jp.GetRotOffset()], (deltaRot * rot).data);
        break;
      }
      case ArticulatedJointType::Prismatic:
      case ArticulatedJointType::Revolute: {
        outPose(jp.offset) = pose(jp.offset) + delta(jd.offset);
        break;
      }
      default:
        AssertJointTypeCount<6>();
    }
  }
}

static void ComputeTranslationDelta(
    int offsetIn,
    int offsetOut,
    ColumnVectorView<real const> start,
    ColumnVectorView<real const> end,
    ColumnVectorView<real> outDelta) {
  // Do not store Vec4r[3], to allow "outDelta" to be the same container as one of the inputs.
  auto xStart = Load<Vec4r>(&start[offsetIn]);
  auto xEnd = Load<Vec4r>(&end[offsetIn]);
  Store<RigidSize::kTrans>(&outDelta[offsetOut], xEnd - xStart);
}

static void ComputeRotationVectorDelta(
    int offsetIn,
    int offsetOut,
    ColumnVectorView<real const> start,
    ColumnVectorView<real const> end,
    ColumnVectorView<real> outDelta) {
  auto qStart = Quaternion(Load<RigidSize::kRot, Vec4r>(&start[offsetIn]));
  auto qEnd = Quaternion(Load<RigidSize::kRot, Vec4r>(&end[offsetIn]));
  Store<RigidSize::kDRot>(&outDelta[offsetOut], (qEnd * qStart.GetConjugate()).VToRotationVector());
}

void ComputeLieDeltaReducedPose(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedDofInfo const> dofInfo,
    Span<ArticulatedPoseInfo const> poseInfo,
    ColumnVectorView<real const> start,
    ColumnVectorView<real const> end,
    ColumnVectorView<real> outDelta) {
  MOCHI_ASSERT_VERBOSE(start.Rows() == GetReducedPoseSize(poseInfo), "Inconsistent sizes.");
  MOCHI_ASSERT_VERBOSE(end.Rows() == start.Rows(), "Inconsistent sizes.");
  MOCHI_ASSERT_VERBOSE(outDelta.Rows() == GetReducedDofsSize(dofInfo), "Inconsistent sizes.");

  for (int i = 0; i < isize(jointTypes); ++i) {
    auto const& jp = poseInfo[i];
    auto const& jd = dofInfo[i];
    MOCHI_ASSERT_VERBOSE(jp.offset + jp.GetSize() <= start.Rows(), "Inconsistent sizes.");
    MOCHI_ASSERT_VERBOSE(jd.offset + jd.GetSize() <= outDelta.Rows(), "Inconsistent sizes.");
    switch (jointTypes[i]) {
      case ArticulatedJointType::Free: {
        ComputeTranslationDelta(jp.GetTransOffset(), jd.GetTransOffset(), start, end, outDelta);
        [[fallthrough]];
      }
      case ArticulatedJointType::Spherical: {
        ComputeRotationVectorDelta(jp.GetRotOffset(), jd.GetRotOffset(), start, end, outDelta);
        break;
      }
      case ArticulatedJointType::Prismatic:
      case ArticulatedJointType::Revolute: {
        outDelta(jd.offset) = end(jp.offset) - start(jp.offset);
        break;
      }
      default:
        AssertJointTypeCount<6>();
    }
  }
}

void ComputeLieDeltaFullPose(
    ColumnVectorView<real const> start,
    ColumnVectorView<real const> end,
    ColumnVectorView<real> outDelta) {
  MOCHI_ASSERT_VERBOSE(start.Rows() % RigidSize::kAll == 0, "Inconsistent sizes.");
  int numLinks = start.Rows() / RigidSize::kAll;
  MOCHI_ASSERT_VERBOSE(end.Rows() == start.Rows(), "Inconsistent sizes.");
  MOCHI_ASSERT_VERBOSE(outDelta.Rows() / RigidSize::kDAll == numLinks, "Inconsistent sizes.");

  // Use difference for translations, and rotation composition for rotations.
  for (int i = 0, offsetIn = 0, offsetOut = 0; i < numLinks;
       ++i, offsetIn += RigidSize::kAll, offsetOut += RigidSize::kDAll) {
    ComputeTranslationDelta(offsetIn, offsetOut, start, end, outDelta);
    ComputeRotationVectorDelta(
        offsetIn + RigidSize::kTrans, offsetOut + RigidSize::kDTrans, start, end, outDelta);
  }
}

void ComputeTransformsFromReducedPose(
    Span<ArticulatedJointType const> jointTypes,
    Span<Real3 const> jointAxes,
    Span<ArticulatedPoseInfo const> poseInfo,
    Span<int const> parents,
    Span<ArticulatedRestTransform const> restTransforms,
    TransformRT const& worldFromRoot,
    ColumnVectorView<real const> reducedPose,
    Span<TransformRT> outJointTransforms,
    Span<TransformRT> outLinkTransforms) {
  internal::ComputeActiveJointTransforms(
      jointTypes, jointAxes, poseInfo, reducedPose, outJointTransforms);
  // ComputeWorldFromBone runs root-to-leaves, so it's safe to use the same container for
  // ComputeParentFromBone.
  internal::ComputeParentFromBone(restTransforms, outJointTransforms, outLinkTransforms);
  internal::ComputeWorldFromBone(parents, outLinkTransforms, worldFromRoot, outLinkTransforms);
}

void ComputeFullPose(
    Span<ArticulatedJointType const> jointTypes,
    Span<Real3 const> jointAxes,
    Span<ArticulatedPoseInfo const> poseInfo,
    Span<int const> parents,
    Span<ArticulatedRestTransform const> restTransforms,
    TransformRT const& worldFromRoot,
    ColumnVectorView<real const> reducedPose,
    Span<TransformRT> outJointTransforms,
    Span<TransformRT> outLinkTransforms,
    ColumnVectorView<real> outFullPose) {
  ComputeTransformsFromReducedPose(
      jointTypes,
      jointAxes,
      poseInfo,
      parents,
      restTransforms,
      worldFromRoot,
      reducedPose,
      outJointTransforms,
      outLinkTransforms);
  internal::ComputeFullPose(outLinkTransforms, outFullPose);
}

void ComputeJointTransformsFromLinkTransforms(
    Span<int const> parents,
    Span<ArticulatedRestTransform const> restTransforms,
    TransformRT const& worldFromRoot,
    Span<TransformRT const> worldFromBoneTransforms,
    Span<TransformRT> outJointTransforms) {
  // ComputeActiveJointTransforms iterates over joint-link pairs, so it's safe to use the same
  // container for ComputeParentFromBone.
  internal::ComputeParentFromBone(
      parents, worldFromBoneTransforms, worldFromRoot, outJointTransforms);
  internal::ComputeActiveJointTransforms(restTransforms, outJointTransforms, outJointTransforms);
}

void ComputeReducedPoseFromTransforms(
    Span<ArticulatedJointType const> jointTypes,
    Span<Real3 const> jointAxes,
    Span<ArticulatedPoseInfo const> poseInfo,
    Span<int const> parents,
    Span<ArticulatedRestTransform const> restTransforms,
    TransformRT const& worldFromRoot,
    Span<TransformRT const> worldFromBoneTransforms,
    Span<TransformRT> outJointTransforms,
    ColumnVectorView<real> outReducedPose) {
  ComputeJointTransformsFromLinkTransforms(
      parents, restTransforms, worldFromRoot, worldFromBoneTransforms, outJointTransforms);
  internal::ComputeReducedPose(jointTypes, jointAxes, poseInfo, outJointTransforms, outReducedPose);
}

void ComputeReducedPose(
    Span<ArticulatedJointType const> jointTypes,
    Span<Real3 const> jointAxes,
    Span<ArticulatedPoseInfo const> poseInfo,
    Span<int const> parents,
    Span<ArticulatedRestTransform const> restTransforms,
    TransformRT const& worldFromRoot,
    ColumnVectorView<real const> fullPose,
    Span<TransformRT> outJointTransforms,
    Span<TransformRT> outLinkTransforms,
    ColumnVectorView<real> outReducedPose) {
  internal::ComputeWorldFromBone(fullPose, outLinkTransforms);
  ComputeReducedPoseFromTransforms(
      jointTypes,
      jointAxes,
      poseInfo,
      parents,
      restTransforms,
      worldFromRoot,
      outLinkTransforms,
      outJointTransforms,
      outReducedPose);
}

RestTransformArray CreateRestTransforms(
    Span<Real3 const> comLocals,
    Span<int const> jointsChildLinks,
    Span<int const> jointsParentLinks,
    Span<TransformRT const> jointFromChildLink,
    Span<TransformRT const> parentLinkFromJoint) {
  int numJoints = isize(jointFromChildLink);
  RestTransformArray transforms;
  transforms.reserve(numJoints);
  for (int iJoint = 0; iJoint < numJoints; ++iJoint) {
    int const child = jointsChildLinks[iJoint];
    int const parent = jointsParentLinks[iJoint];

    // innerFromBone = jointFromChildLink * rootBoneFromComBone (pure translation)
    TransformRT const& jfc = jointFromChildLink[iJoint];
    TransformRT innerFromBone{jfc.GetRotation(), jfc.TransformPoint(comLocals[child])};

    // parentFromOuter = comParentFromRootParent (pure translation) * parentLinkFromJoint
    TransformRT const& plj = parentLinkFromJoint[iJoint];
    TransformRT parentFromOuter{
        plj.GetRotation(), plj.GetTranslation() - (parent >= 0 ? comLocals[parent] : Real3{})};

    transforms.emplace_back(innerFromBone, parentFromOuter);
  }
  return transforms;
}

TransformRT ComputeJointTransform(
    ColumnVectorView<real const> pose,
    ArticulatedJointType type,
    Real3 const& axis,
    ArticulatedPoseInfo const& poseInfo) {
  int offset = poseInfo.offset;
  MOCHI_ASSERT(poseInfo.GetSize() + offset <= pose.Rows(), "Invalid offset: out-of-bounds");
  switch (type) {
    case ArticulatedJointType::Free: {
      return TransformFromRawPose(pose.Slice<RigidSize::kAll>(offset, RigidSize::kAll));
    }
    case ArticulatedJointType::Revolute: {
      return TransformRT(Quaternion::FromAxisAngle(axis, pose[offset]));
    }
    case ArticulatedJointType::Prismatic: {
      return TransformRT(axis * pose[offset]);
    }
    case ArticulatedJointType::Hard: {
      return {};
    }
    case ArticulatedJointType::Spherical: {
      return TransformRT(Quaternion(Load<RigidSize::kRot, Vec4r>(&pose[offset])));
    }
    case ArticulatedJointType::Cycle: {
      MOCHI_ASSERT(false, "Cannot compute joint transforms for passive joints (cycles).");
      return {};
    }
    default:
      AssertJointTypeCount<6>();
  }
  return {};
}

// Angle α in [-π, π] of the rotation about the unit axis u closest to the rotation q in Frobenius
// norm. With q = (v, w) and s = u·v, tr(R(αu)^T R(q)) is A cos(α) + B sin(α) plus a constant, with
// A = w² - s² and B = 2ws (up to the common factor 2 |q|^-2), which peaks at α = atan2(B, A). A and
// B are quadratic in q, so α does not depend on the sign or the norm of q.
//
// At A = B = 0, i.e. s = w = 0 (q is a half turn about an axis orthogonal to u), all angles are
// equally close. Near it, the rounding error of q, about ε |q|, perturbs α by about
// ε |q| / sqrt(s² + w²). α is scaled by a smoothstep of (s² + w²) / (δ |q|)² below 1, which takes
// it continuously to 0 there. With δ = 1000 ε, the scaling only applies where rounding perturbs α
// by more than 1e-3 rad.
static real ComputeRevoluteAngle(Quaternion const& q, Real3 const& axis) {
  constexpr real kDegenerateBand = 1000_r * std::numeric_limits<real>::epsilon();
  real const w = q.data[3];
  real const s = Dot<3>(q.data, ToSimd(axis));
  real const angle = ATan2(2_r * w * s, (w - s) * (w + s));
  real const x = (w * w + s * s) / (Sqr(kDegenerateBand) * NormSqr(q));
  if (x >= 1_r) MOCHI_LIKELY {
    return angle;
  }
  return x * x * (3_r - 2_r * x) * angle;
}

void ComputeJointPose(
    ArticulatedJointType type,
    Real3 const& axis,
    ArticulatedPoseInfo const& poseInfo,
    TransformRT const& jointTransform,
    ColumnVectorView<real> outReducedPose) {
  int offset = poseInfo.offset;
  if (offset < 0) {
    MOCHI_ASSERT(
        type == ArticulatedJointType::Hard || type == ArticulatedJointType::Cycle,
        "Must be a hard or cycle joint");
    // Nothing to do, as this joint has no DoFs.
    return;
  }
  MOCHI_ASSERT(
      poseInfo.GetSize() + offset <= outReducedPose.Rows(), "Invalid offset: out-of-bounds");
  switch (type) {
    case ArticulatedJointType::Free: {
      TransformToRawPose(
          jointTransform, outReducedPose.Slice<RigidSize::kAll>(offset, RigidSize::kAll));
      return;
    }
    case ArticulatedJointType::Revolute: {
      outReducedPose[offset] = ComputeRevoluteAngle(jointTransform.GetRotation(), axis);
      return;
    }
    case ArticulatedJointType::Prismatic: {
      Vec4r trans = ToSimd(jointTransform.GetTranslation());
      outReducedPose[offset] = Dot(trans, ToSimd(axis));
      return;
    }
    case ArticulatedJointType::Spherical: {
      Store<RigidSize::kRot>(&outReducedPose[offset], jointTransform.GetRotation().data);
      return;
    }
    default:
      AssertJointTypeCount<6>();
  }
}

void NormalizeQuaternions(
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedPoseInfo const> poseInfo,
    ColumnVectorView<real> outReducedPose) {
  MOCHI_ASSERT_VERBOSE(outReducedPose.Rows() == GetReducedPoseSize(poseInfo), "Invalid size");
  for (int i = 0; i < isize(jointTypes); ++i) {
    if (jointTypes[i] == ArticulatedJointType::Free ||
        jointTypes[i] == ArticulatedJointType::Spherical) {
      int const offset = poseInfo[i].GetRotOffset();
      Quaternion q(Load<RigidSize::kRot, Vec4r>(&outReducedPose[offset]));
      Store<RigidSize::kRot>(&outReducedPose[offset], Normalize(q).data);
    }
  }
}

DynamicArray<std::pair<int, int>> CollectDefaultNoContactLinkPairs(
    Span<int const> parents,
    Span<ArticulatedJointType const> jointTypes,
    Span<ArticulatedCycleJoint const> cycles,
    Span<bool const> linkHasShape) {
  int const numLinks = isize(linkHasShape);
  MOCHI_ASSERT_VERBOSE(
      isize(parents) == numLinks && isize(jointTypes) == numLinks,
      "Expected one parent and one joint type per link.");
#if MOCHI_ASSERT_VERBOSE_ENABLED
  for (int i = 0; i < numLinks; ++i) {
    MOCHI_ASSERT_VERBOSE(
        parents[i] >= -1 && parents[i] < numLinks && parents[i] != i,
        "Parent link index out-of-range.");
  }
  for (ArticulatedCycleJoint const& cycle : cycles) {
    MOCHI_ASSERT_VERBOSE(
        cycle.child >= 0 && cycle.child < numLinks && cycle.parent >= 0 &&
            cycle.parent < numLinks && cycle.child != cycle.parent,
        "Cycle joint must join two different links.");
  }
#endif // MOCHI_ASSERT_VERBOSE_ENABLED

  // Graph of the links, with joints as edges
  struct Edge {
    int linkA{};
    int linkB{};
    bool isHard{};
  };
  DynamicArray<Edge> edges;
  edges.reserve(numLinks + cycles.size());
  DynamicArray<DynamicArray<int>> linkEdges(numLinks);
  auto addEdge = [&](int linkA, int linkB, bool isHard) {
    linkEdges[linkA].push_back(isize(edges));
    linkEdges[linkB].push_back(isize(edges));
    edges.push_back(Edge{.linkA = linkA, .linkB = linkB, .isHard = isHard});
  };
  for (int i = 0; i < numLinks; ++i) {
    if (parents[i] >= 0) {
      addEdge(i, parents[i], jointTypes[i] == ArticulatedJointType::Hard);
    }
  }
  for (ArticulatedCycleJoint const& cycle : cycles) {
    addEdge(cycle.child, cycle.parent, /*isHard*/ false);
  }

  // Pairs of links with shape where one reaches the other, directly or through hard edges or links
  // with no shape. Each pair is found from both links, and possibly through several edges.
  DynamicArray<std::pair<int, int>> pairs;
  pairs.reserve(2 * edges.size());
  DynamicArray<bool> expanded(numLinks, false);
  DynamicArray<int> cache;
  cache.reserve(numLinks);
  for (int i = 0; i < numLinks; ++i) {
    if (!linkHasShape[i]) {
      continue;
    }
    std::function<void(int)> dfsTraverse = [&](int current) {
      for (int const edge : linkEdges[current]) {
        int const neighbor = edges[edge].linkA == current ? edges[edge].linkB : edges[edge].linkA;
        if (neighbor != i && linkHasShape[neighbor]) {
          pairs.emplace_back(Min(i, neighbor), Max(i, neighbor));
        }

        // Continue traversal through hard edges or shapeless links. Expand each link once, whether
        // or not it was reached before, so the result does not depend on the visit order.
        if ((edges[edge].isHard || !linkHasShape[neighbor]) && !expanded[neighbor]) {
          expanded[neighbor] = true;
          cache.push_back(neighbor);
          dfsTraverse(neighbor);
        }
      }
    };
    expanded[i] = true;
    cache.push_back(i);
    dfsTraverse(i);
    for (int const j : cache) {
      expanded[j] = false;
    }
    cache.clear();
  }
  std::ranges::sort(pairs);
  auto const duplicates = std::ranges::unique(pairs);
  pairs.erase(duplicates.begin(), duplicates.end());
  return pairs;
}

/************************************************************************************************/
// Utility functions to convert between reduced pose, full pose and transforms
/************************************************************************************************/
namespace internal {

#define MOCHI_ASSERT_VERBOSE_SIZE_EQ(a, b) \
  MOCHI_ASSERT_VERBOSE((a).size() == (b).size(), "Size mismatch")
#define MOCHI_ASSERT_VERBOSE_SIZE_GE(a, b) \
  MOCHI_ASSERT_VERBOSE((a).size() >= (b).size(), "Size mismatch")

void ComputeActiveJointTransforms(
    Span<ArticulatedJointType const> jointTypes,
    Span<Real3 const> jointAxes,
    Span<ArticulatedPoseInfo const> poseInfo,
    ColumnVectorView<real const> reducedPose,
    Span<TransformRT> outJointTransforms) {
  MOCHI_ASSERT_VERBOSE_SIZE_GE(jointTypes, outJointTransforms);
  for (auto i = 0; i < isize(outJointTransforms); ++i) {
    outJointTransforms[i] =
        ComputeJointTransform(reducedPose, jointTypes[i], jointAxes[i], poseInfo[i]);
  }
}

void ComputeReducedPose(
    Span<ArticulatedJointType const> jointTypes,
    Span<Real3 const> jointAxes,
    Span<ArticulatedPoseInfo const> poseInfo,
    Span<TransformRT const> jointTransforms,
    ColumnVectorView<real> outReducedPose) {
  MOCHI_ASSERT_VERBOSE_SIZE_GE(jointTypes, jointTransforms);
  for (size_t i = 0; i < jointTransforms.size(); ++i) {
    ComputeJointPose(jointTypes[i], jointAxes[i], poseInfo[i], jointTransforms[i], outReducedPose);
  }
}

void ComputeParentFromBone(
    Span<ArticulatedRestTransform const> restTransforms,
    Span<TransformRT const> jointTransforms,
    Span<TransformRT> outParentFromBoneTransforms) {
  MOCHI_ASSERT_VERBOSE_SIZE_GE(restTransforms, jointTransforms);
  MOCHI_ASSERT_VERBOSE_SIZE_EQ(outParentFromBoneTransforms, jointTransforms);
  for (auto i = 0; i < jointTransforms.size(); ++i) {
    outParentFromBoneTransforms[i] =
        restTransforms[i].parentFromOuter * jointTransforms[i] * restTransforms[i].innerFromBone;
  }
}

void ComputeActiveJointTransforms(
    Span<ArticulatedRestTransform const> restTransforms,
    Span<TransformRT const> parentFromBoneTransforms,
    Span<TransformRT> outJointTransforms) {
  MOCHI_ASSERT_VERBOSE_SIZE_GE(restTransforms, parentFromBoneTransforms);
  MOCHI_ASSERT_VERBOSE_SIZE_EQ(outJointTransforms, parentFromBoneTransforms);
  for (auto i = 0; i < parentFromBoneTransforms.size(); ++i) {
    outJointTransforms[i] = restTransforms[i].outerFromParent * parentFromBoneTransforms[i] *
        restTransforms[i].boneFromInner;
  }
}

void ComputeWorldFromBone(
    Span<int const> parents,
    Span<TransformRT const> parentFromBoneTransforms,
    TransformRT const& worldFromRoot,
    Span<TransformRT> outWorldFromBoneTransforms) {
  MOCHI_ASSERT_VERBOSE_SIZE_EQ(parentFromBoneTransforms, parents);
  MOCHI_ASSERT_VERBOSE_SIZE_EQ(outWorldFromBoneTransforms, parents);
  for (auto i = 0; i < parents.size(); ++i) {
    int parentIdx = parents[i];
    if (parentIdx == -1) { // No parent node
      outWorldFromBoneTransforms[i] =
          NormalizeRotation(worldFromRoot * parentFromBoneTransforms[i]);
    } else {
      outWorldFromBoneTransforms[i] =
          NormalizeRotation(outWorldFromBoneTransforms[parentIdx] * parentFromBoneTransforms[i]);
    }
  }
}

void ComputeParentFromBone(
    Span<int const> parents,
    Span<TransformRT const> worldFromBoneTransforms,
    TransformRT const& worldFromRoot,
    Span<TransformRT> outParentFromBoneTransforms) {
  MOCHI_ASSERT_VERBOSE_SIZE_EQ(worldFromBoneTransforms, parents);
  MOCHI_ASSERT_VERBOSE_SIZE_EQ(outParentFromBoneTransforms, parents);
  auto rootFromWorld = Invert(worldFromRoot);
  for (auto i = 0; i < parents.size(); ++i) {
    int parentIdx = parents[i];
    if (parentIdx == -1) { // No parent node
      outParentFromBoneTransforms[i] = rootFromWorld * worldFromBoneTransforms[i];
    } else {
      outParentFromBoneTransforms[i] =
          Invert(worldFromBoneTransforms[parentIdx]) * worldFromBoneTransforms[i];
    }
  }
}

void ComputeFullPose(
    Span<TransformRT const> worldFromBoneTransforms,
    ColumnVectorView<real> outFullPose) {
  MOCHI_ASSERT_VERBOSE(
      RigidSize::kAll * isize(worldFromBoneTransforms) == outFullPose.Rows(),
      "Invalid size of full pose")
  int offset = 0;
  for (auto const& tx : worldFromBoneTransforms) {
    TransformToRawPose(tx, outFullPose.Slice<RigidSize::kAll>(offset, RigidSize::kAll));
    offset += RigidSize::kAll;
  }
}

void ComputeWorldFromBone(
    ColumnVectorView<real const> fullPose,
    Span<TransformRT> outWorldFromBoneTransforms) {
  MOCHI_ASSERT_VERBOSE(
      RigidSize::kAll * isize(outWorldFromBoneTransforms) == fullPose.Rows(),
      "Invalid size of full pose")
  int offset = 0;
  for (auto& tx : outWorldFromBoneTransforms) {
    tx = TransformFromRawPose(fullPose.Slice<RigidSize::kAll>(offset, RigidSize::kAll));
    offset += RigidSize::kAll;
  }
}

#undef MOCHI_ASSERT_VERBOSE_SIZE_EQ
#undef MOCHI_ASSERT_VERBOSE_SIZE_GE

} // namespace internal
} // namespace mochi::articulated
