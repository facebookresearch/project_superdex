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

namespace mochi {

// Enum to specify the target of a gradient, which could be the current state, the previous state,
// the increment of previous derived state, the current input, or the previous input. Let us define
// merit Psi, state q, and some other target variable x. When the assembly requests the gradient,
// GradTarget defines the variable for computing the gradient dPsi/dx. When the assembly requests
// the Hessian, GradTarget defines the variable for computing the mixed Hessian d2Psi/dqdx, i.e.,
// the gradient d(dPsi/dqT)/dx.
enum class GradTarget {
  Current = 0,
  Previous = 1,
  PreviousDelta = 2,
  CurrentInput = 3,
  PreviousInput = 4,
  Count = 5
};

// True if gradTarget is an input target (CurrentInput or PreviousInput).
[[nodiscard]] constexpr bool IsInputGradTarget(GradTarget gradTarget) {
  return gradTarget == GradTarget::CurrentInput || gradTarget == GradTarget::PreviousInput;
}

// Enum to specify the state dependencies of a function or piece of code, which could be only
// position (zero-order), velocity and possibly position (first-order), or acceleration and possibly
// velocity and position (second-order).
enum class StateDependency { ZeroOrder = 0, FirstOrder = 1, SecondOrder = 2 };

// True if a term with these dependencies contributes to the derivatives wrt gradTarget. The term
// must depend on the target's state order (Current 0, Previous 1, PreviousDelta 2) or higher. For
// an input target (CurrentInput 0, PreviousInput 1), it must also depend on the input.
[[nodiscard]] constexpr bool
IsAssemblyNeeded(StateDependency stateDependency, bool inputDependency, GradTarget gradTarget) {
  switch (gradTarget) {
    case GradTarget::Current:
      return true;
    case GradTarget::Previous:
      return stateDependency != StateDependency::ZeroOrder;
    case GradTarget::PreviousDelta:
      return stateDependency == StateDependency::SecondOrder;
    case GradTarget::CurrentInput:
      return inputDependency;
    case GradTarget::PreviousInput:
      return inputDependency && stateDependency != StateDependency::ZeroOrder;
    case GradTarget::Count: // Not a grad target.
      break;
  }
  return false;
}
} // namespace mochi
