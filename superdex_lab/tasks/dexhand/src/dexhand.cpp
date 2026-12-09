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

#include <superdex_lab/tasks/dexhand.h>

#include "dexhand_components.h"
#include "dexhand_dexpbt.h"
#include "dexhand_grasp.h"
#include "dexhand_joint_terms.h"
#include "dexhand_rotation.h"
#include "dexhand_throw.h"

namespace superdex::lab {

void RegisterDexhandKinds(LabKinds& kinds) {
  RegisterDexhandComponents(kinds);
  RegisterDexhandJointTerms(kinds);
  RegisterDexhandRotationKinds(kinds);
  RegisterDexpbtKinds(kinds);
  RegisterDexhandGraspKinds(kinds);
  RegisterDexhandThrowKinds(kinds);
}

} // namespace superdex::lab
