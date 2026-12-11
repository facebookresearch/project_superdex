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

#include "SuperDexControllerPoseBlending.h"
#include "SuperDexControllerPoseSourceSettings.h"

#include "DetailWidgetRow.h"
#include "Framework/Notifications/NotificationManager.h"
#include "HAL/PlatformApplicationMisc.h"
#include "IDetailChildrenBuilder.h"
#include "IDetailPropertyRow.h"
#include "IPropertyTypeCustomization.h"
#include "IPropertyUtilities.h"
#include "MochiArticulationBase.h"
#include "Modules/ModuleManager.h"
#include "PropertyEditorModule.h"
#include "PropertyHandle.h"
#include "Widgets/Notifications/SNotificationList.h"

namespace {

/* The hand settings a pose is in (a LeftHand or RightHand property), and which hand. */
TSharedPtr<IPropertyHandle> FindHand(
    const TSharedRef<IPropertyHandle>& PoseHandle,
    ESuperDexHandedness& OutHandedness) {
  for (TSharedPtr<IPropertyHandle> Handle = PoseHandle->GetParentHandle(); Handle.IsValid();
       Handle = Handle->GetParentHandle()) {
    const FStructProperty* Property = CastField<FStructProperty>(Handle->GetProperty());
    if (Property != nullptr &&
        Property->Struct == FSuperDexControllerHandSettings::StaticStruct()) {
      OutHandedness = Property->GetFName() ==
              GET_MEMBER_NAME_CHECKED(FSuperDexControllerPoseSourceConfig, LeftHand)
          ? ESuperDexHandedness::Left
          : ESuperDexHandedness::Right;
      return Handle;
    }
  }
  return nullptr;
}

/* The DOFs of the bot of a hand, or none if it has no bot (or several objects are edited). */
TArray<FSuperDexBotDof> GetHandDofs(
    const TSharedPtr<IPropertyHandle>& HandHandle,
    const ESuperDexHandedness Handedness) {
  TArray<FSuperDexBotDof> Dofs;
  void* Data = nullptr;
  if (!HandHandle.IsValid() || HandHandle->GetValueData(Data) != FPropertyAccess::Success ||
      Data == nullptr) {
    return Dofs;
  }
  const UMochiArticulationBase* Bot =
      static_cast<const FSuperDexControllerHandSettings*>(Data)->GetBot(Handedness, /*bLoad=*/true);
  if (Bot != nullptr) {
    SuperDexControllerPose::ComputeBotDofs(*Bot, Dofs);
  }
  return Dofs;
}

/* Whether a pose has no file, so that its joint positions are its own (FilePathHandle: its path).
 */
bool HasNoFile(const TSharedPtr<IPropertyHandle>& FilePathHandle) {
  FString Path;
  return !FilePathHandle.IsValid() ||
      (FilePathHandle->GetValue(Path) == FPropertyAccess::Success && Path.IsEmpty());
}

void Notify(const FText& Message) {
  FNotificationInfo Info(Message);
  Info.ExpireDuration = 5.f;
  FSlateNotificationManager::Get().AddNotification(Info);
}

/* Copies a pose's joint positions (of the first object edited) as an array of numbers. */
void CopyJointPositions(const TSharedPtr<IPropertyHandle> JointsHandle) {
  TArray<void*> Data;
  JointsHandle->AccessRawData(Data);
  if (!Data.IsEmpty() && Data[0] != nullptr) {
    FPlatformApplicationMisc::ClipboardCopy(*SuperDexControllerPose::FormatJointPositions(
        *static_cast<const TArray<double>*>(Data[0])));
  }
}

/* Sets a pose's joint positions to the array of numbers on the clipboard, one per joint position.
 */
void PasteJointPositions(const TSharedPtr<IPropertyHandle> JointsHandle) {
  FString Clipboard;
  FPlatformApplicationMisc::ClipboardPaste(Clipboard);
  TArray<double> Positions;
  if (!SuperDexControllerPose::ParseJointPositions(Clipboard, Positions)) {
    Notify(
        FText::FromString(TEXT(
            "The clipboard holds no joint positions: copy an array of numbers, e.g. (0.1,0.2).")));
    return;
  }
  uint32 NumJoints = 0;
  JointsHandle->AsArray()->GetNumElements(NumJoints);
  if (NumJoints > 0 && Positions.Num() != static_cast<int32>(NumJoints)) {
    Notify(
        FText::FromString(
            FString::Printf(
                TEXT(
                    "The pose has %u joint positions, one per DOF of its bot; the clipboard holds %d."),
                NumJoints,
                Positions.Num())));
    return;
  }
  JointsHandle->SetValueFromFormattedString(
      SuperDexControllerPose::FormatJointPositions(Positions));
}

/**
 * Shows an FSuperDexControllerPose as its file and its joint positions, one row per DOF of the
 * hand's bot, labeled with the DOF's name: a fixed-size list, read-only while the pose has a file.
 * Copying the pose copies its joint positions alone, as the text of an array of numbers
 * (SuperDexControllerPose::FormatJointPositions), so that it pastes into a bot's joint position
 * array, and pasting such text sets them, unless the pose has a file.
 */
class FSuperDexControllerPoseCustomization : public IPropertyTypeCustomization {
 public:
  /** Makes a customization for one FSuperDexControllerPose property, for the property editor. */
  static TSharedRef<IPropertyTypeCustomization> MakeInstance() {
    return MakeShared<FSuperDexControllerPoseCustomization>();
  }

  /** Fills the pose's row: its name, and copy and paste of its joint positions. */
  virtual void CustomizeHeader(
      TSharedRef<IPropertyHandle> PropertyHandle,
      FDetailWidgetRow& HeaderRow,
      IPropertyTypeCustomizationUtils& CustomizationUtils) override {
    HeaderRow.NameContent()[PropertyHandle->CreatePropertyNameWidget()];

    // Copy and paste the pose as its joint positions alone, never into a pose with a file.
    const TSharedPtr<IPropertyHandle> JointsHandle = PropertyHandle->GetChildHandle(
        GET_MEMBER_NAME_CHECKED(FSuperDexControllerPose, JointPositions));
    const TSharedPtr<IPropertyHandle> FileHandle =
        PropertyHandle->GetChildHandle(GET_MEMBER_NAME_CHECKED(FSuperDexControllerPose, File));
    if (!JointsHandle.IsValid() || !JointsHandle->AsArray().IsValid() || !FileHandle.IsValid()) {
      return;
    }
    const TSharedPtr<IPropertyHandle> FilePathHandle =
        FileHandle->GetChildHandle(GET_MEMBER_NAME_CHECKED(FFilePath, FilePath));
    HeaderRow.CopyAction(FUIAction(
        FExecuteAction::CreateLambda([JointsHandle]() { CopyJointPositions(JointsHandle); })));
    HeaderRow.PasteAction(FUIAction(
        FExecuteAction::CreateLambda([JointsHandle]() { PasteJointPositions(JointsHandle); }),
        FCanExecuteAction::CreateLambda([FilePathHandle]() { return HasNoFile(FilePathHandle); })));
  }

  /** Adds the pose's file row and one row per joint position, labeled by DOF. */
  virtual void CustomizeChildren(
      TSharedRef<IPropertyHandle> PropertyHandle,
      IDetailChildrenBuilder& ChildBuilder,
      IPropertyTypeCustomizationUtils& CustomizationUtils) override {
    const TSharedPtr<IPropertyHandle> FileHandle =
        PropertyHandle->GetChildHandle(GET_MEMBER_NAME_CHECKED(FSuperDexControllerPose, File));
    const TSharedPtr<IPropertyHandle> JointsHandle = PropertyHandle->GetChildHandle(
        GET_MEMBER_NAME_CHECKED(FSuperDexControllerPose, JointPositions));
    if (!FileHandle.IsValid() || !JointsHandle.IsValid() || !JointsHandle->AsArray().IsValid()) {
      return;
    }
    const TWeakPtr<IPropertyUtilities> Utilities = CustomizationUtils.GetPropertyUtilities();
    const auto Refresh = FSimpleDelegate::CreateLambda([Utilities]() {
      if (const TSharedPtr<IPropertyUtilities> Pinned = Utilities.Pin()) {
        Pinned->ForceRefresh();
      }
    });

    // The file, which makes the joint positions read-only.
    ChildBuilder.AddProperty(FileHandle.ToSharedRef());
    const TSharedPtr<IPropertyHandle> FilePathHandle =
        FileHandle->GetChildHandle(GET_MEMBER_NAME_CHECKED(FFilePath, FilePath));
    const TAttribute<bool> Editable =
        TAttribute<bool>::CreateLambda([FilePathHandle]() { return HasNoFile(FilePathHandle); });
    FileHandle->SetOnChildPropertyValueChanged(Refresh);
    FileHandle->SetOnPropertyValueChanged(Refresh);

    // The joint positions, one per DOF of the hand's bot, by DOF name. Changing the bot relabels
    // them.
    ESuperDexHandedness Handedness = ESuperDexHandedness::Right;
    const TSharedPtr<IPropertyHandle> HandHandle = FindHand(PropertyHandle, Handedness);
    const TArray<FSuperDexBotDof> Dofs = GetHandDofs(HandHandle, Handedness);
    if (HandHandle.IsValid()) {
      for (const FName Name :
           {GET_MEMBER_NAME_CHECKED(FSuperDexControllerHandSettings, BotType),
            GET_MEMBER_NAME_CHECKED(FSuperDexControllerHandSettings, Bot)}) {
        if (const TSharedPtr<IPropertyHandle> BotHandle = HandHandle->GetChildHandle(Name)) {
          BotHandle->SetOnPropertyValueChanged(Refresh);
        }
      }
    }
    const TSharedPtr<IPropertyHandleArray> Joints = JointsHandle->AsArray();
    Joints->SetOnNumElementsChanged(Refresh);
    uint32 NumJoints = 0;
    Joints->GetNumElements(NumJoints);
    for (uint32 Index = 0; Index < NumJoints; ++Index) {
      const TSharedRef<IPropertyHandle> Element = Joints->GetElement(Index);
      IDetailPropertyRow& Row = ChildBuilder.AddProperty(Element);
      Row.ShowPropertyButtons(false);
      Row.IsEnabled(Editable);
      if (Dofs.IsValidIndex(Index)) {
        const FSuperDexBotDof& Dof = Dofs[Index];
        Row.DisplayName(FText::FromString(Dof.GetName()));
        Row.ToolTip(
            FText::FromString(
                FString::Printf(
                    TEXT("DOF %d: %s of %s [%s]"),
                    Index,
                    Dof.bPrismatic ? TEXT("the translation") : TEXT("a rotation"),
                    *Dof.Link.ToString(),
                    Dof.bPrismatic ? TEXT("m") : TEXT("rad"))));
      } else {
        Row.DisplayName(FText::FromString(FString::Printf(TEXT("Joint Position %d"), Index)));
      }
    }
  }
};

} // namespace

/**
 * Lists the joint positions of controller poses by DOF name in the editor, and copies and pastes
 * them as arrays of numbers.
 */
class FSuperDexControllerPoseEditorModule : public IModuleInterface {
 public:
  virtual void StartupModule() override {
    FPropertyEditorModule& PropertyEditor =
        FModuleManager::LoadModuleChecked<FPropertyEditorModule>("PropertyEditor");
    PropertyEditor.RegisterCustomPropertyTypeLayout(
        FSuperDexControllerPose::StaticStruct()->GetFName(),
        FOnGetPropertyTypeCustomizationInstance::CreateStatic(
            &FSuperDexControllerPoseCustomization::MakeInstance));
    PropertyEditor.NotifyCustomizationModuleChanged();
  }

  virtual void ShutdownModule() override {
    if (FPropertyEditorModule* PropertyEditor =
            FModuleManager::GetModulePtr<FPropertyEditorModule>("PropertyEditor")) {
      PropertyEditor->UnregisterCustomPropertyTypeLayout(
          FSuperDexControllerPose::StaticStruct()->GetFName());
    }
  }
};

IMPLEMENT_MODULE(FSuperDexControllerPoseEditorModule, SuperDexControllerPoseEditor)
