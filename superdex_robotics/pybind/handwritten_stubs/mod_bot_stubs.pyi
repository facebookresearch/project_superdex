# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Hand-written stubs for superdex_robotics override/mod-bot pybind bindings.
# Merged into superdex_robotics/bots/__init__.pyi at build time by pybind/BUCK so
# arvr/libraries/mochi/mochi_gen_py stays untouched and mochi_gen_py_check stays green.

class _ModBotArray[T]:
    def __init__(self, sequence: Sequence[T] = ...) -> None: ...
    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> T: ...
    def __setitem__(self, index: int, value: T) -> None: ...
    def __iter__(self) -> Iterator[T]: ...
    def append(self, value: T) -> None: ...
    def clear(self) -> None: ...

class BotOverrideOp:
    SET: BotOverrideOp
    INSERT: BotOverrideOp
    REMOVE: BotOverrideOp

class BotComposeSeverity:
    WARNING: BotComposeSeverity
    ERROR: BotComposeSeverity

class BotComposeIssueReason:
    OTHER: BotComposeIssueReason
    GLOB_MATCHES_NOTHING: BotComposeIssueReason

class BotOverrideStatus:
    APPLIED: BotOverrideStatus
    FAILED: BotOverrideStatus
    DISABLED: BotOverrideStatus

class BotModBase:
    name: str
    enabled: bool
    def __init__(self, **fields: Any) -> None: ...

class AttachBot(BotModBase):
    parent_link_name: str
    joint: BotJointPrefab
    prefix: str
    path: str
    attach_linear_transmissions: bool

class AttachLink(BotModBase):
    parent_link_name: str
    joint: BotJointPrefab
    link: BotLinkPrefab

class ReplaceLink(BotModBase):
    link_to_replace: str
    link: BotLinkPrefab

class ReplaceLinkWithBot(BotModBase):
    link_to_replace: str
    prefix: str
    path: str

class AttachSkin(BotModBase):
    skin: mochi_physics.prefab.ArticulatedSkinPrefab

class AttachNestedSoftActor(BotModBase):
    nested_soft_actor: mochi_physics.prefab.NestedSoftActorPrefab

class BotOverrideEntry:
    at: str
    value: str
    """JSON text; empty when absent."""
    op: BotOverrideOp
    enabled: bool
    note: str
    was: str
    replace: str
    with_: str
    def __init__(self, **fields: Any) -> None: ...

class DynamicArrayBotOverrideEntry(_ModBotArray[BotOverrideEntry]): ...

class Override(BotModBase):
    entries: DynamicArrayBotOverrideEntry

class RemoveLink(BotModBase):
    link: str

class BotRename:
    from_: str
    to: str
    def __init__(self, *, from_: str = ..., to: str = ...) -> None: ...

class DynamicArrayBotRename(_ModBotArray[BotRename]): ...

class RenameLinks(BotModBase):
    renames: DynamicArrayBotRename

type BotMod = (
    AttachBot
    | AttachLink
    | ReplaceLink
    | ReplaceLinkWithBot
    | AttachSkin
    | AttachNestedSoftActor
    | Override
    | RemoveLink
    | RenameLinks
)

class DynamicArrayBotMod(_ModBotArray[BotMod]):
    """Elements are copies: assign a changed modification back."""

class ModBotPrefab:
    name: str
    base: str
    modifications: DynamicArrayBotMod
    contact_overrides: DynamicArrayBotContactOverride
    def __init__(self, **fields: Any) -> None: ...

class BotChainLink:
    file: str
    step: str

class DynamicArrayBotChainLink(_ModBotArray[BotChainLink]): ...

class BotComposeIssue:
    severity: BotComposeSeverity
    reason: BotComposeIssueReason
    file: str
    entry: int
    path: str
    step: int
    message: str
    hint: str
    chain: str
    chain_links: DynamicArrayBotChainLink

class DynamicArrayBotComposeIssue(_ModBotArray[BotComposeIssue]): ...

class BotOverrideEntryResult:
    status: BotOverrideStatus
    matches: int

class DynamicArrayBotOverrideEntryResult(_ModBotArray[BotOverrideEntryResult]): ...

class BotReplacement:
    replace: str
    with_: str
    file: str
    entry: int
    chain: str
    chain_links: DynamicArrayBotChainLink

class DynamicArrayBotReplacement(_ModBotArray[BotReplacement]): ...

class ComposeBotResults:
    error_message: str
    issues: DynamicArrayBotComposeIssue
    override_entries: DynamicArrayBotOverrideEntryResult
    inherited_bot: BotPrefab | None
    replacements: DynamicArrayBotReplacement
    declared_abstract_paths: list[str]
    unresolved_abstract_paths: list[str]
    golden_deviations: list[str]

@overload
def compose_bot(
    path: str,
    *,
    validate: bool = ...,
    report_overrides: bool = ...,
    keep_inherited_bot: bool = ...,
) -> tuple[BotPrefab, ComposeBotResults]: ...
@overload
def compose_bot(
    recipe: ModBotPrefab,
    path: str = ...,
    *,
    validate: bool = ...,
    report_overrides: bool = ...,
    keep_inherited_bot: bool = ...,
) -> tuple[BotPrefab, ComposeBotResults]: ...
def apply_bot_overrides(
    bot: BotPrefab,
    entries: Sequence[BotOverrideEntry] | DynamicArrayBotOverrideEntry,
    file: str = ...,
    *,
    report_overrides: bool = ...,
) -> ComposeBotResults: ...
def diff_bot_overrides(
    nominal: BotPrefab, edited: BotPrefab, declaring_file: str = ...
) -> tuple[DynamicArrayBotOverrideEntry, DynamicArrayBotComposeIssue]: ...
def prefab_edit_to_bot_overrides(
    nominal: BotPrefab, edit: str, declaring_file: str = ...
) -> tuple[DynamicArrayBotOverrideEntry, DynamicArrayBotComposeIssue]: ...
def bot_overrides_to_prefab_edit(
    nominal: BotPrefab,
    entries: Sequence[BotOverrideEntry] | DynamicArrayBotOverrideEntry,
    declaring_file: str = ...,
) -> str: ...
def compose_bot_entry(
    entry: BotEntry,
    scene_path: str = ...,
    *,
    validate: bool = ...,
    report_overrides: bool = ...,
    skip_fit_blocks: bool = ...,
) -> tuple[BotPrefab, ComposeBotResults]: ...
def collect_bot_entry_files(entry: BotEntry, scene_path: str = ...) -> list[str]: ...
def collect_bot_files(path: str) -> list[str]: ...
def load_mod_bot_prefab_from_file(path: str) -> ModBotPrefab: ...
def save_mod_bot_prefab_to_file(recipe: ModBotPrefab, path: str) -> None: ...
