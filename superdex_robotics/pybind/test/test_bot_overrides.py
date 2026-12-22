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

import json
import os
import tempfile
from pathlib import Path

from test.conftest import (
    bot_tag_path,
    bots_assets_dir,
    MochiTestBase,
    sdp,
    sdr,
    write_assets_tag_root_marker,
)

# As the temp folder's @bots tag spells it (write_assets_tag_root_marker).
BOTS = Path(os.path.realpath(os.path.join(bots_assets_dir, "bots")))
FR3 = (BOTS / "arms/fr3_v2/fr3_v2.superdex_bot").as_posix()
FR3_TAG = bot_tag_path("bots/arms/fr3_v2/fr3_v2.superdex_bot")
FR3_2F85 = (BOTS / "arm_hand_combos/fr3_v2_2f_85/fr3_v2_2f_85.superdex_bot").as_posix()


def mass(bot: sdr.BotPrefab, link: str) -> float:
    return next(each.mass for each in bot.links if str(each.name) == link)


class BotOverridesTest(MochiTestBase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        write_assets_tag_root_marker(self.directory.name)

    def tearDown(self) -> None:
        self.directory.cleanup()

    def path(self, name: str) -> str:
        return (Path(self.directory.name) / name).as_posix()

    def child(self, name: str, entries: list) -> str:
        """A child of fr3_v2, saved in the temp folder, with one Override."""
        path = self.path(f"{name}.superdex_bot")
        recipe = sdr.ModBotPrefab(
            name=name,
            base=FR3_TAG,
            modifications=[sdr.Override(name="Overrides", entries=entries)],
        )
        sdr.save_mod_bot_prefab_to_file(recipe, path)
        return path

    def test_a_saved_child_composes_with_its_overrides(self) -> None:
        path = self.child(
            "heavy",
            [
                sdr.BotOverrideEntry(at="links/fr3_link7/mass", value="2.5"),
                sdr.BotOverrideEntry(
                    at="links/fr3_link6/mass", value="9", enabled=False
                ),
            ],
        )
        bot, results = sdr.compose_bot(path)
        self.assertEqual(str(bot.name), "heavy")
        self.assertAlmostEqual(mass(bot, "fr3_link7"), 2.5)
        self.assertEqual(
            [entry.status for entry in results.override_entries],
            [sdr.BotOverrideStatus.APPLIED, sdr.BotOverrideStatus.DISABLED],
        )
        self.assertIn(FR3, sdr.collect_bot_files(path))

    def test_a_failing_entry_raises_with_its_message_or_is_reported(self) -> None:
        path = self.child(
            "bad", [sdr.BotOverrideEntry(at="links/nope/mass", value="1")]
        )
        with self.assertRaisesRegex(sdp.Error, 'no link named|"nope" not found'):
            sdr.compose_bot(path)
        bot, results = sdr.compose_bot(
            path, report_overrides=True, keep_inherited_bot=True
        )
        self.assertEqual(
            results.override_entries[0].status, sdr.BotOverrideStatus.FAILED
        )
        self.assertEqual(str(results.issues[0].path), "links/nope/mass")
        self.assertEqual(results.issues[0].reason, sdr.BotComposeIssueReason.OTHER)
        self.assertIsNotNone(results.inherited_bot)

    def test_a_glob_that_matches_nothing_has_its_reason(self) -> None:
        path = self.child(
            "empty_glob", [sdr.BotOverrideEntry(at="links/zz*/mass", value="1")]
        )
        _, results = sdr.compose_bot(path)
        self.assertEqual(
            [issue.reason for issue in results.issues],
            [sdr.BotComposeIssueReason.GLOB_MATCHES_NOTHING],
        )

    def test_remove_rename_and_override_mods_save_and_load(self) -> None:
        recipe = sdr.ModBotPrefab(
            name="mods",
            base=FR3,
            modifications=[
                sdr.RemoveLink(name="no hand", link="fr3_link8"),
                sdr.RenameLinks(renames=[sdr.BotRename(from_="fr3_link7", to="wrist")]),
                sdr.Override(
                    entries=[
                        sdr.BotOverrideEntry(
                            replace=FR3, with_=self.path("x.superdex_bot")
                        ),
                        sdr.BotOverrideEntry(
                            at="links/wrist/mass", value="1.5", note="tuned"
                        ),
                    ]
                ),
            ],
        )
        path = self.path("mods.superdex_bot")
        sdr.save_mod_bot_prefab_to_file(recipe, path)
        loaded = sdr.load_mod_bot_prefab_from_file(path)
        self.assertEqual(loaded, recipe)
        self.assertEqual(
            [type(mod) for mod in loaded.modifications],
            [sdr.RemoveLink, sdr.RenameLinks, sdr.Override],
        )

    def test_replace_entries_build_the_combo_from_another_arm(self) -> None:
        sysid = self.child(
            "fr3_v2", [sdr.BotOverrideEntry(at="links/fr3_link3/mass", value="4")]
        )
        combo = sdr.ModBotPrefab(
            name="combo",
            base=FR3_2F85,
            modifications=[
                sdr.Override(entries=[sdr.BotOverrideEntry(replace=FR3, with_=sysid)])
            ],
        )
        bot, results = sdr.compose_bot(combo, self.path("combo.superdex_bot"))
        self.assertAlmostEqual(mass(bot, "fr3_link3"), 4.0)
        self.assertEqual(
            [(r.replace, r.with_) for r in results.replacements],
            [(FR3, sysid)],
        )

    def test_diff_and_prefab_edits_round_trip(self) -> None:
        nominal = sdr.load_bot_prefab_from_file(FR3)
        edited = sdr.load_bot_prefab_from_file(FR3)
        sdr.apply_bot_overrides(
            edited,
            [sdr.BotOverrideEntry(at="links/fr3_link2/hasGravity", value="false")],
        )
        entries, issues = sdr.diff_bot_overrides(
            nominal, edited, self.path("c.superdex_bot")
        )
        self.assertEqual(
            [(str(e.at), e.value) for e in entries],
            [("links/fr3_link2/hasGravity", "false")],
        )
        self.assertEqual(len(issues), 0)
        edit = sdr.bot_overrides_to_prefab_edit(nominal, entries)
        self.assertEqual(
            json.loads(edit), {"links": {"fr3_link2": {"hasGravity": False}}}
        )
        back, _ = sdr.prefab_edit_to_bot_overrides(nominal, edit)
        self.assertEqual(list(back), list(entries))
