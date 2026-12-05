"""Per-model and per-hardware leg settings: what a profile may change and how it reaches argv."""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from scripts.adapters.lcb import parse_args as parse_lcb_args  # noqa: E402
from scripts.lib.env_probe import Gpu, HostFacts  # noqa: E402
from scripts.lib.leg_overrides import (  # noqa: E402
    LegOverrideError,
    leg_overrides,
    matching_hardware,
)

TWO_3080 = HostFacts(gpus=(Gpu(0, "NVIDIA GeForce RTX 3080", 20480, 0, 350.0),
                           Gpu(1, "NVIDIA GeForce RTX 3080", 20480, 0, 350.0)))
ONE_3090 = HostFacts(gpus=(Gpu(0, "NVIDIA GeForce RTX 3090", 24576, 0, 350.0),))


class MatchingHardwareTest(unittest.TestCase):
    def test_a_key_matches_a_substring_of_a_gpu_name_ignoring_case(self):
        tables = {"rtx 3080": {"no_guard": True}, "RTX 4090": {"no_guard": False}}
        self.assertEqual(matching_hardware(tables, TWO_3080), [{"no_guard": True}])

    def test_no_gpu_matches_nothing(self):
        self.assertEqual(matching_hardware({"RTX 3080": {"no_guard": True}}, HostFacts()), [])

    def test_the_longer_key_is_the_more_specific_and_comes_last(self):
        tables = {"3080": {"stall_min": 10}, "RTX 3080": {"stall_min": 30}}
        self.assertEqual(matching_hardware(tables, TWO_3080),
                         [{"stall_min": 10}, {"stall_min": 30}])


class LegOverridesTest(unittest.TestCase):
    def test_a_profile_with_no_table_adds_nothing(self):
        self.assertEqual(leg_overrides({}, "lcb", ONE_3090), ())

    def test_a_leg_the_profile_does_not_name_adds_nothing(self):
        profile = {"leg": {"lcb": {"no_guard": True}}}
        self.assertEqual(leg_overrides(profile, "math500", ONE_3090), ())

    def test_true_is_a_bare_flag_and_a_number_carries_its_value(self):
        profile = {"leg": {"lcb": {"no_guard": True, "stall_min": 45, "max_hours": 72.5}}}
        self.assertEqual(leg_overrides(profile, "lcb", ONE_3090),
                         ("--no-guard", "--stall-min", "45", "--max-hours", "72.5"))

    def test_false_adds_no_flag(self):
        profile = {"leg": {"lcb": {"no_guard": False}}}
        self.assertEqual(leg_overrides(profile, "lcb", ONE_3090), ())

    def test_hardware_overrides_the_model_value_for_the_same_setting(self):
        profile = {"leg": {"lcb": {"stall_min": 10,
                                   "hardware": {"RTX 3080": {"stall_min": 60}}}}}
        self.assertEqual(leg_overrides(profile, "lcb", TWO_3080), ("--stall-min", "60"))
        self.assertEqual(leg_overrides(profile, "lcb", ONE_3090), ("--stall-min", "10"))

    def test_hardware_can_switch_a_model_flag_off(self):
        profile = {"leg": {"lcb": {"no_guard": True,
                                   "hardware": {"RTX 3090": {"no_guard": False}}}}}
        self.assertEqual(leg_overrides(profile, "lcb", ONE_3090), ())
        self.assertEqual(leg_overrides(profile, "lcb", TWO_3080), ("--no-guard",))

    def test_every_flag_it_can_emit_parses_in_the_adapter(self):
        profile = {"leg": {"lcb": {"no_guard": True, "stall_min": 45, "max_hours": 72.5,
                                   "max_consecutive_failures": 9, "workers": 2,
                                   "exec_timeout": 12}}}
        argv = ["--model", "m"] + list(leg_overrides(profile, "lcb", ONE_3090))
        parsed = parse_lcb_args(argv)
        self.assertTrue(parsed.no_guard)
        self.assertEqual((parsed.stall_min, parsed.max_hours, parsed.max_consecutive_failures,
                          parsed.workers, parsed.exec_timeout), (45, 72.5, 9, 2, 12))

    def test_an_unknown_setting_fails_loudly(self):
        profile = {"leg": {"lcb": {"cap": 4096}}}
        with self.assertRaisesRegex(LegOverrideError, "cap"):
            leg_overrides(profile, "lcb", ONE_3090)

    def test_a_leg_with_no_settings_to_move_fails_loudly(self):
        profile = {"leg": {"math500": {"no_guard": True}}}
        with self.assertRaisesRegex(LegOverrideError, "math500"):
            leg_overrides(profile, "math500", ONE_3090)

    def test_a_string_value_fails_loudly(self):
        profile = {"leg": {"lcb": {"stall_min": "soon"}}}
        with self.assertRaisesRegex(LegOverrideError, "stall_min"):
            leg_overrides(profile, "lcb", ONE_3090)

    def test_a_misspelled_setting_in_a_hardware_table_fails_loudly(self):
        profile = {"leg": {"lcb": {"hardware": {"RTX 3080": {"stal_min": 5}}}}}
        with self.assertRaisesRegex(LegOverrideError, "stal_min"):
            leg_overrides(profile, "lcb", TWO_3080)

    def test_a_misspelled_setting_fails_even_when_no_hardware_matches(self):
        profile = {"leg": {"lcb": {"hardware": {"RTX 4090": {"stal_min": 5}}}}}
        with self.assertRaisesRegex(LegOverrideError, "stal_min"):
            leg_overrides(profile, "lcb", TWO_3080)


if __name__ == "__main__":
    unittest.main()
