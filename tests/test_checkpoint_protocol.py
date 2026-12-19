"""Checkpoint provenance tests without training data or a GPU."""
import unittest
import warnings

from checkpoint_protocol import conditioning_metadata, evaluation_mode, validate_resume


class CheckpointProtocolTests(unittest.TestCase):
    def test_matching_metadata(self):
        for mode in (False, True):
            ckpt = conditioning_metadata(mode)
            self.assertEqual(ckpt, {"conditioning_protocol": "m01-v1", "no_mod_cond": mode})
            validate_resume(ckpt, mode)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                self.assertIs(evaluation_mode(ckpt), mode)

    def test_opposite_mode_rejected(self):
        for mode in (False, True):
            with self.assertRaisesRegex(ValueError, "no_mod_cond"):
                validate_resume(conditioning_metadata(mode), not mode)

    def test_unversioned_is_evaluation_only(self):
        for legacy in ({}, {"no_mod_cond": True}, {"no_mod_cond": False}):
            with self.subTest(legacy=legacy):
                for requested in (False, True):
                    with self.assertRaisesRegex(ValueError, "conditioning_protocol"):
                        validate_resume(legacy, requested)
                with self.assertWarnsRegex(RuntimeWarning, "Legacy conditioning protocol"):
                    self.assertIs(evaluation_mode(legacy), legacy.get("no_mod_cond", False))

    def test_incompatible_protocol(self):
        for version in (None, "", "m01-v2", 1):
            ckpt = {"conditioning_protocol": version, "no_mod_cond": True}
            with self.subTest(version=version):
                with self.assertRaisesRegex(ValueError, "conditioning_protocol"):
                    validate_resume(ckpt, True)
                with self.assertRaisesRegex(ValueError, "conditioning_protocol"):
                    evaluation_mode(ckpt)

    def test_missing_or_non_boolean_mode(self):
        for fields in [{}, *({"no_mod_cond": v} for v in (None, 0, 1, "False"))]:
            ckpt = {"conditioning_protocol": "m01-v1", **fields}
            with self.subTest(fields=fields):
                for requested in (False, True):
                    with self.assertRaisesRegex(ValueError, "no_mod_cond"):
                        validate_resume(ckpt, requested)
                with self.assertRaisesRegex(ValueError, "no_mod_cond"):
                    evaluation_mode(ckpt)
