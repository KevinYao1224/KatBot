"""Regression tests for the public command-line parser."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import unittest

from katbot.main import _build_parser, main


class CLIEntrypointTests(unittest.TestCase):
    def test_console_energy_help_renders_literal_percent(self):
        output = StringIO()
        with redirect_stdout(output), self.assertRaises(SystemExit) as exit_ctx:
            main(["console", "energy", "--help"])
        self.assertEqual(exit_ctx.exception.code, 0)
        self.assertIn("100% 并解除充能锁", output.getvalue())

    def test_config_at_any_parser_depth_and_deepest_wins(self):
        parser = _build_parser()
        cases = (
            (["-c", "root.toml", "config", "list"], "root.toml"),
            (["config", "-c", "parent.toml", "list"], "parent.toml"),
            (["config", "list", "-c", "child.toml"], "child.toml"),
            (["-c", "root.toml", "config", "-c", "parent.toml", "list", "-c", "child.toml"], "child.toml"),
        )
        for argv, expected in cases:
            with self.subTest(argv=argv):
                args = parser.parse_args(argv)
                self.assertEqual(getattr(args, "sub_config", None) or args.config, expected)

    def test_consolidation_force_flags_match_the_default_and_exclude_each_other(self):
        parser = _build_parser()
        command = ["memory", "consolidate"]
        self.assertFalse(parser.parse_args(command).no_force)
        self.assertFalse(parser.parse_args([*command, "--force"]).no_force)
        self.assertTrue(parser.parse_args([*command, "--no-force"]).no_force)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exit_ctx:
            parser.parse_args([*command, "--force", "--no-force"])
        self.assertEqual(exit_ctx.exception.code, 2)
