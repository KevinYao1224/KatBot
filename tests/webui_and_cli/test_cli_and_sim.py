"""CLI parser, subcommand execution, and interactive CLI simulator tests."""

from __future__ import annotations

import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from katbot.cli_sim import run_cli_simulator
from katbot.main import _build_parser, main
from tests.helpers import AsyncTestCase


class CLIAndSimTests(AsyncTestCase):
    def test_console_energy_help_renders_literal_percent(self) -> None:
        output = StringIO()
        with redirect_stdout(output), self.assertRaises(SystemExit) as exit_ctx:
            main(["console", "energy", "--help"])
        self.assertEqual(exit_ctx.exception.code, 0)
        self.assertIn("100%", output.getvalue())

    def test_config_at_any_parser_depth_and_deepest_wins(self) -> None:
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

    def test_consolidation_force_flags_match_the_default_and_exclude_each_other(self) -> None:
        parser = _build_parser()
        command = ["memory", "consolidate"]
        self.assertFalse(parser.parse_args(command).no_force)
        self.assertFalse(parser.parse_args([*command, "--force"]).no_force)
        self.assertTrue(parser.parse_args([*command, "--no-force"]).no_force)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exit_ctx:
            parser.parse_args([*command, "--force", "--no-force"])
        self.assertEqual(exit_ctx.exception.code, 2)

    def test_cli_subcommands_feed_console_config_and_memory(self) -> None:
        """验证 CLI 子命令 feed / console msg / console log / config list+export / memory list+profiles 完整执行。"""
        data_dir = self._tmp_dir / "cli_data"
        packs_dir = self._tmp_dir / "packs"
        packs_dir.mkdir()
        (packs_dir / "DemoPack").mkdir()
        (packs_dir / "DemoPack" / "pack.toml").write_text(
            '[meta]\nname = "DemoPack"\ndescription = "测试配置包"\n',
            encoding="utf-8",
        )
        cfg_path = self._tmp_dir / "config.toml"
        cfg_path.write_text(
            f'data_dir = "{data_dir.as_posix()}"\n'
            f'configs_dir = "{packs_dir.as_posix()}"\n'
            f'skills_dir = "{self._skills_dir.as_posix()}"\n'
            '[prompts]\n'
            f'base_dir = "{self._prompts_dir.as_posix()}"\n'
            '[transport]\nmode = "mock"\n'
            '[llm]\nprovider = "mock"\n',
            encoding="utf-8",
        )
        export_path = self._tmp_dir / "exported_pack.toml"

        buf = StringIO()
        with redirect_stdout(buf):
            self.assertIn(main(["feed", "25000", "-m", "CLI鸡腿", "-c", str(cfg_path)]), (0, None))
            self.assertIn(main(["console", "msg", "留意群里新动态", "-c", str(cfg_path)]), (0, None))
            self.assertIn(main(["console", "log", "-c", str(cfg_path)]), (0, None))
            self.assertIn(main(["config", "list", "-c", str(cfg_path)]), (0, None))
            self.assertIn(main(["config", "export", "-o", str(export_path), "-c", str(cfg_path)]), (0, None))
            self.assertIn(main(["memory", "list", "-c", str(cfg_path)]), (0, None))
            self.assertIn(main(["memory", "profiles", "-c", str(cfg_path)]), (0, None))

        out = buf.getvalue()
        self.assertIn("CLI鸡腿", out)
        self.assertIn("留意群里新动态", out)
        self.assertIn("DemoPack", out)
        self.assertTrue(export_path.exists())

    async def test_cli_simulator_interactive_commands(self) -> None:
        """验证 katbot.cli_sim 交互式指令（/help /use /as /flood /status /wake /handoff /mem /quit）正常运行。"""
        sim_data = self._tmp_dir / "sim_data"
        cfg_path = self._tmp_dir / "sim_cfg.toml"
        cfg_path.write_text(
            f'data_dir = "{sim_data.as_posix()}"\n'
            f'skills_dir = "{self._skills_dir.as_posix()}"\n'
            '[prompts]\n'
            f'base_dir = "{self._prompts_dir.as_posix()}"\n'
            '[transport]\nmode = "mock"\n'
            '[llm]\nprovider = "mock"\n'
            '[webui]\nenabled = false\n',
            encoding="utf-8",
        )
        scripted_inputs = iter(
            [
                "/help",
                "/use group:2002 测试小群",
                "/as 3001 小李",
                "大家好呀",
                "/flood 3",
                "/status",
                "/wake",
                "/handoff",
                "/mem",
                "/quit",
            ]
        )
        out = StringIO()
        # Patch Path("data/sim") used inside run_cli_simulator so tests never write into repo data/
        orig_path = Path

        def _redirect_sim_path(*args, **kwargs):
            p = orig_path(*args, **kwargs)
            if args == ("data/sim",):
                return sim_data
            return p

        with (
            patch("katbot.cli_sim.Path", side_effect=_redirect_sim_path),
            patch("builtins.input", side_effect=lambda _prompt="": next(scripted_inputs)),
            redirect_stdout(out),
        ):
            await run_cli_simulator(config_path=str(cfg_path), use_real_llm=False)

        rendered = out.getvalue()
        self.assertIn("KatBot CLI 仿真器已启动", rendered)
        self.assertIn("已切换到模拟会话: 测试小群 (group:2002)", rendered)
        self.assertIn("已切换发言人: 小李 (3001)", rendered)
        self.assertIn("已向 测试小群 灌入 3 条未读消息", rendered)
        self.assertIn("身心状态:", rendered)
        self.assertIn("交接备忘", rendered)
        self.assertIn("KatBot CLI 仿真器已退出。", rendered)


if __name__ == "__main__":
    unittest.main()
