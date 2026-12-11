"""Isolated unit tests for katbot.utils and katbot.config three-layer loading."""

from __future__ import annotations

import datetime as dt
import tempfile
import unittest
from pathlib import Path

from katbot.config import (
    BotIdentityConfig,
    EmbeddingRouteConfig,
    EnergyConfig,
    LLMConfig,
    LLMRouteConfig,
    ModelPricingConfig,
    currency_symbol,
    format_money,
    load_config,
)
from katbot.utils import format_clock_time, format_relative_time, parse_relative_time_anchor


class UtilsUnitTests(unittest.TestCase):
    def test_format_relative_time_buckets(self) -> None:
        now = 1_760_000_000.0
        self.assertEqual(format_relative_time(now - 10, now=now), "刚刚")
        self.assertEqual(format_relative_time(now + 120, now=now), "刚刚")
        self.assertEqual(format_relative_time(now - 180, now=now), "3分钟前")
        self.assertEqual(format_relative_time(now - 7200, now=now), "2小时前")
        self.assertEqual(format_relative_time(now - 86400, now=now), "昨天")
        self.assertEqual(format_relative_time(now - 3 * 86400, now=now), "3天前")
        self.assertEqual(format_relative_time(now - 14 * 86400, now=now), "2周前")
        self.assertEqual(format_relative_time(now - 65 * 86400, now=now), "2个月前")

    def test_format_clock_time(self) -> None:
        ts = dt.datetime(2026, 6, 15, 9, 7, 30).timestamp()
        self.assertEqual(format_clock_time(ts), "09:07")

    def test_parse_relative_time_anchor_expressions(self) -> None:
        now_dt = dt.datetime(2026, 6, 15, 18, 30, 0)
        now = now_dt.timestamp()
        self.assertIsNone(parse_relative_time_anchor("", now=now))
        self.assertIsNone(parse_relative_time_anchor("火星时间", now=now))
        self.assertAlmostEqual(parse_relative_time_anchor("半小时前", now=now), now - 1800, delta=1.0)
        self.assertAlmostEqual(parse_relative_time_anchor("15分钟前", now=now), now - 900, delta=1.0)
        self.assertAlmostEqual(parse_relative_time_anchor("2h ago", now=now), now - 7200, delta=1.0)
        self.assertAlmostEqual(parse_relative_time_anchor("3天前", now=now), now - 3 * 86400, delta=1.0)
        self.assertAlmostEqual(parse_relative_time_anchor("2周前", now=now), now - 14 * 86400, delta=1.0)
        self.assertAlmostEqual(parse_relative_time_anchor("上周", now=now), now - 7 * 86400, delta=1.0)
        self.assertAlmostEqual(parse_relative_time_anchor("上个月", now=now), now - 30 * 86400, delta=1.0)

        self.assertEqual(
            parse_relative_time_anchor("昨晚", now=now),
            dt.datetime(2026, 6, 14, 21, 0, 0).timestamp(),
        )
        self.assertEqual(
            parse_relative_time_anchor("昨天上午", now=now),
            dt.datetime(2026, 6, 14, 10, 0, 0).timestamp(),
        )
        self.assertEqual(
            parse_relative_time_anchor("昨天下午", now=now),
            dt.datetime(2026, 6, 14, 15, 0, 0).timestamp(),
        )
        self.assertEqual(
            parse_relative_time_anchor("前天", now=now),
            dt.datetime(2026, 6, 13, 15, 0, 0).timestamp(),
        )
        self.assertEqual(
            parse_relative_time_anchor("今天中午", now=now),
            dt.datetime(2026, 6, 15, 12, 0, 0).timestamp(),
        )


class ConfigUnitTests(unittest.TestCase):
    def test_bot_identity_admin_labels_and_formatting(self) -> None:
        bot = BotIdentityConfig(
            name="Kat",
            admin_ids=["10001"],
            admin_labels={"10002": "kyee (开发者)"},
        )
        self.assertTrue(bot.is_admin("10001"))
        self.assertTrue(bot.is_admin("10002"))
        self.assertFalse(bot.is_admin("99999"))
        self.assertEqual(bot.all_admin_ids(), {"10001", "10002"})
        self.assertEqual(bot.format_sender_label("99999", "路人"), "路人")
        self.assertEqual(bot.format_sender_label("10001", "阿明"), "阿明 [开发者/维护者]")
        self.assertEqual(bot.format_sender_label("10002", "kyee"), "kyee (开发者)")
        self.assertEqual(bot.format_sender_label("10002", "小K"), "小K [kyee (开发者)]")
        self.assertIn("QQ: 10002", bot.format_admins_section())

    def test_currency_and_pricing_helpers(self) -> None:
        self.assertEqual(currency_symbol("USD"), "$")
        self.assertEqual(currency_symbol("CNY"), "¥")
        self.assertIn("$", format_money(1.234, "USD"))
        p = ModelPricingConfig(currency="USD", input_per_1m=0.5, cached_input_per_1m=0.05, output_per_1m=2.0)
        self.assertTrue(p.is_configured)
        self.assertAlmostEqual(p.effective_input_rate(), 0.5)
        self.assertAlmostEqual(p.effective_cached_rate(), 0.05)
        self.assertAlmostEqual(p.effective_output_rate(), 2.0)

    def test_three_layer_config_loading_models_and_runtime_override(self) -> None:
        with tempfile.TemporaryDirectory(prefix="katbot_cfg_unit_") as td:
            root = Path(td)
            data_dir = root / "data"
            data_dir.mkdir()
            (root / "models.toml").write_text(
                '[sources.primary]\n'
                'api_base = "https://api.example.com/v1"\n'
                'api_key = "sk-test-secret"\n'
                '[pricing."demo-flash"]\n'
                'currency = "USD"\n'
                'input_per_1m = 0.2\n'
                'cached_input_per_1m = 0.02\n'
                'output_per_1m = 0.8\n',
                encoding="utf-8",
            )
            (root / "config.toml").write_text(
                f'data_dir = "{data_dir.as_posix()}"\n'
                '[bot]\n'
                'name = "CfgBot"\n'
                '[llm]\n'
                'provider = "openai"\n'
                'models_file = "models.toml"\n'
                '[llm.main]\n'
                'source = "primary"\n'
                'model = "demo-flash"\n'
                '[energy]\n'
                'monthly_effective_budget = 12000000\n',
                encoding="utf-8",
            )
            (data_dir / "runtime_config.toml").write_text(
                '[energy]\n'
                'monthly_effective_budget = 9500000\n',
                encoding="utf-8",
            )

            cfg = load_config(root / "config.toml")
            self.assertEqual(cfg.bot.name, "CfgBot")
            # runtime_config.toml overrides config.toml
            self.assertEqual(cfg.energy.monthly_effective_budget, 9_500_000)
            # models.toml source and pricing resolved cleanly
            route = cfg.llm.route("main")
            self.assertEqual(route.api_base, "https://api.example.com/v1")
            self.assertEqual(route.api_key, "sk-test-secret")
            self.assertEqual(route.model, "demo-flash")
            w_in, w_cache, w_out, src = cfg.llm.resolve_token_weights(cfg.energy, role="main")
            self.assertAlmostEqual(w_in, 1.0, places=5)
            self.assertAlmostEqual(w_cache, 0.1, places=5)
            self.assertAlmostEqual(w_out, 4.0, places=5)
            self.assertIn("pricing:demo-flash", src)

    def test_resolve_embedding_independent_of_thinking_fields(self) -> None:
        llm_cfg = LLMConfig(
            main=LLMRouteConfig(model="qwen3.8-flash", enable_thinking=False),
            embedding=EmbeddingRouteConfig(
                enabled=True, model="BAAI/bge-m3", api_base="https://api.example/v1"
            ),
        )
        emb = llm_cfg.resolve_embedding()
        self.assertIsNotNone(emb)
        self.assertEqual(emb.model, "BAAI/bge-m3")
        w_in, w_cache, w_out, _ = llm_cfg.resolve_token_weights(EnergyConfig(), role="embedding")
        self.assertGreaterEqual(w_in, 0.0)
        self.assertGreaterEqual(w_cache, 0.0)
        self.assertGreaterEqual(w_out, 0.0)


if __name__ == "__main__":
    unittest.main()
