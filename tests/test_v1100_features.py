"""KatBot v1.10.0 专项回归与闭环仿真测试：
1. 整晚睡眠满血复活、纯潜水巡检几乎不掉电、白天线性回血形成清晰波浪；
2. 月末进度归一化健康度（26 号匀速花掉 85% 月额度仍满血运转，绝不月末瘫痪）；
3. 5h 弹性保险丝滞回保护（<=10% 进冷却、>=40% 解锁，突发脉冲硬熔断 + 开发者应急豁免）；
4. 在线成本自校准（PFM 占空比闭环）：换 3× 贵模型自动降频拉长空转巡检、Winsorize 抗异常突发；
5. 配置包 `[calibration]` 自动导出、`extends` 跨预算子包 0 磨合继承、换模型指纹失效速适应、成熟实例防覆盖；
6. v1.10.0 版本号、WebUI /api/overview & /api/config 新字段与调试台重置校准接口。
"""

from __future__ import annotations

import datetime
import shutil
import time
import unittest
from pathlib import Path

from katbot import __version__
from katbot.app import KatBotApp
from katbot.config import KatBotConfig
from katbot.config_packs import ConfigPackManager
from katbot.llm.mock_llm import MockLLMClient
from katbot.store.models import WakeReason
from katbot.transport.mock import MockTransport
from katbot.webui.server import WebUIServer


def _make_v1100_config(data_dir: Path, repo_root: Path) -> KatBotConfig:
    cfg = KatBotConfig()
    cfg.data_dir = data_dir
    cfg.skills_dir = repo_root / "skills"
    cfg.configs_dir = data_dir / "configs"
    cfg.prompts.base_dir = repo_root / "prompts"
    cfg.prompts.pack = "Basic"
    cfg.transport.mode = "mock"
    cfg.llm.provider = "mock"
    cfg.llm.main.model = "qwen3.8-flash"
    cfg.webui.enabled = False
    cfg.bot.name = "Kat"
    cfg.bot.self_id = "900001"
    cfg.bot.admin_ids = ["10000"]
    cfg.rhythm.sleep_start_hour = 1
    cfg.rhythm.sleep_end_hour = 8
    cfg.energy.monthly_effective_budget = 20_000_000
    cfg.energy.window_5h_budget = 0
    return cfg


class V1100FeaturesTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._repo_root = Path(__file__).resolve().parent.parent
        self._tmp_dir = self._repo_root / "tests" / "_tmp_v1100"
        if self._tmp_dir.exists():
            shutil.rmtree(self._tmp_dir)
        self._tmp_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if self._tmp_dir.exists():
            shutil.rmtree(self._tmp_dir, ignore_errors=True)

    async def test_1_overnight_sleep_full_recovery_and_idle_peek_no_drain(self) -> None:
        """验证睡前低电 20% 睡完 01:00-08:00 必满血 100% 起床，且白天纯潜水巡检几乎不掉电。"""
        cfg = _make_v1100_config(self._tmp_dir / "t1", self._repo_root)
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            eng = app.state.psyche.energy_engine
            t_bed = datetime.datetime(2026, 12, 10, 0, 30, 0).timestamp()
            t_wake = datetime.datetime(2026, 12, 10, 8, 30, 0).timestamp()

            # 1. 睡前 00:30 电量仅剩 20%（tired）
            eng.adjust_state(battery_pct=20.0, mode="percent", now=t_bed)
            s_bed = eng.evaluate(t_bed)
            self.assertEqual(s_bed.tier, "tired")
            self.assertAlmostEqual(s_bed.battery_pct, 20.0, places=1)

            # 2. 睡完 01:00-08:00 醒来（08:30）：必须满血 100% abundant（告别旧 ODE 睡 8 小时才 57%）
            s_wake = eng.evaluate(t_wake)
            self.assertEqual(s_wake.tier, "abundant")
            self.assertGreaterEqual(s_wake.battery_pct, 99.0)

            # 3. 连续 10 次 RESTING 纯潜水巡检（0 发言，每次 6k Token）-> 几乎不掉电，始终保持 abundant
            for i in range(10):
                t_i = t_wake + (i + 1) * 600.0
                eng.record_usage(role="main", model="qwen3.8-flash", prompt_tokens=6_000, now=t_i)
                eng.record_session_activity(
                    sent_count=0,
                    active_duration_sec=8.0,
                    session_effective_tokens=6_000.0,
                    was_active=False,
                    now=t_i,
                )
            s_after_peeks = eng.evaluate(t_wake + 6000.0)
            self.assertEqual(s_after_peeks.tier, "abundant")
            self.assertGreaterEqual(s_after_peeks.battery_pct, 90.0)

            # 4. 痛快进 ACTIVE 聊 8 分钟连发 7 句（耗 50k Token）-> 显著放电至 ~40% normal，再歇 3.5h 线性回满 abundant
            t_chat = t_wake + 6600.0
            eng.record_usage(role="main", model="qwen3.8-flash", prompt_tokens=50_000, now=t_chat)
            res_act = eng.record_session_activity(
                sent_count=7,
                active_duration_sec=480.0,
                session_effective_tokens=50_000.0,
                was_active=True,
                now=t_chat,
            )
            self.assertGreater(res_act["total_drain"], 45.0)
            s_post_chat = eng.evaluate(t_chat)
            self.assertLess(s_post_chat.battery_pct, 60.0)

            s_rested = eng.evaluate(t_chat + 3.5 * 3600.0)
            self.assertEqual(s_rested.tier, "abundant")
            self.assertGreaterEqual(s_rested.battery_pct, 90.0)
        finally:
            await app.stop()

    async def test_2_month_end_uniform_pacing_no_paralysis(self) -> None:
        """验证月末 26 号匀速花掉 84% 月预算时，month_health ≈ 1.0，Bot 照样满血运转绝不瘫痪。"""
        cfg = _make_v1100_config(self._tmp_dir / "t2", self._repo_root)
        cfg.energy.monthly_effective_budget = 10_000_000
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            eng = app.state.psyche.energy_engine
            # 12 月共 31 天；前 25 天（12/01~12/25）合计匀速花了 25/31 ≈ 80.6% = 8,060,000
            t_mid = datetime.datetime(2026, 12, 15, 12, 0, 0).timestamp()
            t_day26 = datetime.datetime(2026, 12, 26, 12, 0, 0).timestamp()
            app.db.record_token_usage(
                ts=t_mid,
                day_key="2026-12-15",
                role="main",
                model="qwen3.8-flash",
                prompt_tokens=8_060_000,
                cached_tokens=0,
                completion_tokens=0,
                reasoning_tokens=0,
                effective_tokens=8_060_000.0,
            )

            snap = eng.evaluate(t_day26)
            # 裸月余量只有 19.4%（旧 ODE 下必锁在 tired/critical），但进度归一化月健康度 ≈ 1.09！
            self.assertLess(snap.month_energy_pct, 20.0)
            self.assertGreater(snap.month_health, 0.95)
            self.assertFalse(snap.month_exhausted)
            self.assertEqual(snap.tier, "abundant")
            self.assertTrue(snap.allow_active)
            self.assertEqual(snap.battery_pct, 100.0)
        finally:
            await app.stop()

    async def test_3_five_hour_elastic_fuse_hysteresis_and_admin_exempt(self) -> None:
        """验证 5h 弹性保险丝滞回保护：打穿 <=10% 触发冷却锁阻断普通唤醒但放行开发者，5h 滑出后解锁。"""
        cfg = _make_v1100_config(self._tmp_dir / "t3", self._repo_root)
        cfg.energy.monthly_effective_budget = 12_000_000
        cfg.energy.window_5h_budget = 200_000
        cfg.energy.window_5h_enter_pct = 10.0
        cfg.energy.window_5h_exit_pct = 40.0
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=MockLLMClient(), capabilities=[])
        try:
            eng = app.state.psyche.energy_engine
            t0 = datetime.datetime(2026, 12, 10, 10, 0, 0).timestamp()

            # 连续两波突发把 5h 窗口打穿至 <10%（先扣 140k，1 小时后再扣 130k）
            # 先按当前 month_health 算出实际 eff_5h 上限
            eff_5h = eng.evaluate(t0).window_5h_budget
            eng.record_usage(role="main", model="qwen3.8-flash", prompt_tokens=int(eff_5h * 0.55), now=t0)
            eng.record_usage(role="main", model="qwen3.8-flash", prompt_tokens=int(eff_5h * 0.40), now=t0 + 1800)

            s_locked = eng.evaluate(t0 + 1810)
            self.assertTrue(s_locked.window_5h_cooldown)
            self.assertTrue(s_locked.recharging)
            self.assertEqual(s_locked.recharge_reason, "window_5h_fuse")
            self.assertFalse(s_locked.allow_active)
            self.assertEqual(s_locked.at_energy_multiplier, 0.0)

            # 冷却锁期间：普通群友 @ 被拦截，开发者群 @ 依然豁免
            await transport.inject_message(
                chat_id="group:7001", chat_name="测试群", sender_id="u_norm", sender_name="路人", content="@Kat 出来", is_at_bot=True
            )
            self.assertEqual(app.bus.drain_wakes(), [])
            await transport.inject_message(
                chat_id="group:7001", chat_name="测试群", sender_id="10000", sender_name="开发者", content="@Kat 应急测试", is_at_bot=True
            )
            wakes = app.bus.drain_wakes()
            self.assertEqual(len(wakes), 1)
            self.assertEqual(wakes[0].reason, WakeReason.ADMIN_MESSAGE)

            # 5h + 10s 后第一批 55% 消耗滑出 5h 窗口 -> 窗口余量升至 60% >= 40% -> 自动解锁！
            s_unlocked = eng.evaluate(t0 + 5 * 3600 + 10)
            self.assertFalse(s_unlocked.window_5h_cooldown)
            self.assertFalse(s_unlocked.recharging)
            self.assertTrue(s_unlocked.allow_active)
        finally:
            await app.stop()

    async def test_4_online_cost_calibration_pfm_adaptation_and_outlier_winsorize(self) -> None:
        """验证换 3× 贵模型时在线成本自校准器自动降频与拉长巡检倍率，并对极端单次突发做 Winsorize 防污染。"""
        cfg = _make_v1100_config(self._tmp_dir / "t4", self._repo_root)
        cfg.energy.monthly_effective_budget = 6_000_000  # 计划日均 200k
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            eng = app.state.psyche.energy_engine
            t0 = datetime.datetime(2026, 12, 10, 9, 0, 0).timestamp()
            base_snap = eng.evaluate(t0)
            base_tpp = base_snap.calibration.tokens_per_pt
            base_rest_rate = base_snap.rest_rate_per_hour

            # 模拟换到昂贵模型：连续 6 波，每次 50 点社交耗电实际烧掉 180k Token (3,600 tok/pt) + 昂贵巡检 18k
            for w in range(6):
                tw = t0 + w * 3600.0
                eng.record_usage(role="main", model="expensive-pro", prompt_tokens=18_000, now=tw)
                eng.record_session_activity(
                    sent_count=0, active_duration_sec=5.0, session_effective_tokens=18_000.0, was_active=False, now=tw
                )
                eng.record_usage(role="main", model="expensive-pro", prompt_tokens=180_000, now=tw + 60)
                eng.record_session_activity(
                    sent_count=8, active_duration_sec=240.0, session_effective_tokens=180_000.0, was_active=True, now=tw + 60
                )

            adapted = eng.evaluate(t0 + 6 * 3600.0)
            self.assertGreater(adapted.calibration.tokens_per_pt, base_tpp * 2.2)
            self.assertGreater(adapted.calibration.tokens_per_peek, 12_000.0)
            self.assertEqual(adapted.operating_regime, "budget_constrained")
            # 自动降频：白天回血速度变慢、每日波次收紧、空转巡检倍率自动拉长
            self.assertLess(adapted.rest_rate_per_hour, base_rest_rate)
            self.assertGreater(adapted.idle_tick_mult, 1.5)

            # 注入一次 20× 极端异常单次突发，验证 Winsorize 不会把均值瞬间打炸
            tpp_before_spike = adapted.calibration.tokens_per_pt
            t_spike = t0 + 7 * 3600.0
            eng.record_session_activity(
                sent_count=2,
                active_duration_sec=60.0,
                session_effective_tokens=1_000_000.0,
                was_active=True,
                now=t_spike,
            )
            tpp_after_spike = eng.evaluate(t_spike).calibration.tokens_per_pt
            self.assertLess(tpp_after_spike, tpp_before_spike * 1.45)
        finally:
            await app.stop()

    async def test_5_config_pack_calibration_export_extends_fingerprint_and_mature_guard(self) -> None:
        """验证配置包 [calibration] 导出、extends 子包免磨合继承、换模型指纹降权与成熟实例防覆盖。"""
        # 1. 实例 A 在 qwen3.8-flash 上跑熟（约 1800 tok/pt, 9500 tok/peek）并保存为 Default 配置包
        cfg_a = _make_v1100_config(self._tmp_dir / "inst_a", self._repo_root)
        app_a = KatBotApp(cfg_a, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            eng_a = app_a.state.psyche.energy_engine
            t0 = time.time() - 7200
            for i in range(6):
                ti = t0 + i * 600
                eng_a.record_usage(role="main", model="qwen3.8-flash", prompt_tokens=9_500, now=ti)
                eng_a.record_session_activity(
                    sent_count=0, active_duration_sec=5.0, session_effective_tokens=9_500.0, was_active=False, now=ti
                )
                eng_a.record_usage(role="main", model="qwen3.8-flash", prompt_tokens=90_000, now=ti + 30)
                eng_a.record_session_activity(
                    sent_count=8, active_duration_sec=240.0, session_effective_tokens=90_000.0, was_active=True, now=ti + 30
                )

            mgr_a = ConfigPackManager(cfg_a, db=app_a.db)
            mgr_a.save_pack("Default", description="已标定基准包")
            toml_text, fname = mgr_a.export_pack_text(fmt="toml")
            self.assertTrue(fname.endswith(".pack.toml"))
            self.assertIn("[calibration]", toml_text)
            self.assertIn('source_model = "qwen3.8-flash"', toml_text)

            # 创建省钱子包 EcoSaver（仅覆写月预算，自动继承 Default 的 [calibration]）
            eco_dir = cfg_a.configs_dir / "EcoSaver"
            eco_dir.mkdir(parents=True, exist_ok=True)
            (eco_dir / "pack.toml").write_text(
                '[meta]\nname = "EcoSaver"\nextends = "Default"\n\n[energy]\nmonthly_effective_budget = 4000000\n',
                encoding="utf-8",
            )
            merged_eco, chain = mgr_a.resolve_pack("EcoSaver")
            self.assertEqual(chain, ["EcoSaver", "Default"])
            self.assertIn("calibration", merged_eco)
            self.assertGreater(merged_eco["calibration"]["tokens_per_pt"], 1300.0)
        finally:
            await app_a.stop()

        # 2. 全新空库实例 B（同模型 qwen3.8-flash）导入导出包 -> 精准匹配，0 磨合冷启动！
        cfg_b = _make_v1100_config(self._tmp_dir / "inst_b", self._repo_root)
        app_b = KatBotApp(cfg_b, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            mgr_b = ConfigPackManager(cfg_b, db=app_b.db)
            mgr_b.import_pack_text(toml_text, apply_now=True, psyche=app_b.state.psyche)
            cal_b = app_b.state.psyche.energy_engine.calibrator.snapshot()
            self.assertEqual(cal_b.seed_source, "pack_exact")
            self.assertEqual(cal_b.fingerprint_match, "exact")
            self.assertGreater(cal_b.tokens_per_pt, 1300.0)
            self.assertGreater(cal_b.tokens_per_peek, 7500.0)
        finally:
            await app_b.stop()

        # 3. 全新空库实例 C（不同模型 gpt-6-luna）导入同一份包 -> 降权为 pack_partial 快速重标定
        cfg_c = _make_v1100_config(self._tmp_dir / "inst_c", self._repo_root)
        cfg_c.llm.main.model = "gpt-6-luna"
        app_c = KatBotApp(cfg_c, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            # 替换 llm_preset 中的 model 为本机新模型，保留 [calibration] 里的原 source_model 指纹
            stripped = toml_text.replace('\nmodel = "qwen3.8-flash"', '\nmodel = "gpt-6-luna"')
            mgr_c = ConfigPackManager(cfg_c, db=app_c.db)
            mgr_c.import_pack_text(stripped, apply_now=True, psyche=app_c.state.psyche)
            cal_c = app_c.state.psyche.energy_engine.calibrator.snapshot()
            self.assertEqual(cal_c.seed_source, "pack_partial")
            self.assertLessEqual(cal_c.sample_waves, 1.05)
        finally:
            await app_c.stop()

        # 4. 已跑熟实例 D（local_waves >= 3，本地实测 ~600 tok/pt）热导入外部同模型包 -> 保留本机实测不被覆盖！
        cfg_d = _make_v1100_config(self._tmp_dir / "inst_d", self._repo_root)
        app_d = KatBotApp(cfg_d, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            eng_d = app_d.state.psyche.energy_engine
            t0 = time.time() - 3600
            for i in range(6):
                ti = t0 + i * 300
                eng_d.record_usage(role="main", model="qwen3.8-flash", prompt_tokens=30_000, now=ti)
                eng_d.record_session_activity(
                    sent_count=8, active_duration_sec=240.0, session_effective_tokens=30_000.0, was_active=True, now=ti
                )
            local_tpp_before = eng_d.calibrator.snapshot().tokens_per_pt
            self.assertLess(local_tpp_before, 900.0)

            mgr_d = ConfigPackManager(cfg_d, db=app_d.db)
            mgr_d.import_pack_text(toml_text, apply_now=True, psyche=app_d.state.psyche)
            local_tpp_after = eng_d.calibrator.snapshot().tokens_per_pt
            self.assertAlmostEqual(local_tpp_after, local_tpp_before, places=1)
        finally:
            await app_d.stop()

    async def test_6_v1100_version_webui_telemetry_and_console_reset_calibration(self) -> None:
        """验证 v1.10.0 版本号、WebUI 新版精力/自校准字段以及调试台 reset_calibration 接口。"""
        self.assertEqual(__version__, "1.11.0")
        cfg = _make_v1100_config(self._tmp_dir / "t6", self._repo_root)
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        webui = WebUIServer(app)
        try:
            ov = webui._build_overview()
            en = ov["psyche"]["energy"]
            for key in (
                "battery_pct",
                "sleep_rate_per_hour",
                "rest_rate_per_hour",
                "sustainable_waves_per_day",
                "operating_regime",
                "idle_tick_mult",
                "window_5h_budget",
                "window_5h_pct",
                "month_health",
                "daily_target_budget",
                "calibration",
            ):
                self.assertIn(key, en)

            cfg_st = webui._build_config_state()
            self.assertIn("calibration", cfg_st)
            self.assertIn("effective_window_5h", cfg_st["budget_validation"])

            # 调试台一键调电量与重置自校准
            res = app.state.console.adjust_energy(
                mode="percent", battery_pct=42.0, reset_calibration=True, source="webui"
            )
            self.assertAlmostEqual(res["energy"]["battery_pct"], 42.0, places=1)
            self.assertEqual(res["energy"]["calibration"]["seed_source"], "default")
        finally:
            await app.stop()


if __name__ == "__main__":
    unittest.main()
