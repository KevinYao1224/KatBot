"""KatBot v1.16.0 第一性原理变体单耗估算 + 加权日预算 + 会话后滚动节律规划器（RhythmPlanner）专项测试。

覆盖核心契约：
1. 两层因子化变体单耗表（5 类变体静态结构先验随提示词/思考档位自动联动 + 在线 Winsorize EMA 残差校准 + 换模型阻尼回退）；
2. 配置包 `[calibration]` 导出/导入（含 `variants_json` 5 类变体先验、`extends` 继承与成熟实例防覆盖）；
3. 加权日额度切分（工作日 1.0× vs 周末 1.5×、安静日未花完额度 100% 自动滚入剩余月池、月末匀速消费健康度 ≈ 1.0）；
4. 昼夜分时段活跃密度（晚间 18:00 后黄金档波次更密集）与会话后滚动重规划 `replan()`（投喂/突发 @ 后动态伸缩后续间隔）；
5. 超额预算与生理防刷屏硬边界自动截断及量化告警；
6. `ActiveBoutEnvelope` 波次与单轮 `Turn` 解耦、`ACTIVE_ARMED` 0-Token 蓄势点火、冷场假启动不扣波次，以及 `RESTING` 轻巡检（1/2 句）+ `enter_active` 提前兑换波次；
7. WebUI `/api/overview`、`POST /api/config/preview-plan` 草稿无副作用实时推演与调试台 `planner_action`。
"""

from __future__ import annotations

import asyncio
import datetime as dt
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


from katbot.app import KatBotApp
from katbot.config import KatBotConfig
from katbot.config_packs import ConfigPackManager
from katbot.llm.base import LLMResponse, ToolCall
from katbot.llm.mock_llm import MockLLMClient
from katbot.state.planner import (
    ActiveBoutEnvelope,
    HARD_MAX_BOUTS_PER_DAY,
    HARD_MIN_BOUT_GAP_MIN,
    solve_rhythm_plan_stateless,
)
from katbot.state.psyche import RhythmState
from katbot.store.models import Message, WakeReason, WakeSignal
from katbot.transport.mock import MockTransport
from katbot.webui.server import WebUIServer


def _make_planner_cfg(tmp_dir: Path, repo_root: Path) -> KatBotConfig:
    cfg = KatBotConfig()
    cfg.data_dir = tmp_dir
    cfg.skills_dir = repo_root / "skills"
    cfg.configs_dir = tmp_dir / "configs"
    cfg.prompts.base_dir = repo_root / "prompts"
    cfg.prompts.pack = "Basic"
    cfg.transport.mode = "mock"
    cfg.transport.send_interval_min_sec = 0.0
    cfg.transport.send_interval_max_sec = 0.0
    cfg.transport.outbox_same_chat_min_sec = 0.0
    cfg.transport.outbox_same_chat_max_sec = 0.0
    cfg.llm.provider = "mock"
    cfg.llm.main.model = "qwen3.8-flash"
    cfg.webui.enabled = False
    cfg.bot.name = "Kat"
    cfg.bot.self_id = "900001"
    cfg.bot.admin_ids = ["10000"]
    cfg.rhythm.sleep_start_hour = 1
    cfg.rhythm.sleep_end_hour = 8
    cfg.energy.monthly_effective_budget = 15_000_000
    cfg.energy.weekend_budget_mult = 1.5
    cfg.energy.rhythm_style = "balanced_waves"
    cfg.energy.target_active_bouts_per_day = 3
    cfg.energy.target_active_bout_minutes = 25.0
    return cfg


from tests.helpers import AsyncTestCase, InProcessWebUIClient


class RhythmPlannerTests(AsyncTestCase):

    async def test_1_five_variants_structural_prior_online_ema_and_pack_export(self) -> None:
        """验证 5 类变体结构化单耗随思考档位/提示词自动联动、在线 Winsorize EMA 收敛及配置包往返。"""
        cfg = _make_planner_cfg(self._tmp_dir / "t1", self._repo_root)
        cfg.thinking.default = "low"
        cfg.thinking.active = "medium"
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            est = app.state.psyche.energy_engine.planner.costs
            static_tok, base_vars, _ = est.snapshot_entries()
            self.assertGreater(static_tok, 800)
            self.assertEqual(
                set(base_vars.keys()),
                {"rest_peek", "rest_light", "direct_call", "active_turn", "sleep_consolidate"},
            )
            # active_turn > direct_call >= rest_light > rest_peek
            self.assertGreater(base_vars["active_turn"].estimated_tokens, base_vars["rest_light"].estimated_tokens)
            self.assertGreater(base_vars["rest_light"].estimated_tokens, base_vars["rest_peek"].estimated_tokens)

            # 调高 ACTIVE 思考档位到 high -> 结构先验立即自动上调，无需等慢吞吞的采样
            cfg.thinking.active = "high"
            est.bind_runtime(full_cfg=cfg)
            _, high_vars, _ = est.snapshot_entries()
            self.assertGreater(
                high_vars["active_turn"].structural_prior_tokens,
                base_vars["active_turn"].structural_prior_tokens,
            )

            # 在线观测真实消耗（偏高 1.6x + 一次极端 10x 异常值被 Winsorize 限幅）
            prior = high_vars["active_turn"].structural_prior_tokens
            for _ in range(4):
                est.observe_session(
                    wake_reason=WakeReason.ACTIVE_CYCLE.value,
                    was_active=True,
                    sent_count=3,
                    steps=3,
                    effective_tokens=prior * 1.6,
                    prompt_tokens=6000,
                    cached_tokens=4200,
                )
            est.observe_session(
                wake_reason=WakeReason.ACTIVE_CYCLE.value,
                was_active=True,
                sent_count=2,
                steps=3,
                effective_tokens=prior * 10.0,
                prompt_tokens=6000,
                cached_tokens=4000,
            )
            _, cal_vars, _ = est.snapshot_entries()
            self.assertGreater(cal_vars["active_turn"].residual_mult, 1.25)
            self.assertLessEqual(cal_vars["active_turn"].residual_mult, 2.5)
            self.assertGreaterEqual(cal_vars["active_turn"].samples, 4.5)

            # 配置包导出携带 variants_json，新实例导入即可冷启动继承 5 类变体校准
            mgr = ConfigPackManager(cfg, db=app.db)
            exported_toml, _ = mgr.export_pack_text(fmt="toml", name="CalPack")
            self.assertIn("variants_json", exported_toml)
        finally:
            await app.stop()

        cfg_new = _make_planner_cfg(self._tmp_dir / "t1_new", self._repo_root)
        app_new = KatBotApp(cfg_new, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            mgr_new = ConfigPackManager(cfg_new, db=app_new.db)
            mgr_new.import_pack_text(
                exported_toml,
                fmt="toml",
                apply_now=True,
                prompt_manager=app_new.prompts,
                psyche=app_new.state.psyche,
            )
            _, imported_vars, _ = app_new.state.psyche.energy_engine.planner.costs.snapshot_entries()
            self.assertGreater(imported_vars["active_turn"].residual_mult, 1.20)
        finally:
            await app_new.stop()

    async def test_2_weekend_weighting_quiet_day_rollover_and_month_end_pacing(self) -> None:
        """验证周六日 1.5× 日额度加权、安静日未用额度 100% 滚入剩余月池、以及月末 26 号匀速消费不萎靡。"""
        cfg = _make_planner_cfg(self._tmp_dir / "t2", self._repo_root)
        cfg.energy.monthly_effective_budget = 12_000_000
        cfg.energy.weekend_budget_mult = 1.5
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            planner = app.state.psyche.energy_engine.planner
            # 2026-06-03 周三 vs 2026-06-06 周六（同样月初 0 消耗起点）
            wed_ts = dt.datetime(2026, 6, 3, 9, 0, 0).timestamp()
            sat_ts = dt.datetime(2026, 6, 6, 9, 0, 0).timestamp()
            _, variants, rates = planner.costs.snapshot_entries()

            p_wed = solve_rhythm_plan_stateless(
                now=wed_ts,
                energy_cfg=cfg.energy,
                rhythm_cfg=cfg.rhythm,
                monthly_base_budget=12_000_000,
                used_month=0.0,
                fed_month=0,
                month_offset=0.0,
                used_awake_day=0.0,
                fed_awake_day=0,
                completed_bouts_today=0,
                current_bout=ActiveBoutEnvelope(),
                sleep_consolidation_needed=True,
                static_prefix_tokens=2000,
                variants=variants,
                rates=rates,
                recompute_next_window=True,
            )
            p_sat = solve_rhythm_plan_stateless(
                now=sat_ts,
                energy_cfg=cfg.energy,
                rhythm_cfg=cfg.rhythm,
                monthly_base_budget=12_000_000,
                used_month=0.0,
                fed_month=0,
                month_offset=0.0,
                used_awake_day=0.0,
                fed_awake_day=0,
                completed_bouts_today=0,
                current_bout=ActiveBoutEnvelope(),
                sleep_consolidation_needed=True,
                static_prefix_tokens=2000,
                variants=variants,
                rates=rates,
                recompute_next_window=True,
            )
            self.assertFalse(p_wed.is_weekend)
            self.assertTrue(p_sat.is_weekend)
            # 周六基础日额度应约为工作日的 1.5 倍（扣除跨过 3 天分母微减影响后 > 1.35×）
            self.assertGreater(p_sat.today_base_budget / p_wed.today_base_budget, 1.35)

            # 安静日自动结转：前 10 天群里冷清一分没花（used_month=0）vs 花了 4M，未花完部分自动抬高后续每日额度
            jun11_ts = dt.datetime(2026, 6, 11, 9, 0, 0).timestamp()
            p_quiet_rollover = solve_rhythm_plan_stateless(
                now=jun11_ts,
                energy_cfg=cfg.energy,
                rhythm_cfg=cfg.rhythm,
                monthly_base_budget=12_000_000,
                used_month=500_000.0,
                fed_month=0,
                month_offset=0.0,
                used_awake_day=0.0,
                fed_awake_day=0,
                completed_bouts_today=0,
                current_bout=ActiveBoutEnvelope(),
                sleep_consolidation_needed=True,
                static_prefix_tokens=2000,
                variants=variants,
                rates=rates,
            )
            p_normal_spend = solve_rhythm_plan_stateless(
                now=jun11_ts,
                energy_cfg=cfg.energy,
                rhythm_cfg=cfg.rhythm,
                monthly_base_budget=12_000_000,
                used_month=4_000_000.0,
                fed_month=0,
                month_offset=0.0,
                used_awake_day=0.0,
                fed_awake_day=0,
                completed_bouts_today=0,
                current_bout=ActiveBoutEnvelope(),
                sleep_consolidation_needed=True,
                static_prefix_tokens=2000,
                variants=variants,
                rates=rates,
            )
            self.assertGreater(p_quiet_rollover.today_base_budget, p_normal_spend.today_base_budget * 1.3)

            # 月末 26 号匀速花掉 83% 月预算 -> month_health 仍接近 1.0，照常排满波次绝不瘫痪
            jun26_ts = dt.datetime(2026, 6, 26, 10, 0, 0).timestamp()
            p_end = solve_rhythm_plan_stateless(
                now=jun26_ts,
                energy_cfg=cfg.energy,
                rhythm_cfg=cfg.rhythm,
                monthly_base_budget=18_000_000,
                used_month=15_000_000.0,
                fed_month=0,
                month_offset=0.0,
                used_awake_day=0.0,
                fed_awake_day=0,
                completed_bouts_today=0,
                current_bout=ActiveBoutEnvelope(),
                sleep_consolidation_needed=True,
                static_prefix_tokens=2000,
                variants=variants,
                rates=rates,
            )
            self.assertGreater(p_end.month_health, 0.85)
            self.assertEqual(p_end.remaining_bouts_today, 3)
        finally:
            await app.stop()

    async def test_3_diurnal_evening_density_overbudget_clamping_and_post_session_replan(self) -> None:
        """验证晚间黄金档间隔更紧凑、预算不足/硬上限时自动截断告警、以及突发消耗后滚动重算间隔。"""
        cfg = _make_planner_cfg(self._tmp_dir / "t3", self._repo_root)
        cfg.energy.evening_activity_weight = 2.0
        cfg.energy.morning_activity_weight = 0.5
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            planner = app.state.psyche.energy_engine.planner
            _, variants, rates = planner.costs.snapshot_entries()

            # 1. 清晨 08:30 vs 傍晚 18:30 同样剩余 2 次活跃波次时，晚间黄金档的下一波等待间隔更紧凑
            t_morn = dt.datetime(2026, 6, 4, 8, 30, 0).timestamp()
            t_eve = dt.datetime(2026, 6, 4, 18, 30, 0).timestamp()
            p_morn = solve_rhythm_plan_stateless(
                now=t_morn,
                energy_cfg=cfg.energy,
                rhythm_cfg=cfg.rhythm,
                monthly_base_budget=18_000_000,
                used_month=0.0,
                fed_month=0,
                month_offset=0.0,
                used_awake_day=0.0,
                fed_awake_day=0,
                completed_bouts_today=1,
                current_bout=ActiveBoutEnvelope(),
                sleep_consolidation_needed=False,
                static_prefix_tokens=2000,
                variants=variants,
                rates=rates,
                recompute_next_window=True,
            )
            p_eve = solve_rhythm_plan_stateless(
                now=t_eve,
                energy_cfg=cfg.energy,
                rhythm_cfg=cfg.rhythm,
                monthly_base_budget=18_000_000,
                used_month=0.0,
                fed_month=0,
                month_offset=0.0,
                used_awake_day=0.0,
                fed_awake_day=0,
                completed_bouts_today=1,
                current_bout=ActiveBoutEnvelope(),
                sleep_consolidation_needed=False,
                static_prefix_tokens=2000,
                variants=variants,
                rates=rates,
                recompute_next_window=True,
            )
            self.assertLess(p_eve.next_active_window_at - t_eve, p_morn.next_active_window_at - t_morn)

            # 2. 用户要求过高（如极低月预算 1.2M 却要求每天 8 次 × 45 分钟活跃）-> 自动截断并给出量化警告
            cfg.energy.rhythm_style = "custom"
            cfg.energy.target_active_bouts_per_day = 8
            cfg.energy.target_active_bout_minutes = 45.0
            p_clamped = solve_rhythm_plan_stateless(
                now=t_morn,
                energy_cfg=cfg.energy,
                rhythm_cfg=cfg.rhythm,
                monthly_base_budget=1_200_000,
                used_month=0.0,
                fed_month=0,
                month_offset=0.0,
                used_awake_day=0.0,
                fed_awake_day=0,
                completed_bouts_today=0,
                current_bout=ActiveBoutEnvelope(),
                sleep_consolidation_needed=True,
                static_prefix_tokens=2000,
                variants=variants,
                rates=rates,
                recompute_next_window=True,
            )
            self.assertTrue(p_clamped.clamped_by_budget or p_clamped.clamped_by_hard_limit)
            self.assertGreaterEqual(len(p_clamped.warnings), 1)
            self.assertLess(p_clamped.remaining_bouts_today, 8)

            # 3. 突发开发者/群友 @ 消耗了大量今日预算后，replan() 自动拉长休息巡检间隔平滑兜底
            cfg.energy.monthly_effective_budget = 6_000_000
            cfg.energy.rhythm_style = "balanced_waves"
            p_before = planner.replan(now=t_morn)
            app.state.psyche.energy_engine.record_usage(
                role="main",
                model="qwen3.8-flash",
                prompt_tokens=130_000,
                now=t_morn + 60,
            )
            p_after = planner.replan(now=t_morn + 120)
            self.assertGreaterEqual(p_after.rest_tick_sec, p_before.rest_tick_sec)
        finally:
            await app.stop()

    async def test_4_bout_envelope_armed_ignition_false_start_and_early_redemption(self) -> None:
        """验证 ActiveBoutEnvelope 与单轮 Turn 解耦、ACTIVE_ARMED 点火、空转假启动不扣波次及 RESTING 提前兑换波次。"""
        cfg = _make_planner_cfg(self._tmp_dir / "t4", self._repo_root)
        cfg.rhythm.sleep_start_hour = 0
        cfg.rhythm.sleep_end_hour = 0
        cfg.memory.enable_background_consolidation = False

        llm = MockLLMClient(
            scripted_responses=[
                # 轮次 1：ACTIVE_ARMED 点火进入波次 #1，聊 1 句并默认保持 active（Turn 结束但 Bout 不断）
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "b1",
                            "send_message",
                            {"chat_id": "group:701", "text": "来水一会儿[表情:笑哭]", "and_close": True},
                        )
                    ],
                    usage={"prompt_tokens": 2200, "cached_tokens": 1200, "completion_tokens": 90},
                ),
                # 轮次 2：波次内第二次接话，显式传 next_mode="rest" 主动结束本次活跃波次
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "b2",
                            "send_message",
                            {
                                "chat_id": "group:701",
                                "text": "先溜去歇会儿",
                                "and_close": True,
                                "next_mode": "rest",
                            },
                        )
                    ],
                    usage={"prompt_tokens": 2300, "cached_tokens": 1600, "completion_tokens": 80},
                ),
                # 轮次 3：RESTING 期间被 @，模型觉得话题投缘传 next_mode="active" 提前兑换下一波次
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            "b3",
                            "send_message",
                            {
                                "chat_id": "group:701",
                                "text": "这个话题我来劲了，展开聊聊",
                                "and_close": True,
                                "next_mode": "active",
                            },
                        )
                    ],
                    usage={"prompt_tokens": 2400, "cached_tokens": 1500, "completion_tokens": 100},
                ),
            ]
        )
        wall_now = dt.datetime(2026, 5, 18, 12).timestamp()
        clock = patch("time.time", return_value=wall_now)
        self.addCleanup(clock.stop)
        mocked_time = clock.start()
        transport = MockTransport()
        app = KatBotApp(cfg, transport=transport, llm=llm, capabilities=[])
        try:
            planner = app.state.psyche.energy_engine.planner
            plan0 = planner.replan(now=wall_now)
            self.assertGreater(plan0.next_active_window_at, wall_now)

            # 1. 将同一天的 next_active_window_at 拨到 10 秒前以模拟已到计划活跃点，但群里 0 未读 -> ACTIVE_ARMED 0-Token 待机
            st_armed = planner._load_runtime_state(wall_now)
            st_armed["next_active_window_at"] = wall_now - 10.0
            planner._save_runtime_state(st_armed)
            plan_armed = planner.evaluate(wall_now)
            self.assertTrue(plan_armed.active_armed)
            should_go, _, _ = planner.should_ignite_active_bout([], now=wall_now)
            self.assertFalse(should_go)

            # 2. 群里来了 2 条新消息 -> 立即点火开启波次 #1 并运行轮次 1
            for i in range(2):
                app.db.append_message(
                    Message(
                        chat_id="group:701",
                        chat_type="group",
                        sender_id=f"u{i}",
                        sender_name=f"群友{i}",
                        content=f"下午好呀 {i}",
                        created_at=wall_now - 5 + i,
                    ),
                    chat_name="水群",
                )
            out1 = await app.scheduler._handle_heartbeat_tick()
            self.assertIsNotNone(out1)
            self.assertEqual(app.rhythm.state, RhythmState.ACTIVE)
            cur_plan = planner.evaluate()
            self.assertTrue(cur_plan.current_bout.active)
            self.assertEqual(cur_plan.current_bout.turns_count, 1)

            # 3. 波次内再来新消息 -> 仍在同一个波次 #1 内累计第 2 轮，显式 next_mode="rest" 后结算 completed_bouts=1
            app.db.append_message(
                Message(
                    chat_id="group:701",
                    chat_type="group",
                    sender_id="u1",
                    sender_name="群友1",
                    content="接着聊",
                    created_at=wall_now,
                ),
                chat_name="水群",
            )
            out2 = await app.scheduler.run_session_once(
                WakeSignal(reason=WakeReason.HEARTBEAT, priority=20, chat_id="group:701")
            )
            self.assertEqual(out2.messages_sent, 1)
            self.assertEqual(app.rhythm.state, RhythmState.RESTING)
            after_bout1 = planner.evaluate()
            self.assertFalse(after_bout1.current_bout.active)
            self.assertEqual(after_bout1.completed_bouts_today, 1)

            # 4. 验证假启动保护：开启一个波次但 0 发言就立刻冷场结束 -> 不扣减今日波次计数！
            fake_bout = planner.start_active_bout(source="test_false_start", force=True)
            self.assertIsNotNone(fake_bout)
            after_fake = planner.end_active_bout()
            self.assertEqual(after_fake.completed_bouts_today, 1)

            mocked_time.return_value = wall_now + HARD_MIN_BOUT_GAP_MIN * 60
            # 5. RESTING 期间被 @，模型传 next_mode="active" -> 自动开启新 ActiveBoutEnvelope！
            app.db.append_message(
                Message(
                    chat_id="group:701",
                    chat_type="group",
                    sender_id="u2",
                    sender_name="群友2",
                    content="@Kat 聊聊独立游戏开发",
                    is_at_bot=True,
                    created_at=mocked_time.return_value,
                ),
                chat_name="水群",
            )
            await app.scheduler.run_session_once(
                WakeSignal(reason=WakeReason.AT_BOT, priority=50, chat_id="group:701")
            )
            self.assertEqual(app.rhythm.state, RhythmState.ACTIVE)
            self.assertTrue(planner.evaluate().current_bout.active)
        finally:
            await app.stop()

    async def test_5_webui_preview_plan_and_console_planner_actions(self) -> None:
        """验证 WebUI /api/overview、POST /api/config/preview-plan 草稿无副作用推演与调试台 planner_action。"""
        cfg = _make_planner_cfg(self._tmp_dir / "t5", self._repo_root)
        cfg.webui.enabled = True
        cfg.webui.host = "127.0.0.1"
        cfg.webui.port = 0
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            async with InProcessWebUIClient(app) as client:
                ov = (await client.get("/api/overview")).json()
                self.assertIn("rhythm_plan", ov)
                self.assertIn("variants", ov["rhythm_plan"])

                # 草稿预览：传入极小月预算与超高波次 -> 返回截断警告，但不污染实际运行配置
                r_prev = await client.post(
                    "/api/config/preview-plan",
                    json={
                        "energy": {
                            "monthly_effective_budget": 1_000_000,
                            "rhythm_style": "custom",
                            "target_active_bouts_per_day": 9,
                            "target_active_bout_minutes": 40,
                        }
                    },
                )
                self.assertEqual(r_prev.status_code, 200)
                p_body = r_prev.json()
                self.assertTrue(p_body["ok"])
                self.assertGreaterEqual(len(p_body["weekday_full"]["warnings"]), 1)
                self.assertEqual(app.cfg.energy.monthly_effective_budget, 15_000_000)

                # 调试台一键开启波次 -> 结束波次 -> 重置变体校准
                r_start = await client.post(
                    "/api/console/action",
                    json={"action": "planner_action", "sub_action": "start_bout"},
                )
                self.assertEqual(r_start.status_code, 200)
                self.assertEqual(r_start.json()["rhythm_state"], "active")
                self.assertTrue(r_start.json()["plan"]["current_bout"]["active"])

                r_end = await client.post(
                    "/api/console/action",
                    json={"action": "planner_action", "sub_action": "end_bout"},
                )
                self.assertEqual(r_end.status_code, 200)
                self.assertEqual(r_end.json()["rhythm_state"], "resting")
                self.assertFalse(r_end.json()["plan"]["current_bout"]["active"])

                r_rst = await client.post(
                    "/api/console/action",
                    json={"action": "planner_action", "sub_action": "reset_variants"},
                )
                self.assertEqual(r_rst.status_code, 200)
                self.assertTrue(r_rst.json()["ok"])
        finally:
            await app.stop()

    async def test_6_model_specialized_token_weights_and_io_profile(self) -> None:
        """验证以主模型输入=1 为基准的定价比例权重自动特化、跨角色相对折算、模型族回退及在线每步输出量校准。"""
        from katbot.config import EmbeddingRouteConfig, LLMRouteConfig, ModelPricingConfig

        cfg = _make_planner_cfg(self._tmp_dir / "t6", self._repo_root)
        cfg.llm.provider = "openai"
        cfg.llm.main = LLMRouteConfig(model="qwen3.8-flash")
        cfg.llm.skim = LLMRouteConfig(model="deepseek-v4.1-flash")
        cfg.llm.embedding = EmbeddingRouteConfig(enabled=True, model="BAAI/bge-m3")
        cfg.llm.pricing["qwen3.8-flash"] = ModelPricingConfig(
            currency="USD", input_per_1m=0.15, cached_input_per_1m=0.016, output_per_1m=0.47
        )
        cfg.llm.pricing["deepseek-v4.1-flash"] = ModelPricingConfig(
            currency="USD", input_per_1m=0.30, cached_input_per_1m=0.006, output_per_1m=1.20
        )
        cfg.llm.pricing["BAAI/bge-m3"] = ModelPricingConfig(
            currency="USD", input_per_1m=0.0, cached_input_per_1m=0.0, output_per_1m=0.0
        )

        # 1. 主模型按真实价格比归一化：输入=1.0, 缓存=0.016/0.15=0.106667, 输出=0.47/0.15=3.133333
        w_in, w_cache, w_out, src = cfg.llm.resolve_token_weights(cfg.energy, role="main")
        self.assertAlmostEqual(w_in, 1.0, places=5)
        self.assertAlmostEqual(w_cache, 0.016 / 0.15, places=5)
        self.assertAlmostEqual(w_out, 0.47 / 0.15, places=5)
        self.assertIn("pricing:qwen3.8-flash", src)

        # 子模型相对主模型输入单价折算：输入=0.30/0.15=2.0, 缓存=0.006/0.15=0.04, 输出=1.20/0.15=8.0
        sk_in, sk_cache, sk_out, _ = cfg.llm.resolve_token_weights(cfg.energy, role="skim")
        self.assertAlmostEqual(sk_in, 2.0, places=5)
        self.assertAlmostEqual(sk_cache, 0.04, places=5)
        self.assertAlmostEqual(sk_out, 8.0, places=5)

        # 免费 Embedding 权重为 0，不虚扣主对话预算
        em_in, em_cache, em_out, _ = cfg.llm.resolve_token_weights(cfg.energy, role="embedding")
        self.assertEqual((em_in, em_cache, em_out), (0.0, 0.0, 0.0))
        app_free = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            day = dt.datetime(2026, 5, 18, 12)
            cost = app_free.state.psyche.energy_engine.record_usage(
                role="embedding", model="BAAI/bge-m3", prompt_tokens=1000, now=day.timestamp(),
            )
            self.assertEqual(cost, 0.0)
            daily = app_free.db.get_day_token_summary(day.date().isoformat())
            self.assertEqual(daily["calls"], 1)
            self.assertEqual(daily["prompt_tokens"], 1000)
            self.assertEqual(daily["effective_tokens"], 0.0)
        finally:
            await app_free.stop()

        # 金额折算实现 1:1 零误差（est_cost == max_cost == $1.50 / 10M eff）
        cost_10m = cfg.llm.estimate_effective_tokens_cost(10_000_000, cfg.energy, role="main")
        self.assertIsNotNone(cost_10m)
        self.assertAlmostEqual(cost_10m["est_cost"], 1.50, places=4)
        self.assertAlmostEqual(cost_10m["max_cost"], 1.50, places=4)

        # 2. 未填 [pricing] 时自动按模型族特征特化（如 claude -> 1 : 0.1 : 5.0）；关闭开关则回退手动配置
        cfg.llm.pricing.clear()
        cfg.llm.main.model = "claude-haiku-5-5"
        f_in, f_cache, f_out, f_src = cfg.llm.resolve_token_weights(cfg.energy, role="main")
        self.assertEqual((f_in, f_cache, f_out), (1.0, 0.1, 5.0))
        self.assertEqual(f_src, "family:claude")

        cfg.energy.auto_weights_from_pricing = False
        m_in, m_cache, m_out, m_src = cfg.llm.resolve_token_weights(cfg.energy, role="main")
        self.assertEqual((m_in, m_cache, m_out, m_src), (1.0, 0.2, 3.0, "manual"))
        cfg.energy.auto_weights_from_pricing = True

        # 3. VariantCostEstimator 随模型权重 + 在线实测 completion_tokens/step 同步演化，换模型自动清空旧模型输出偏移
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            est = app.state.psyche.energy_engine.planner.costs
            est.observe_session(
                wake_reason=WakeReason.ACTIVE_CYCLE.value,
                was_active=True,
                sent_count=3,
                steps=2,
                effective_tokens=22_000.0,
                prompt_tokens=6_000,
                cached_tokens=4_500,
                completion_tokens=1_600,  # 800 out/step
            )
            _, v_claude, _ = est.snapshot_entries()
            self.assertAlmostEqual(v_claude["active_turn"].avg_out_per_step, 800.0, places=1)

            cfg.llm.main.model = "qwen3.8-flash"
            est.bind_runtime(full_cfg=cfg)
            _, v_qwen, _ = est.snapshot_entries()
            self.assertEqual(v_qwen["active_turn"].avg_out_per_step, 0.0)
            self.assertLess(
                v_qwen["active_turn"].structural_prior_tokens,
                v_claude["active_turn"].structural_prior_tokens,
            )
        finally:
            await app.stop()

    async def test_7_rhythm_bout_sync_reschedule_and_webui_fields(self) -> None:
        """验证 v1.16.2 节律与活跃波次双向一致性、调度器提前打断长休眠及 WebUI 展示字段对齐。"""
        import time
        
        now_hr = dt.datetime.now().hour
        cfg = _make_planner_cfg(self._tmp_dir / "t7", self._repo_root)
        cfg.rhythm.sleep_start_hour = (now_hr + 4) % 24
        cfg.rhythm.sleep_end_hour = (now_hr + 7) % 24
        cfg.rhythm.active_idle_decay_sec = 120.0
        cfg.rhythm.message_debounce_sec = 0.0
        cfg.webui.enabled = True
        cfg.webui.port = 0
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            await app.scheduler.start()
            planner = app.state.psyche.energy_engine.planner
            assert planner is not None

            # 1. ActiveBoutEnvelope.to_dict 包含 elapsed_sec / elapsed_min / planned_duration_sec / planned_duration_min
            t0 = time.time() - 180.0
            bout = planner.start_active_bout(now=t0, source="console", force=True)
            assert bout is not None
            app.state.psyche.rhythm.enter_active(t0)
            bd = bout.to_dict(t0 + 180.0)
            self.assertAlmostEqual(bd["elapsed_sec"], 180.0, delta=0.5)
            self.assertAlmostEqual(bd["elapsed_min"], 3.0, delta=0.1)
            self.assertGreater(bd["planned_duration_sec"], 0.0)
            self.assertAlmostEqual(bd["planned_duration_sec"] / 60.0, bd["planned_duration_min"], delta=0.2)

            # 2. 空闲超过 active_idle_decay_sec 后，请求 WebUI /api/overview 必须同步收敛 rhythm 与 bout（绝不分裂）
            async with InProcessWebUIClient(app) as client:
                r_ov = await client.get("/api/overview")
                self.assertEqual(r_ov.status_code, 200)
                ov = r_ov.json()
                self.assertEqual(ov["psyche"]["rhythm"]["state"], "resting")
                self.assertFalse(ov["rhythm_plan"]["current_bout"]["active"])

                # 3. 反向一致性：波次自然到期时 maybe_decay_rhythm 必须把 ACTIVE 同步切回 RESTING
                t_exp = time.time() - 3600.0
                b2 = planner.start_active_bout(now=t_exp, source="console", force=True)
                assert b2 is not None
                app.state.psyche.rhythm.enter_active(time.time())
                self.assertEqual(app.state.psyche.rhythm.state.value, "active")
                app.state.maybe_decay_rhythm(time.time())
                self.assertEqual(app.state.psyche.rhythm.state.value, "resting")
                self.assertFalse(planner.evaluate().current_bout.active)

                # 4. 孤儿波次自愈：若数据库残留 active bout 但 rhythm=RESTING，maybe_decay_rhythm 自动收口
                b3 = planner.start_active_bout(now=time.time(), source="console", force=True)
                assert b3 is not None
                self.assertEqual(app.state.psyche.rhythm.state.value, "resting")
                app.state.maybe_decay_rhythm(time.time())
                self.assertFalse(planner.evaluate().current_bout.active)

                # 5. 调度器处于长 RESTING 休眠时，WebUI 点击 start_bout 应立即打断休眠并在短时间内触发活跃心跳唤醒
                app.db.upsert_chat("group:777", "group", "节律测试群")
                app.db.append_message(
                    Message(
                        chat_id="group:777",
                        chat_type="group",
                        sender_id="u1",
                        sender_name="阿明",
                        content="有人在吗",
                        created_at=time.time() - 10.0,
                    )
                )
                r_start = await client.post(
                    "/api/console/action",
                    json={"action": "planner_action", "sub_action": "start_bout"},
                )
                self.assertEqual(r_start.status_code, 200)
                self.assertEqual(r_start.json()["rhythm_state"], "active")
                self.assertTrue(r_start.json()["plan"]["current_bout"]["active"])

                # 等待至多 2 秒，确认调度器被 reschedule 打断长休眠并执行了至少 1 轮唤醒（而非卡死 45 分钟）
                woke = False
                for _ in range(40):
                    lw = app.state.short_term.load_last_wake()
                    if lw is not None and lw.started_at > 0:
                        woke = True
                        break
                    await asyncio.sleep(0.05)
                self.assertTrue(woke, "手动开启活跃波次后调度器应立即打断长休眠并执行心跳唤醒")

                # 7. 前端模板使用 elapsed_min / planned_duration_min 与 sc.pending_spans
                html = (await client.get("/")).text
                self.assertIn("bout.elapsed_min", html)
                self.assertIn("bout.planned_duration_min", html)
                self.assertIn("sc.pending_spans", html)
        finally:
            await app.stop()

    async def test_idle_reconciliation_never_runs_budget_solver(self) -> None:
        cfg = _make_planner_cfg(self._tmp_dir / "idle", self._repo_root)
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            planner = app.state.psyche.energy_engine.planner
            with patch.object(planner, "evaluate", side_effect=AssertionError("budget solver on idle ingress")):
                noon = dt.datetime(2026, 5, 18, 12).timestamp()
                night = dt.datetime(2026, 5, 19, 4).timestamp()
                self.assertEqual(app.state.maybe_decay_rhythm(noon), RhythmState.RESTING)
                self.assertEqual(app.state.maybe_decay_rhythm(night), RhythmState.SLEEPING)
                self.assertEqual(app.state.maybe_decay_rhythm(night + 1), RhythmState.SLEEPING)
        finally:
            await app.stop()

    async def test_expired_bout_cleared_before_direct_wake_stays_closed(self) -> None:
        cfg = _make_planner_cfg(self._tmp_dir / "expired", self._repo_root)
        cfg.rhythm.active_idle_decay_sec = 7200
        llm = MockLLMClient([LLMResponse(tool_calls=[ToolCall("c", "close_session", {})])])
        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        try:
            planner = app.state.psyche.energy_engine.planner
            start = dt.datetime(2026, 5, 18, 12).timestamp()
            self.assertTrue(app.state.psyche.enter_active(start))
            end = planner.evaluate(start).current_bout.planned_end_at
            planner.end_active_bout(end)
            self.assertEqual(app.rhythm.state, RhythmState.ACTIVE)
            with patch("time.time", return_value=end + 1):
                out = await app.scheduler.run_session_once(WakeSignal(reason=WakeReason.SPECIAL_PRIVATE))
            self.assertEqual(out.next_wake_hint, "rest")
            self.assertEqual(app.rhythm.state, RhythmState.RESTING)
            self.assertFalse(planner.evaluate(end + 1).current_bout.active)
        finally:
            await app.stop()

    async def test_dashboard_cannot_end_bout_until_running_turn_settles(self) -> None:
        cfg = _make_planner_cfg(self._tmp_dir / "inflight", self._repo_root)
        cfg.rhythm.active_idle_decay_sec = 120
        entered, resume = asyncio.Event(), asyncio.Event()
        llm = MockLLMClient()

        async def blocked_chat(*args, **kwargs):
            entered.set()
            await resume.wait()
            return LLMResponse(tool_calls=[ToolCall("close", "close_session", {})])

        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        try:
            start = dt.datetime(2026, 5, 18, 12).timestamp()
            planner = app.state.psyche.energy_engine.planner
            _, _, initial = planner.costs.snapshot_entries()
            self.assertTrue(app.state.psyche.enter_active(start))
            deadline = planner.evaluate(start).current_bout.planned_end_at
            with patch("time.time", return_value=start) as clock, patch.object(llm, "chat", side_effect=blocked_chat):
                task = asyncio.create_task(app.scheduler.run_session_once(WakeSignal(reason=WakeReason.HEARTBEAT)))
                try:
                    await asyncio.wait_for(entered.wait(), timeout=2)
                    webui = WebUIServer(app)
                    for now in (start + cfg.rhythm.active_idle_decay_sec + 1, deadline + 1):
                        clock.return_value = now
                        overview = webui._build_overview()
                        self.assertEqual(overview["psyche"]["rhythm"]["state"], "active")
                        self.assertTrue(overview["rhythm_plan"]["current_bout"]["active"])
                finally:
                    resume.set()
                    outcome = await task
            self.assertEqual(outcome.close_reason, "model_closed")
            plan = planner.evaluate(deadline + 1)
            self.assertFalse(plan.current_bout.active)
            self.assertEqual(plan.completed_bouts_today, 1)
            _, _, rates = planner.costs.snapshot_entries()
            self.assertLess(rates["active_turns_per_min"], initial["active_turns_per_min"])
        finally:
            await app.stop()

    async def test_model_redemption_requires_hard_count_and_gap_even_with_funds(self) -> None:
        cfg = _make_planner_cfg(self._tmp_dir / "hard_bounds", self._repo_root)
        cfg.energy.monthly_effective_budget = 100_000_000
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            planner = app.state.psyche.energy_engine.planner
            now = dt.datetime(2026, 5, 18, 12).timestamp()
            for count, elapsed in (
                (HARD_MAX_BOUTS_PER_DAY, 3600), (0, HARD_MIN_BOUT_GAP_MIN * 60 - 1),
            ):
                with self.subTest(count=count, elapsed=elapsed):
                    st = planner._load_runtime_state(now)
                    st.update(completed_bouts=count, last_bout_ended_at=now - elapsed)
                    planner._save_runtime_state(st)
                    self.assertIsNone(app.state.elevate_session_to_active(now))
                    app.state.on_session_finished(next_mode="active", now=now)
                    self.assertEqual(app.rhythm.state, RhythmState.RESTING)
                    self.assertFalse(planner.evaluate(now).current_bout.active)

            app.state.on_session_finished(next_mode="active", now=now + 1)
            self.assertTrue(planner.evaluate(now + 1).current_bout.active)
            app.state.on_session_finished(next_mode="rest", now=now + 2)

            st = planner._load_runtime_state(now + 3)
            st["completed_bouts"] = HARD_MAX_BOUTS_PER_DAY
            planner._save_runtime_state(st)
            budget = app.state.begin_session(
                WakeSignal(reason=WakeReason.ACTIVE_CYCLE, meta={"manual_wake": True}), now + 3,
            )
            self.assertTrue(budget.is_active)
            self.assertTrue(budget.psyche.energy.plan.current_bout.active)
            self.assertIsNone(planner.start_active_bout(
                now + 3, force=True, month_offset=-cfg.energy.monthly_effective_budget,
            ))
        finally:
            await app.stop()

    async def test_sleep_reserve_uses_eligible_time_in_planned_sleep_window(self) -> None:
        cfg = _make_planner_cfg(self._tmp_dir / "night", self._repo_root)
        cfg.rhythm.sleep_start_hour = 22
        cfg.rhythm.sleep_end_hour = 7
        cfg.memory.enable_background_consolidation = True
        cfg.memory.consolidation_schedule = "sleep_nightly"
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            planner = app.state.psyche.energy_engine.planner
            run = dt.datetime(2026, 5, 18, 22)
            app.db.set_state("sleep_consolidation_state", {
                "last_run_at": run.timestamp(), "last_run_day": run.date().isoformat(),
            })
            now = run.replace(minute=15).timestamp()
            cfg.memory.sleep_consolidation_min_interval_hours = 2
            self.assertGreater(planner.evaluate(now).sleep_reserve_tokens, 0)
            cfg.memory.sleep_consolidation_min_interval_hours = 9
            self.assertEqual(planner.evaluate(now).sleep_reserve_tokens, 0)

            # An elapsed cooldown alone is insufficient when the entire sleep is on last_run_day.
            cfg.rhythm.sleep_start_hour = 1
            cfg.rhythm.sleep_end_hour = 8
            run = run.replace(hour=1)
            app.db.set_state("sleep_consolidation_state", {
                "last_run_at": run.timestamp(), "last_run_day": run.date().isoformat(),
            })
            cfg.memory.sleep_consolidation_min_interval_hours = 1
            self.assertEqual(planner.evaluate(run.replace(hour=5).timestamp()).sleep_reserve_tokens, 0)
        finally:
            await app.stop()

    async def test_sleep_feed_and_usage_remain_in_day_allocation_after_waking(self) -> None:
        cfg = _make_planner_cfg(self._tmp_dir / "ledger", self._repo_root)
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            engine = app.state.psyche.energy_engine
            planner = engine.planner
            feed = dt.datetime(2026, 5, 18, 6)
            app.db.add_token_feed(
                day_key=feed.date().isoformat(), amount=50_000, mood_bonus=0, created_at=feed.timestamp(),
            )
            usage = engine.record_usage(role="memory", model="qwen3.8-flash", prompt_tokens=1000, now=feed.timestamp())
            for hr, minute in ((6, 0), (6, 1), (8, 0)):
                with self.subTest(hour=hr, minute=minute):
                    plan = planner.evaluate(feed.replace(hour=hr, minute=minute).timestamp())
                    self.assertEqual(plan.fed_today, 50_000)
                    self.assertAlmostEqual(plan.used_today, usage)
            next_day = planner.evaluate(dt.datetime(2026, 5, 19, 1).timestamp())
            self.assertEqual(next_day.fed_today, 0)
            self.assertEqual(next_day.used_today, 0)
        finally:
            await app.stop()

    async def test_forced_nightly_run_calibrates_only_its_own_bill(self) -> None:
        cfg = _make_planner_cfg(self._tmp_dir / "nightly_cost", self._repo_root)
        cfg.memory.enable_background_consolidation = True
        cfg.memory.consolidation_schedule = "off"
        llm = MockLLMClient()
        app = KatBotApp(cfg, transport=MockTransport(), llm=llm, capabilities=[])
        try:
            now = dt.datetime(2026, 5, 18, 12).timestamp()
            engine = app.state.psyche.energy_engine
            planner = engine.planner
            _, initial, _ = planner.costs.snapshot_entries()
            expected = engine.compute_effective_tokens(
                role="memory", model="qwen3.8-flash", prompt_tokens=8_000, completion_tokens=120,
            )

            async def billed_chat(*args, role, usage_meta, **kwargs):
                self.assertEqual(role, "memory")
                engine.record_usage(
                    role=role, model="qwen3.8-flash", prompt_tokens=80_000,
                    meta={"session_id": "unrelated-memory-work"}, now=now,
                )
                llm._emit_usage(
                    role=role, model="qwen3.8-flash", prompt_tokens=8_000, cached_tokens=0,
                    completion_tokens=120, reasoning_tokens=0, meta=usage_meta,
                )
                return LLMResponse(content='{"operations": [], "profile_updates": []}')

            with patch("time.time", return_value=now), patch.object(llm, "chat", side_effect=billed_chat):
                self.assertFalse((await app.state.maybe_run_sleep_consolidation(now=now))["ran"])
                stats = await app.state.maybe_run_sleep_consolidation(now=now, force=True)
            self.assertTrue(stats["ran"])
            self.assertAlmostEqual(stats["effective_tokens"], expected)
            _, calibrated, _ = planner.costs.snapshot_entries()
            self.assertEqual(calibrated["sleep_consolidate"].samples, initial["sleep_consolidate"].samples + 1)
        finally:
            await app.stop()

    async def test_rest_heartbeat_ema_counts_empty_and_reply_once(self) -> None:
        cfg = _make_planner_cfg(self._tmp_dir / "patrol", self._repo_root)
        cfg.rhythm.active_cycle_enabled = False
        cfg.rhythm.message_debounce_sec = 0
        cfg.energy.proactive_enabled = False
        cfg.memory.enable_background_consolidation = False
        app = KatBotApp(
            cfg, transport=MockTransport(), capabilities=[],
            llm=MockLLMClient([LLMResponse(tool_calls=[ToolCall(
                "reply", "send_message", {"chat_id": "group:42", "text": "你好", "and_close": True},
            )])]),
        )
        try:
            planner = app.state.psyche.energy_engine.planner
            _, _, initial = planner.costs.snapshot_entries()
            expected_wake_prob = initial["rest_wake_prob"]
            now = dt.datetime(2026, 5, 18, 12).timestamp()
            with patch("time.time", return_value=now):
                for _ in range(9):
                    self.assertIsNone(await app.scheduler._handle_heartbeat_tick())
                    expected_wake_prob = round(max(0.12, expected_wake_prob * 0.92), 3)
                app.db.append_message(Message(
                    chat_id="group:42", chat_type="group", sender_id="u1", sender_name="群友",
                    content="@Kat 你好", is_at_bot=True, created_at=now - 1,
                ))
                outcome = await app.scheduler._handle_heartbeat_tick()
            self.assertIsNotNone(outcome)
            self.assertEqual(outcome.messages_sent, 1)
            _, _, rates = planner.costs.snapshot_entries()
            self.assertEqual(rates["rest_wake_prob"], round(expected_wake_prob * 0.92 + 0.08, 3))
            self.assertEqual(rates["rest_reply_prob"], round(initial["rest_reply_prob"] * 0.90 + 0.10, 3))
        finally:
            await app.stop()

    async def test_learned_diurnal_and_weekday_weights_from_messages(self) -> None:
        """验证规划器从 messages 表平滑学习 24h 与星期活跃曲线，并支持开关与手动 weekday_weights 覆写。"""
        cfg = _make_planner_cfg(self._tmp_dir / "learned_weights", self._repo_root)
        cfg.energy.auto_activity_weights = True
        cfg.energy.activity_learn_days = 14
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            # 构造过去 5 个不同星期（周一~周五）的消息：上午 10 点巨热、傍晚 18 点很冷，且周三流量远高于周四
            base_monday = dt.datetime(2026, 6, 8, 10, 0, 0)  # 周一
            for day_off, count_10h, count_18h in [
                (0, 60, 5),   # 周一
                (1, 60, 5),   # 周二
                (2, 220, 10), # 周三（最热）
                (3, 20, 5),   # 周四（最冷）
                (4, 60, 5),   # 周五
            ]:
                t_10 = (base_monday + dt.timedelta(days=day_off)).timestamp()
                t_18 = (base_monday + dt.timedelta(days=day_off, hours=8)).timestamp()
                for i in range(count_10h):
                    app.db.append_message(
                        Message("group:1", "group", "u1", "甲", f"早安{i}", created_at=t_10 + i),
                        chat_name="测试群",
                    )
                for i in range(count_18h):
                    app.db.append_message(
                        Message("group:1", "group", "u2", "乙", f"晚安{i}", created_at=t_18 + i),
                        chat_name="测试群",
                    )

            now_ts = dt.datetime(2026, 6, 13, 9, 0, 0).timestamp()
            planner = app.state.psyche.energy_engine.planner
            plan = planner.evaluate(now_ts, recompute_window=True)
            ap = plan.activity_profile
            self.assertEqual(ap["source"], "learned")
            self.assertGreater(ap["hourly_blend"], 0.4)
            self.assertGreater(ap["weekday_blend"], 0.2)
            # 上午 10 点实测权重应显著反超傍晚 18 点（覆盖默认 早0.65 < 晚1.60 先验）
            self.assertGreater(ap["hourly_weights"][10], ap["hourly_weights"][18])
            # 周三 (idx=2) 学到的权重应高于周四 (idx=3)
            self.assertGreater(plan.weekday_weights[2], plan.weekday_weights[3])

            # 若用户显式提供 7 天 weekday_weights，必须尊重用户手写值
            cfg.energy.weekday_weights = [1.0, 1.0, 0.8, 1.8, 1.0, 1.2, 1.2]
            planner.set_full_config(cfg)
            plan_manual_wd = planner.evaluate(now_ts, recompute_window=True)
            self.assertAlmostEqual(plan_manual_wd.weekday_weights[2], 0.8, places=2)
            self.assertAlmostEqual(plan_manual_wd.weekday_weights[3], 1.8, places=2)

            # 关闭 auto_activity_weights 后完全回到纯静态三段先验
            cfg.energy.weekday_weights = []
            cfg.energy.auto_activity_weights = False
            planner.set_full_config(cfg)
            plan_prior = planner.evaluate(now_ts, recompute_window=True)
            self.assertEqual(plan_prior.activity_profile["source"], "prior")
            self.assertLess(
                plan_prior.activity_profile["hourly_weights"][10],
                plan_prior.activity_profile["hourly_weights"][18],
            )
        finally:
            await app.stop()

    async def test_planner_single_track_does_not_write_legacy_battery_or_calibration(self) -> None:
        """验证 planner_enabled=True 时不再双轨读写旧 social_battery/energy_calibration，且忽略遗留 recharging 脏标记。"""
        cfg = _make_planner_cfg(self._tmp_dir / "single_track", self._repo_root)
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            eng = app.state.psyche.energy_engine
            eng.record_usage(role="main", model="qwen3.8-flash", prompt_tokens=5000, cached_tokens=2000, completion_tokens=300)
            eng.record_session_activity(
                sent_count=1,
                steps=2,
                session_effective_tokens=4200.0,
                was_active=False,
                wake_reason="heartbeat",
                prompt_tokens=5000,
                cached_tokens=2000,
                completion_tokens=300,
            )
            eng.apply_feed(10_000)
            self.assertIsNone(app.db.get_state("social_battery"))
            self.assertIsNone(app.db.get_state("energy_calibration"))
            self.assertIsNone(app.db.get_state("energy_recharging"))
            self.assertIsNotNone(app.db.get_state("cost_variants"))
            self.assertIsNotNone(app.db.get_state("rhythm_planner"))

            # 即使旧库中残留 social_battery.recharging=True，规划器单轨下 is_recharging() 也只认月度耗尽
            app.db.set_state("social_battery", {"battery": 10.0, "recharging": True, "window_cooldown": True})
            self.assertFalse(eng.is_recharging())
        finally:
            await app.stop()


    async def test_monthly_budget_hot_reload_and_feed_no_double_count_with_planner(self) -> None:
        """验证开启 RhythmPlanner 时，热改 monthly_effective_budget 立即反映到剩余月池，且投喂不重复计入。"""
        from katbot.state.energy import local_day_key

        cfg = _make_planner_cfg(self._tmp_dir / "hot_reload_budget", self._repo_root)
        cfg.energy.monthly_effective_budget = 10_000_000
        app = KatBotApp(cfg, transport=MockTransport(), llm=MockLLMClient(), capabilities=[])
        try:
            eng = app.state.psyche.energy_engine
            t_cur = dt.datetime(2026, 6, 15, 14, 0, 0).timestamp()
            eng.record_usage(role="main", model="qwen3.8-flash", prompt_tokens=200_000, now=t_cur)
            snap_before = eng.evaluate(t_cur)
            self.assertAlmostEqual(snap_before.remaining_month, 9_800_000.0, delta=50.0)

            # Hot-reload monthly budget downward -> remaining_month shifts immediately
            cfg.energy.monthly_effective_budget = 6_000_000
            snap_after = eng.evaluate(t_cur)
            self.assertAlmostEqual(snap_after.remaining_month, 5_800_000.0, delta=50.0)

            # Feed 50,000 tokens -> increases remaining_month by exactly 50,000 (no double-count)
            app.db.add_token_feed(
                day_key=local_day_key(t_cur),
                amount=50_000,
                mood_bonus=3.0,
                note="加鸡腿",
                created_at=t_cur,
            )
            eng.apply_feed(50_000, now=t_cur)
            snap_fed = eng.evaluate(t_cur)
            self.assertAlmostEqual(snap_fed.remaining_month, 5_850_000.0, delta=50.0)
        finally:
            await app.stop()


if __name__ == "__main__":
    unittest.main()
