"""WebUI「调试台（Developer Debug Console）」API 路由处理器（katbot.webui.console_routes）。

独立于 `server.py` 拆分为专门路由模块，避免主服务器继续膨胀：
- `GET  /api/console/events`          —— 查看待送达的 Console Message 队列与历史手动干预审计日志
- `POST /api/console/action`          —— 统一执行开发者手动状态变更（投喂/心情/精力/记忆/档案/节律/纯消息），
                                         可选附带 `console_message` 通知 AI，可选 `wake_now=true` 立即唤醒
- `POST /api/console/events/dismiss`  —— 撤销某条尚未被 AI 消费的待送达 Console Message
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from ..store.models import WakeReason, WakeSignal

if TYPE_CHECKING:
    from ..app import KatBotApp


def build_console_events_payload(app: KatBotApp, *, limit: int = 50) -> dict[str, Any]:
    """汇总当前待消费的 Console Message 队列与最近干预历史。"""
    console = app.state.console
    pending, legacy_feeds = console.peek_pending_for_wake()
    recent = console.list_recent_events(limit=limit)
    return {
        "now": time.time(),
        "pending": pending,
        "legacy_feeds": legacy_feeds,
        "recent": recent,
    }


def _maybe_trigger_wake(app: KatBotApp, *, wake_now: bool, summary: str) -> bool:
    if not wake_now:
        return False
    return app.scheduler.submit_signal(
        WakeSignal(
            reason=WakeReason.CUSTOM_HOOK,
            priority=75,
            chat_id=None,
            summary=summary or "收到来自开发者调试台的状态调整与控制台消息",
            interrupt_active=True,
            meta={"from_console": True},
        )
    )


async def handle_console_action(app: KatBotApp, payload: dict[str, Any]) -> dict[str, Any]:
    """统一分发 WebUI 调试台 POST /api/console/action 请求。"""
    action = str(payload.get("action") or "").strip().lower()
    notify_ai = bool(payload.get("notify_ai", False))
    console_message = str(payload.get("console_message") or "").strip()
    wake_now = bool(payload.get("wake_now", False))
    console = app.state.console

    if action == "token_feed":
        try:
            amount = int(payload.get("amount") or 0)
        except (TypeError, ValueError) as exc:
            raise ValueError("amount 必须为正整数") from exc
        if amount <= 0 or amount > 10_000_000:
            raise ValueError("amount 必须在 1 到 10,000,000 之间")
        note = str(payload.get("note") or "").strip()[:120]
        # 投喂默认通知 AI（除非显式传 notify_ai=false）
        eff_notify = bool(payload.get("notify_ai", True))
        res = console.feed_tokens(
            amount,
            note=note,
            source="webui",
            notify_ai=eff_notify,
            console_message=console_message,
        )
        res["cost"] = app.cfg.llm.estimate_effective_tokens_cost(amount, app.cfg.energy)
        woke = _maybe_trigger_wake(
            app,
            wake_now=wake_now,
            summary=console_message or f"开发者刚通过调试台投喂了 +{amount:,} Token",
        )
        if not woke:
            app.scheduler.reschedule()
        return {"ok": True, "action": action, "woke_now": woke, **res}

    if action == "mood_adjust":
        def _opt_float(k: str) -> float | None:
            v = payload.get(k)
            if v is None or v == "":
                return None
            return float(v)

        res = console.adjust_mood(
            score=_opt_float("score"),
            delta=_opt_float("delta"),
            long_ema=_opt_float("long_ema"),
            pos_gain=_opt_float("pos_gain"),
            neg_gain=_opt_float("neg_gain"),
            delta_bias=_opt_float("delta_bias"),
            last_vibe=str(payload.get("last_vibe") or "console"),
            notify_ai=notify_ai,
            console_message=console_message,
            source="webui",
        )
        woke = _maybe_trigger_wake(
            app, wake_now=wake_now, summary=console_message or "开发者在调试台调整了你的心情状态"
        )
        return {"ok": True, "action": action, "woke_now": woke, **res}

    if action == "energy_adjust":
        def _opt_float(k: str) -> float | None:
            v = payload.get(k)
            if v is None or v == "":
                return None
            return float(v)

        raw_rech = payload.get("recharging")
        recharging_val: bool | None = (
            None if raw_rech in (None, "") else bool(raw_rech)
        )
        raw_wcd = payload.get("window_cooldown")
        wcd_val: bool | None = None if raw_wcd in (None, "") else bool(raw_wcd)
        res = console.adjust_energy(
            mode=str(payload.get("mode") or "percent"),
            battery_pct=_opt_float("battery_pct"),
            window_5h_val=_opt_float("window_5h_val"),
            hour_val=_opt_float("hour_val"),
            day_val=_opt_float("day_val"),
            week_val=_opt_float("week_val"),
            month_val=_opt_float("month_val"),
            refill_all=bool(payload.get("refill_all", False)),
            clear_chatter=bool(payload.get("clear_chatter", False)),
            recharging=recharging_val,
            window_cooldown=wcd_val,
            reset_calibration=bool(payload.get("reset_calibration", False)),
            energy_ema=_opt_float("energy_ema"),
            tick_pace_mult=_opt_float("tick_pace_mult"),
            at_willingness_mult=_opt_float("at_willingness_mult"),
            proactive_pace_mult=_opt_float("proactive_pace_mult"),
            notify_ai=notify_ai,
            console_message=console_message,
            source="webui",
        )
        woke = _maybe_trigger_wake(
            app, wake_now=wake_now, summary=console_message or "开发者在调试台调整了你的精力额度"
        )
        if not woke:
            app.scheduler.reschedule()
        return {"ok": True, "action": action, "woke_now": woke, **res}

    if action in ("memory_add", "memory_update", "memory_delete"):
        op_map = {"memory_add": "add", "memory_update": "update", "memory_delete": "delete"}
        def _opt_float(k: str) -> float | None:
            v = payload.get(k)
            if v is None or v == "":
                return None
            return float(v)

        mid_raw = payload.get("memory_id")
        mid = int(mid_raw) if mid_raw not in (None, "") else None
        res = await console.mutate_memory(
            op=op_map[action],
            memory_id=mid,
            scope_type=str(payload.get("scope_type") or "self"),
            scope_id=str(payload.get("scope_id") or "global"),
            category=str(payload.get("category") or "fact"),
            content=payload.get("content") if "content" in payload else None,
            keywords=payload.get("keywords") if "keywords" in payload else None,
            importance=_opt_float("importance"),
            confidence=_opt_float("confidence"),
            status=str(payload["status"]) if payload.get("status") else None,
            hard_delete=bool(payload.get("hard_delete", False)),
            notify_ai=notify_ai,
            console_message=console_message,
            source="webui",
        )
        woke = _maybe_trigger_wake(
            app, wake_now=wake_now, summary=console_message or "开发者在调试台更新了你的长期记忆"
        )
        return {"ok": True, "action": action, "woke_now": woke, **res}

    if action == "profile_adjust":
        def _opt_float(k: str) -> float | None:
            v = payload.get(k)
            if v is None or v == "":
                return None
            return float(v)

        res = console.adjust_profile(
            user_id=str(payload.get("user_id") or "").strip(),
            affinity=_opt_float("affinity"),
            affinity_delta=_opt_float("affinity_delta"),
            familiarity=str(payload["familiarity"]) if payload.get("familiarity") else None,
            impression=payload.get("impression") if "impression" in payload else None,
            canonical_name=payload.get("canonical_name") if "canonical_name" in payload else None,
            clear_at_penalties=bool(payload.get("clear_at_penalties", False)),
            notify_ai=notify_ai,
            console_message=console_message,
            source="webui",
        )
        woke = _maybe_trigger_wake(
            app, wake_now=wake_now, summary=console_message or "开发者在调试台调整了人物档案"
        )
        return {"ok": True, "action": action, "woke_now": woke, **res}

    if action == "rhythm_adjust":
        res = console.adjust_rhythm(
            target_state=str(payload.get("target_state") or ""),
            notify_ai=notify_ai,
            console_message=console_message,
            source="webui",
        )
        woke = _maybe_trigger_wake(
            app, wake_now=wake_now, summary=console_message or "开发者在调试台切换了你的节律状态"
        )
        if not woke:
            app.scheduler.reschedule(run_tick_now=(res.get("rhythm_state") == "active"))
        return {"ok": True, "action": action, "woke_now": woke, **res}

    if action == "console_message":
        res = console.send_console_message(console_message, source="webui")
        woke = _maybe_trigger_wake(
            app, wake_now=wake_now, summary=console_message[:120]
        )
        return {"ok": True, "action": action, "woke_now": woke, **res}

    if action == "sleep_consolidate":
        force = bool(payload.get("force", True))
        stats = await app.state.maybe_run_sleep_consolidation(force=force)
        ev = console.record_event(
            action="sleep_consolidate",
            changes={"force": force, "stats": stats},
            notify_ai=notify_ai,
            console_message=console_message or (
                f"开发者手动触发了一次全局记忆整理（applied={stats.get('applied', 0)}, profiles={stats.get('profiles_updated', 0)}）。"
                if notify_ai
                else ""
            ),
            source="webui",
        )
        return {"ok": True, "action": action, "stats": stats, "event": ev}

    if action == "planner_action":
        from ..state.psyche import RhythmState

        now = time.time()
        sub = str(payload.get("sub_action") or "replan").strip().lower()
        planner = app.state.psyche.energy_engine.planner
        off = app.state.psyche.energy_engine.get_console_month_offset()
        bout_dict: dict[str, Any] | None = None

        if sub == "start_bout":
            bout = planner.start_active_bout(now=now, source="console", month_offset=off, force=True)
            if bout is None:
                raise ValueError("本月预算已耗尽，无法开启新的活跃波次")
            app.state.psyche.rhythm.enter_active(now)
            bout_dict = bout.to_dict(now)
            plan = planner.evaluate(now=now, month_offset=off)
        elif sub == "end_bout":
            if app.state.psyche.rhythm.state == RhythmState.ACTIVE:
                app.state.psyche.rhythm.exit_active(now)
            plan = planner.end_active_bout(now=now, month_offset=off)
        elif sub == "reset_variants":
            planner.costs.reset()
            plan = planner.replan(now=now, month_offset=off)
        elif sub == "replan":
            plan = planner.replan(now=now, month_offset=off)
        else:
            raise ValueError(f"不支持的 planner_action 子动作: {sub!r}")

        ev = console.record_event(
            action=f"planner_{sub}",
            changes={
                "sub_action": sub,
                "rhythm_state": app.state.psyche.rhythm.state.value,
                "remaining_bouts_today": plan.remaining_bouts_today,
                "rest_tick_sec": round(plan.rest_tick_sec, 1),
            },
            notify_ai=notify_ai,
            console_message=console_message,
            source="webui",
        )
        woke = _maybe_trigger_wake(
            app,
            wake_now=wake_now,
            summary=console_message or f"开发者在调试台执行了节律规划操作 ({sub})",
        )
        if not woke:
            app.scheduler.reschedule(run_tick_now=(sub == "start_bout"))
        return {
            "ok": True,
            "action": action,
            "sub_action": sub,
            "woke_now": woke,
            "rhythm_state": app.state.psyche.rhythm.state.value,
            "bout": bout_dict,
            "plan": plan.to_dict(now),
            "event": ev,
        }

    if action in (
        "plan_add",
        "plan_update",
        "plan_ping",
        "plan_boost",
        "plan_promote",
        "plan_delete",
        "plan_clear",
    ):
        op_name = action.removeprefix("plan_")
        pid_raw = payload.get("plan_id") if payload.get("plan_id") is not None else payload.get("id")
        pid = int(pid_raw) if pid_raw not in (None, "") else None
        delay_raw = payload.get("delay_minutes")
        delay_min = float(delay_raw) if delay_raw not in (None, "") else None
        res = await console.mutate_plan(
            op=op_name,
            plan_id=pid,
            content=payload.get("content") if "content" in payload else None,
            priority=payload.get("priority") if "priority" in payload else None,
            people=payload.get("people") if "people" in payload else ...,
            chat_id=payload.get("chat_id") if "chat_id" in payload else ...,
            delay_minutes=delay_min,
            clear_due=bool(payload.get("clear_due", False)),
            reset_decay=bool(payload.get("reset_decay", False)),
            reset_idle=bool(payload.get("reset_idle", False)),
            category=str(payload.get("category") or ""),
            hard_delete=bool(payload.get("hard_delete", False)),
            pending_only=bool(payload.get("pending_only", True)),
            notify_ai=notify_ai,
            console_message=console_message,
            source="webui",
        )
        woke = _maybe_trigger_wake(
            app, wake_now=wake_now, summary=console_message or "开发者在调试台更新了你的中期记忆板"
        )
        return {"ok": True, "action": action, "woke_now": woke, **res}

    raise ValueError(
        f"不支持的调试台动作 action='{action}'（支持 token_feed / mood_adjust / energy_adjust / "
        "memory_add / memory_update / memory_delete / plan_add / plan_update / plan_ping / "
        "plan_boost / plan_promote / plan_delete / plan_clear / profile_adjust / rhythm_adjust / "
        "console_message / sleep_consolidate / planner_action）"
    )
