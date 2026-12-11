"""KatBot 配置包管理与运行期非密钥配置热持久化（katbot.config_packs）。

设计哲学（与 prompts/ 包体系对称）：
1. **严格密钥隔离**：配置包（`configs/<PackName>/pack.toml`）与 WebUI 运行期覆写文件
   （`<data_dir>/runtime_config.toml`）**绝不包含** `api_key`、`api_key_env`、`api_base`、
   `access_token`、`admin_ids`、`admin_labels`、`special_private_ids`、`allowed_groups`、
   `self_id` 或监听端口等隐私/部署密钥，确保可直接打包导出分享给他人。
2. **继承与覆盖**：每个配置包支持 `extends = "Default"` 多级继承（带环检测），
   未写的字段自动回退到父包或当前运行配置。
3. **统一导入导出标准**：支持 `.toml` 与 `.json` 双向导入导出（WebUI 与 CLI 共用此唯一实现）。
"""

from __future__ import annotations

import json
import logging
import re
import time
import tomllib
from pathlib import Path
from typing import Any

from .config import (
    EmbeddingRouteConfig,
    KatBotConfig,
    LLMRouteConfig,
)
from .llm.thinking import normalize_thinking_level
from .state.psyche import resolve_validated_budgets

logger = logging.getLogger(__name__)

_PACK_NAME_RE = re.compile(r"^[A-Za-z0-9_\-\u4e00-\u9fff]{1,48}$")

# 严格白名单：仅允许以下非密钥字段进入配置包 / WebUI 配置台 / 运行期持久化
SAFE_SECTION_FIELDS: dict[str, tuple[str, ...]] = {
    "prompts": (
        "pack",
        "base_pack",
        "hot_reload",
        "system",
        "wake_observation",
        "state_psyche",
        "wake_active",
        "wake_resting",
        "wake_sleeping",
        "midterm_empty",
        "soft_limit_hint",
        "no_tool_reminder",
        "skim_subagent",
        "memory_consolidate",
        "memory_dedup",
        "sleep_consolidate",
        "tool_overrides",
    ),
    "transport": (
        "send_interval_min_sec",
        "send_interval_max_sec",
        "outbox_same_chat_min_sec",
        "outbox_same_chat_max_sec",
        "outbox_cross_chat_min_sec",
        "outbox_cross_chat_max_sec",
        "outbox_extreme_stale_msgs",
    ),
    "energy": (
        "enabled",
        "planner_enabled",
        "auto_weights_from_pricing",
        "prompt_weight",
        "cached_weight",
        "completion_weight",
        "monthly_effective_budget",
        "weekend_budget_mult",
        "weekday_weights",
        "rhythm_style",
        "target_active_bouts_per_day",
        "target_active_bout_minutes",
        "evening_activity_weight",
        "morning_activity_weight",
        "auto_activity_weights",
        "activity_learn_days",
        "max_active_duty_ratio",
        "rest_patrol_per_chat_messages",
        "rest_patrol_total_messages",
        "rest_patrol_max_steps",
        "mood_baseline",
        "mood_half_life_hours",
        "mood_deadband_low",
        "mood_deadband_high",
        "mood_ema_hours",
        "mood_adapt_rate",
        "proactive_enabled",
        "proactive_target_per_day",
        "proactive_min_cooldown_hours",
        "proactive_quiet_min_minutes",
        "proactive_self_monologue_cooldown_hours",
        "roi_base_cost_tokens",
        "roi_prior_alpha",
        "roi_prior_beta",
        "roi_decay",
        "roi_exploration_weight",
        "feed_mood_per_10k",
        "feed_mood_max_bonus",
        "consolidation_batch_min_msgs",
    ),
    "calibration": (
        "tokens_per_pt",
        "tokens_per_peek",
        "source_model",
        "prompt_pack",
        "thinking_mode",
        "sample_waves",
        "calibrated_at",
        "variants_json",
    ),
    "rhythm": (
        "active_tick_min_sec",
        "active_tick_max_sec",
        "active_brief_rest_min_sec",
        "active_brief_rest_max_sec",
        "rest_tick_min_sec",
        "rest_tick_max_sec",
        "rest_min_unread",
        "rest_max_unread_age_sec",
        "sleep_tick_min_sec",
        "sleep_tick_max_sec",
        "active_idle_decay_sec",
        "active_max_duration_sec",
        "at_wake_cooldown_sec",
        "ignore_at_during_sleep",
        "message_debounce_sec",
        "sleep_start_hour",
        "sleep_end_hour",
        "rest_maintenance_interval_sec",
        "active_cycle_enabled",
        "active_cycle_min_energy_pct",
        "active_cycle_min_interval_min",
        "active_cycle_max_interval_min",
        "active_cycle_hot_unread",
        "active_cycle_hot_window_min",
        "active_idle_heartbeats_exit",
        "active_batch_unread_trigger",
    ),
    "session": (
        "max_duration_sec",
        "max_steps",
        "soft_limit_ratio",
        "max_messages_sent",
        "rest_batch_max_messages",
        "active_max_duration_sec",
        "active_max_steps",
        "active_max_messages_sent",
        "default_listen_wait_sec",
        "max_listen_wait_sec",
        "listen_debounce_sec",
        "max_listen_calls_group",
        "max_listen_calls_private",
        "stale_check_threshold",
        "rolling_compact_enabled",
        "compact_context_max_chars",
        "compact_max_chars",
        "dynamic_thinking_enabled",
        "active_window_token_budget",
    ),
    "thinking": (
        "default",
        "resting_heartbeat",
        "direct_call",
        "admin",
        "proactive",
        "active",
        "multi_chat",
        "multi_step",
        "sleep_consolidate",
        "memory_consolidate",
        "skim",
        "budget_minimal",
        "budget_low",
        "budget_medium",
        "budget_high",
    ),
    "horizon": (
        "handoff_tail_count",
        "open_chat_latest_count",
        "wake_preview_enabled",
        "wake_preview_messages",
        "wake_preview_max_chars",
        "wake_preview_active_messages",
        "wake_preview_active_max_chars",
        "wake_preview_max_chats",
        "wake_preview_total_max_chars",
        "scroll_page_size",
        "near_max_messages",
        "near_max_age_sec",
        "mid_max_messages",
        "mid_max_age_sec",
        "dynamic_unread_near_ratio",
        "dynamic_near_max_mult",
        "dynamic_near_age_max_mult",
        "dynamic_mid_max_mult",
    ),
    "profiles": (
        "enabled",
        "base_at_accept_prob",
        "min_at_accept_prob",
        "max_at_accept_prob",
        "familiarity_stranger_mult",
        "familiarity_acquaintance_mult",
        "familiarity_close_mult",
        "target_at_success_per_hour",
        "active_talker_bonus_cap",
        "active_talker_log_weight",
        "affinity_weight",
        "private_at_prob_mult",
        "open_chat_brief_max_people",
    ),
    "memory": (
        "enable_background_consolidation",
        "consolidation_schedule",
        "consolidation_two_stage",
        "sleep_consolidation_min_interval_hours",
        "sleep_consolidation_max_retries_per_night",
        "sleep_consolidation_retry_backoff_sec",
        "sleep_consolidation_max_transcript_chars",
        "sleep_consolidation_max_recent_memories",
        "sleep_consolidation_max_profiles",
        "serendipity_count",
        "recall_default_top_k",
        "wake_rag_enabled",
        "wake_rag_top_k",
        "wake_rag_min_vec_sim",
        "wake_rag_min_fts_rel",
        "wake_rag_max_chars",
        "wake_rag_timeout_sec",
        "wake_person_tag_max_items",
        "default_half_life_days",
        "archive_score_threshold",
        "board_max_items",
        "board_max_total_chars",
        "board_max_item_chars",
        "board_half_life_low_hours",
        "board_half_life_mid_hours",
        "board_half_life_high_hours",
        "board_expire_eff_threshold",
        "board_ping_boost",
        "board_auto_ping_enabled",
        "board_auto_ping_cooldown_sec",
        "board_review_idle_wakes",
        "board_max_idle_wakes",
        "board_idle_debounce_sec",
        "board_remove_on_promote",
        "board_promote_min_age_hours",
        "board_promote_min_eff_priority",
        "board_promote_boost_count",
        "board_promote_boost_min_age_hours",
    ),
}

SAFE_LLM_ROUTE_FIELDS = (
    "source",
    "model",
    "temperature",
    "max_tokens",
    "enable_thinking",
    "thinking_budget",
    "thinking_effort",
    "thinking_param_mode",
)
SAFE_EMBEDDING_FIELDS = ("enabled", "source", "model", "dimensions")


# ----------------------------------------------------------------------
# 纯标准库 TOML 序列化（仅支持配置包所需的标量、列表与嵌套表）
# ----------------------------------------------------------------------


def _toml_key(k: str) -> str:
    if re.match(r"^[A-Za-z0-9_\-]+$", k):
        return k
    return json.dumps(k, ensure_ascii=False)


def _toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if val != val:  # NaN guard
            return "0.0"
        return repr(round(val, 6))
    if isinstance(val, str):
        return json.dumps(val, ensure_ascii=False)
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in val if v is not None) + "]"
    return json.dumps(str(val), ensure_ascii=False)


def dump_toml_dict(data: dict[str, Any], *, header_comment: str = "") -> str:
    """将嵌套字典序列化为干净可读的 TOML 文本（纯标准库，保证可被 tomllib 无损回读）。"""
    lines: list[str] = []
    if header_comment:
        for line in header_comment.strip().splitlines():
            lines.append(f"# {line}" if line else "#")
        lines.append("")

    def _emit_table(prefix: list[str], mapping: dict[str, Any]) -> None:
        scalars: list[tuple[str, Any]] = []
        subtables: list[tuple[str, dict[str, Any]]] = []
        for k, v in mapping.items():
            if v is None:
                continue
            if isinstance(v, dict):
                subtables.append((str(k), v))
            else:
                scalars.append((str(k), v))

        if prefix and (scalars or not subtables):
            lines.append("[" + ".".join(_toml_key(p) for p in prefix) + "]")
        for k, v in scalars:
            lines.append(f"{_toml_key(k)} = {_toml_value(v)}")
        if scalars:
            lines.append("")

        for sub_k, sub_v in subtables:
            _emit_table([*prefix, sub_k], sub_v)

    _emit_table([], data)
    return "\n".join(lines).rstrip() + "\n"


def validate_pack_name(name: str) -> str:
    cleaned = (name or "").strip()
    if not cleaned or not _PACK_NAME_RE.match(cleaned) or cleaned in (".", ".."):
        raise ValueError(
            "配置包名仅允许 1-48 位字母、数字、下划线、连字符或中文，不能包含路径分隔符。"
        )
    return cleaned


def _coerce_field_value(current: Any, new_val: Any) -> Any:
    if isinstance(current, bool):
        if isinstance(new_val, bool):
            return new_val
        if isinstance(new_val, str):
            return new_val.strip().lower() in ("1", "true", "yes", "on")
        return bool(new_val)
    if isinstance(current, int):
        return int(round(float(new_val)))
    if isinstance(current, float):
        return float(new_val)
    if isinstance(current, str):
        return str(new_val)
    if isinstance(current, list):
        if isinstance(new_val, (list, tuple)):
            return [float(x) for x in new_val]
        return list(current)
    return new_val


def sanitize_config_payload(raw: dict[str, Any]) -> dict[str, Any]:
    """剥离所有未知字段及任何潜在密钥/部署敏感字段，仅保留可分享、可热生效的配置项。"""
    out: dict[str, Any] = {}
    if isinstance(raw.get("meta"), dict):
        m = raw["meta"]
        out["meta"] = {
            "name": str(m.get("name") or "").strip()[:48],
            "description": str(m.get("description") or "").strip()[:240],
            "author": str(m.get("author") or "").strip()[:64],
            "version": str(m.get("version") or "1.0.0").strip()[:32],
            "extends": str(m.get("extends") or "").strip()[:48],
            "tags": [str(t).strip()[:24] for t in (m.get("tags") or []) if str(t).strip()][:10],
        }
    elif any(k in raw for k in ("name", "description", "author", "extends", "tags")):
        out["meta"] = {
            "name": str(raw.get("name") or "").strip()[:48],
            "description": str(raw.get("description") or "").strip()[:240],
            "author": str(raw.get("author") or "").strip()[:64],
            "version": str(raw.get("version") or "1.0.0").strip()[:32],
            "extends": str(raw.get("extends") or "").strip()[:48],
            "tags": [str(t).strip()[:24] for t in (raw.get("tags") or []) if str(t).strip()][:10],
        }

    if "config_pack" in raw and raw["config_pack"] is not None:
        out["config_pack"] = str(raw["config_pack"]).strip()[:48]

    # 兼容 llm_preset 与 llm 两种键名（严格剥离 api_key / api_base / sources）
    llm_in = raw.get("llm_preset") if isinstance(raw.get("llm_preset"), dict) else raw.get("llm")
    if isinstance(llm_in, dict):
        llm_clean: dict[str, Any] = {}
        for role in ("main", "skim", "memory"):
            r_in = llm_in.get(role)
            if isinstance(r_in, dict):
                r_out: dict[str, Any] = {}
                for f in SAFE_LLM_ROUTE_FIELDS:
                    if f not in r_in:
                        continue
                    val = r_in[f]
                    if f == "enable_thinking":
                        if val is None or val == "" or str(val).strip().lower() == "auto":
                            r_out[f] = "auto"
                        elif isinstance(val, bool):
                            r_out[f] = val
                        else:
                            r_out[f] = str(val).strip().lower() in ("1", "true", "yes", "on")
                    elif val is not None:
                        if f in ("source", "model"):
                            r_out[f] = str(val).strip()
                        elif f == "temperature":
                            r_out[f] = max(0.0, min(2.0, float(val)))
                        elif f == "max_tokens":
                            r_out[f] = max(64, min(32768, int(round(float(val)))))
                        elif f == "thinking_budget":
                            r_out[f] = max(0, min(16384, int(round(float(val)))))
                        elif f == "thinking_effort":
                            eff_s = str(val).strip().lower()
                            if eff_s in ("minimal", "low", "medium", "high"):
                                r_out[f] = eff_s
                        elif f == "thinking_param_mode":
                            mode_s = str(val).strip().lower()
                            if mode_s in ("auto", "qwen", "openai", "none"):
                                r_out[f] = mode_s
                if r_out:
                    llm_clean[role] = r_out
        emb_in = llm_in.get("embedding")
        if isinstance(emb_in, dict):
            e_out: dict[str, Any] = {}
            for f in SAFE_EMBEDDING_FIELDS:
                if f in emb_in:
                    if f == "enabled":
                        e_out[f] = bool(emb_in[f])
                    elif f in ("source", "model") and emb_in[f] is not None:
                        e_out[f] = str(emb_in[f]).strip()
                    elif f == "dimensions":
                        e_out[f] = (
                            max(32, min(8192, int(round(float(emb_in[f])))))
                            if emb_in[f] not in (None, "")
                            else None
                        )
            if e_out:
                llm_clean["embedding"] = e_out
        if llm_clean:
            out["llm_preset"] = llm_clean

    for sec, allowed_fields in SAFE_SECTION_FIELDS.items():
        sec_in = raw.get(sec)
        if not isinstance(sec_in, dict):
            continue
        sec_out: dict[str, Any] = {}
        for f in allowed_fields:
            if f in sec_in and sec_in[f] is not None:
                sec_out[f] = sec_in[f]
        if sec_out:
            out[sec] = sec_out

    return out


def _deep_merge_config_dicts(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    merged = json.loads(json.dumps(base))
    for k, v in overlay.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge_config_dicts(merged[k], v)
        else:
            merged[k] = v
    return merged


def apply_sanitized_payload_to_config(
    cfg: KatBotConfig,
    payload: dict[str, Any],
    *,
    prompt_manager: Any = None,
) -> dict[str, Any]:
    """将脱敏配置补丁安全热应用到 KatBotConfig 实例，返回应用报告与校验告警。"""
    clean = sanitize_config_payload(payload)
    applied_sections: list[str] = []
    notices: list[str] = []

    if "config_pack" in clean:
        cfg.config_pack = clean["config_pack"]

    # 1. 模型选择（仅允许切换已有 source 与 model/参数，绝不写入密钥）
    llm_preset = clean.get("llm_preset")
    if isinstance(llm_preset, dict):
        known_sources = set(cfg.llm.sources.keys())
        for role in ("main", "skim", "memory"):
            r_in = llm_preset.get(role)
            if not isinstance(r_in, dict):
                continue
            target: LLMRouteConfig | None = getattr(cfg.llm, role)
            if target is None:
                # 首次单独配置 skim / memory 时，以 main 为基底创建独立路由对象
                base_m = cfg.llm.main
                target = LLMRouteConfig(
                    source=base_m.source,
                    api_base=base_m.api_base,
                    api_key=base_m.api_key,
                    model=base_m.model,
                    temperature=base_m.temperature,
                    max_tokens=base_m.max_tokens,
                    timeout_sec=base_m.timeout_sec,
                    extra_headers=dict(base_m.extra_headers),
                )
                setattr(cfg.llm, role, target)

            if "source" in r_in and r_in["source"]:
                src_name = r_in["source"]
                if not known_sources or src_name in known_sources:
                    target.source = src_name
                    if src_name in known_sources:
                        # 切换到 models.toml 已有源时清空内联 api_base/api_key，防止旧内联值遮蔽新源
                        target.api_base = ""
                        target.api_key = ""
                else:
                    notices.append(
                        f"模型角色 {role} 指定的 source='{src_name}' 在本机 models.toml 中不存在，已保留本机源 '{target.source}'"
                    )
            if "model" in r_in and r_in["model"]:
                target.model = r_in["model"]
            if "temperature" in r_in:
                target.temperature = float(r_in["temperature"])
            if "max_tokens" in r_in:
                target.max_tokens = int(r_in["max_tokens"])
            if "enable_thinking" in r_in:
                val = r_in["enable_thinking"]
                if val is None or val == "" or str(val).strip().lower() == "auto":
                    target.enable_thinking = None
                elif isinstance(val, bool):
                    target.enable_thinking = val
                else:
                    target.enable_thinking = str(val).strip().lower() in ("1", "true", "yes", "on")
            if "thinking_budget" in r_in and r_in["thinking_budget"] is not None:
                target.thinking_budget = max(0, min(16384, int(r_in["thinking_budget"])))
            if "thinking_effort" in r_in and r_in["thinking_effort"]:
                eff_s = str(r_in["thinking_effort"]).strip().lower()
                if eff_s in ("minimal", "low", "medium", "high"):
                    target.thinking_effort = eff_s
            if "thinking_param_mode" in r_in and r_in["thinking_param_mode"]:
                mode_s = str(r_in["thinking_param_mode"]).strip().lower()
                if mode_s in ("auto", "qwen", "openai", "none"):
                    target.thinking_param_mode = mode_s

        emb_in = llm_preset.get("embedding")
        if isinstance(emb_in, dict):
            if cfg.llm.embedding is None:
                cfg.llm.embedding = EmbeddingRouteConfig()
            emb = cfg.llm.embedding
            if "enabled" in emb_in:
                emb.enabled = bool(emb_in["enabled"])
            if "source" in emb_in and emb_in["source"]:
                src_name = emb_in["source"]
                if not known_sources or src_name in known_sources:
                    emb.source = src_name
                    if src_name in known_sources:
                        emb.api_base = ""
                        emb.api_key = ""
                else:
                    notices.append(
                        f"Embedding 指定的 source='{src_name}' 在本机 models.toml 中不存在，已保留 '{emb.source}'"
                    )
            if "model" in emb_in and emb_in["model"]:
                emb.model = emb_in["model"]
            if "dimensions" in emb_in:
                emb.dimensions = emb_in["dimensions"]

        applied_sections.append("llm_preset")

    # 2. 各常规模块字段逐项类型校验并原地热更新
    for sec, allowed_fields in SAFE_SECTION_FIELDS.items():
        sec_in = clean.get(sec)
        if not isinstance(sec_in, dict):
            continue
        target_obj = getattr(cfg, sec)
        changed = False
        for f in allowed_fields:
            if f not in sec_in:
                continue
            cur_val = getattr(target_obj, f)
            coerced = _coerce_field_value(cur_val, sec_in[f])
            # 基础安全边界钳制，防止填入负数/非法值破坏调度循环
            if sec == "transport" and f in ("send_interval_min_sec", "send_interval_max_sec"):
                coerced = max(0.0, min(30.0, float(coerced)))
            elif sec == "transport" and f in ("outbox_same_chat_min_sec", "outbox_same_chat_max_sec"):
                coerced = max(0.0, min(60.0, float(coerced)))
            elif sec == "transport" and f in ("outbox_cross_chat_min_sec", "outbox_cross_chat_max_sec"):
                coerced = max(0.0, min(30.0, float(coerced)))
            elif sec == "transport" and f == "outbox_extreme_stale_msgs":
                coerced = max(0, min(200, int(coerced)))
            elif sec == "rhythm" and f in ("sleep_start_hour", "sleep_end_hour"):
                coerced = int(coerced) % 24
            elif sec == "rhythm" and f == "rest_max_unread_age_sec":
                # 0.0 表示禁用超时兜底，不能错误钳制到 1.0
                coerced = max(0.0, min(86400.0, float(coerced)))
            elif sec == "rhythm" and f == "rest_min_unread":
                coerced = max(1, min(50, int(coerced)))
            elif sec == "rhythm" and f == "active_batch_unread_trigger":
                coerced = max(0, min(200, int(coerced)))
            elif sec == "rhythm" and f.endswith("_sec"):
                coerced = max(1.0, float(coerced))
            elif sec == "session" and f in ("max_steps", "active_max_steps"):
                coerced = max(2, min(60, int(coerced)))
            elif sec == "session" and f in ("max_messages_sent", "active_max_messages_sent", "rest_batch_max_messages"):
                coerced = max(1, min(30, int(coerced)))
            elif sec == "session" and f in ("max_listen_calls_group", "max_listen_calls_private"):
                coerced = max(-1, min(30, int(coerced)))
            elif sec == "session" and f in ("max_duration_sec", "active_max_duration_sec"):
                coerced = max(10.0, min(1800.0, float(coerced)))
            elif sec == "session" and f in ("default_listen_wait_sec", "max_listen_wait_sec"):
                coerced = max(3.0, min(300.0, float(coerced)))
            elif sec == "session" and f == "listen_debounce_sec":
                coerced = max(0.0, min(15.0, float(coerced)))
            elif sec == "session" and f == "stale_check_threshold":
                coerced = max(0, min(200, int(coerced)))
            elif sec == "session" and f == "soft_limit_ratio":
                coerced = max(0.3, min(0.95, float(coerced)))
            elif sec == "session" and f == "compact_max_chars":
                coerced = max(1, min(1500, int(coerced)))
            elif sec == "session" and f == "compact_context_max_chars":
                coerced = max(1, min(1_000_000, int(coerced)))
            elif sec == "session" and f == "active_window_token_budget":
                coerced = max(5_000, min(500_000, int(coerced)))
            elif sec == "energy" and f == "recharge_enter_pct":
                coerced = max(0.0, min(45.0, float(coerced)))
            elif sec == "energy" and f == "recharge_exit_pct":
                coerced = max(20.0, min(95.0, float(coerced)))
            elif sec == "energy" and f == "window_5h_budget":
                coerced = max(0, int(coerced))
            elif sec == "energy" and f == "window_5h_ratio":
                coerced = max(0.15, min(2.0, float(coerced)))
            elif sec == "energy" and f == "window_5h_enter_pct":
                coerced = max(0.0, min(40.0, float(coerced)))
            elif sec == "energy" and f == "window_5h_exit_pct":
                coerced = max(15.0, min(90.0, float(coerced)))
            elif sec == "energy" and f == "comfort_waves_per_day":
                coerced = max(1.0, min(12.0, float(coerced)))
            elif sec == "energy" and f == "idle_budget_share":
                coerced = max(0.05, min(0.50, float(coerced)))
            elif sec == "energy" and f in (
                "drain_per_session",
                "drain_per_loop",
                "drain_per_message",
                "drain_per_active_min",
                "drain_per_10k_tokens",
            ):
                coerced = max(0.0, min(30.0, float(coerced)))
            elif sec == "energy" and f == "rhythm_style":
                v = str(coerced).strip().lower()
                coerced = v if v in ("balanced_waves", "long_deep", "frequent_short", "custom") else "balanced_waves"
            elif sec == "energy" and f == "weekend_budget_mult":
                coerced = max(0.3, min(4.0, float(coerced)))
            elif sec == "energy" and f == "weekday_weights":
                if isinstance(coerced, (list, tuple)) and len(coerced) == 7:
                    coerced = [round(max(0.1, min(5.0, float(x))), 3) for x in coerced]
                else:
                    coerced = []
            elif sec == "energy" and f == "target_active_bouts_per_day":
                coerced = max(0, min(24, int(coerced)))
            elif sec == "energy" and f == "target_active_bout_minutes":
                coerced = max(1.0, min(180.0, float(coerced)))
            elif sec == "energy" and f in ("evening_activity_weight", "morning_activity_weight"):
                coerced = max(0.15, min(4.0, float(coerced)))
            elif sec == "energy" and f == "activity_learn_days":
                coerced = max(3, min(60, int(coerced)))
            elif sec == "energy" and f == "max_active_duty_ratio":
                coerced = max(0.10, min(0.60, float(coerced)))
            elif sec == "memory" and f == "sleep_consolidation_max_retries_per_night":
                coerced = max(1, min(10, int(coerced)))
            elif sec == "memory" and f == "sleep_consolidation_retry_backoff_sec":
                coerced = max(60.0, min(21600.0, float(coerced)))
            elif sec == "energy" and f in ("rest_patrol_per_chat_messages", "rest_patrol_total_messages"):
                coerced = max(0, min(12, int(coerced)))
            elif sec == "energy" and f == "rest_patrol_max_steps":
                coerced = max(2, min(15, int(coerced)))
            elif sec == "calibration" and f == "variants_json":
                coerced = str(coerced).strip()[:4000]
            elif sec == "calibration" and f in ("tokens_per_pt", "tokens_per_peek"):
                coerced = max(0.0, min(500_000.0, float(coerced)))
            elif sec == "calibration" and f == "sample_waves":
                coerced = max(0.0, min(10_000.0, float(coerced)))
            elif sec == "calibration" and f == "calibrated_at":
                coerced = max(0.0, float(coerced))
            elif sec == "calibration" and f in ("source_model", "prompt_pack", "thinking_mode"):
                coerced = str(coerced).strip()[:120]
            elif sec == "rhythm" and f == "active_cycle_min_energy_pct":
                coerced = max(10.0, min(95.0, float(coerced)))
            elif sec == "rhythm" and f in ("active_cycle_min_interval_min", "active_cycle_max_interval_min"):
                coerced = max(10.0, min(720.0, float(coerced)))
            elif sec == "rhythm" and f == "active_cycle_hot_unread":
                coerced = max(2, min(100, int(coerced)))
            elif sec == "rhythm" and f == "active_cycle_hot_window_min":
                coerced = max(1.0, min(120.0, float(coerced)))
            elif sec == "rhythm" and f == "active_idle_heartbeats_exit":
                coerced = max(1, min(20, int(coerced)))
            elif sec == "horizon" and f in (
                "handoff_tail_count",
                "open_chat_latest_count",
                "scroll_page_size",
            ):
                coerced = max(1, min(50, int(coerced)))
            elif sec == "horizon" and f in (
                "wake_preview_messages",
                "wake_preview_active_messages",
            ):
                coerced = max(0, min(50, int(coerced)))
            elif sec == "horizon" and f == "wake_preview_max_chats":
                coerced = max(1, min(10, int(coerced)))
            elif sec == "horizon" and f in ("wake_preview_max_chars", "wake_preview_active_max_chars"):
                coerced = max(100, min(8000, int(coerced)))
            elif sec == "horizon" and f == "wake_preview_total_max_chars":
                coerced = max(200, min(16000, int(coerced)))
            elif sec == "horizon" and f == "near_max_messages":
                coerced = max(5, min(2000, int(coerced)))
            elif sec == "horizon" and f == "mid_max_messages":
                coerced = max(10, min(5000, int(coerced)))
            elif sec == "horizon" and f == "near_max_age_sec":
                coerced = max(60, min(30 * 86400, int(coerced)))
            elif sec == "horizon" and f == "mid_max_age_sec":
                coerced = max(300, min(365 * 86400, int(coerced)))
            elif sec == "horizon" and f == "dynamic_unread_near_ratio":
                coerced = max(0.0, min(5.0, float(coerced)))
            elif sec == "horizon" and f.endswith("_mult"):
                coerced = max(1.0, min(20.0, float(coerced)))
            elif sec == "memory" and f == "consolidation_schedule":
                v = str(coerced).strip().lower()
                coerced = v if v in ("sleep_nightly", "realtime", "off") else "sleep_nightly"
            elif sec == "memory" and f == "sleep_consolidation_min_interval_hours":
                coerced = max(1.0, min(168.0, float(coerced)))
            elif sec == "thinking" and f == "default":
                coerced = normalize_thinking_level(coerced, default="low")
            elif sec == "thinking" and f in (
                "resting_heartbeat",
                "direct_call",
                "admin",
                "proactive",
                "active",
                "multi_chat",
                "multi_step",
            ):
                coerced = normalize_thinking_level(coerced, allow_empty=True)
            elif sec == "thinking" and f == "sleep_consolidate":
                coerced = normalize_thinking_level(coerced, default="medium")
            elif sec == "thinking" and f in ("memory_consolidate", "skim"):
                coerced = normalize_thinking_level(coerced, default="off")
            elif sec == "thinking" and f.startswith("budget_"):
                coerced = max(0, min(16384, int(coerced)))
            elif sec == "memory" and f == "sleep_consolidation_max_transcript_chars":
                coerced = max(600, min(16000, int(coerced)))
            elif sec == "memory" and f == "sleep_consolidation_max_recent_memories":
                coerced = max(4, min(80, int(coerced)))
            elif sec == "memory" and f == "sleep_consolidation_max_profiles":
                coerced = max(2, min(40, int(coerced)))
            elif sec == "memory" and f == "serendipity_count":
                coerced = max(0, min(10, int(coerced)))
            elif sec == "memory" and f == "recall_default_top_k":
                coerced = max(1, min(30, int(coerced)))
            elif sec == "memory" and f == "wake_rag_top_k":
                coerced = max(1, min(15, int(coerced)))
            elif sec == "memory" and f in ("wake_rag_min_vec_sim", "wake_rag_min_fts_rel"):
                coerced = max(0.0, min(1.0, float(coerced)))
            elif sec == "memory" and f == "wake_rag_max_chars":
                coerced = max(80, min(4000, int(coerced)))
            elif sec == "memory" and f == "wake_rag_timeout_sec":
                coerced = max(0.2, min(15.0, float(coerced)))
            elif sec == "memory" and f == "default_half_life_days":
                coerced = max(1.0, min(3650.0, float(coerced)))
            elif sec == "memory" and f == "archive_score_threshold":
                coerced = max(0.0, min(1.0, float(coerced)))
            elif sec == "memory" and f == "board_max_items":
                coerced = max(1, min(20, int(coerced)))
            elif sec == "memory" and f == "board_max_total_chars":
                coerced = max(40, min(600, int(coerced)))
            elif sec == "memory" and f == "board_max_item_chars":
                coerced = max(15, min(200, int(coerced)))
            elif sec == "profiles" and f.endswith("_prob"):
                coerced = max(0.0, min(1.0, float(coerced)))
            elif sec == "profiles" and f in (
                "familiarity_stranger_mult",
                "familiarity_acquaintance_mult",
                "familiarity_close_mult",
            ):
                coerced = max(0.1, min(3.0, float(coerced)))
            elif sec == "profiles" and f == "private_at_prob_mult":
                coerced = max(0.0, min(3.0, float(coerced)))
            elif sec == "energy" and f.endswith("_threshold"):
                coerced = max(0.01, min(0.99, float(coerced)))
            elif sec == "energy" and f in ("mood_deadband_low", "mood_deadband_high", "mood_baseline"):
                coerced = max(0.0, min(100.0, float(coerced)))
            elif sec == "energy" and f in ("energy_deadband_low", "energy_deadband_high"):
                coerced = max(0.05, min(0.95, float(coerced)))
            elif sec == "energy" and f in ("mood_ema_hours", "energy_ema_hours", "mood_half_life_hours"):
                coerced = max(1.0, min(720.0, float(coerced)))
            elif sec == "energy" and f in ("mood_adapt_rate", "energy_adapt_rate"):
                coerced = max(0.0, min(0.5, float(coerced)))
            elif sec == "energy" and f == "proactive_target_per_day":
                coerced = max(0.0, min(24.0, float(coerced)))
            elif sec == "energy" and f in ("proactive_min_cooldown_hours", "proactive_self_monologue_cooldown_hours"):
                coerced = max(0.0, min(72.0, float(coerced)))
            elif sec == "energy" and f == "proactive_quiet_min_minutes":
                coerced = max(0.0, min(240.0, float(coerced)))
            elif sec == "energy" and f.endswith("_weight"):
                coerced = max(0.01, float(coerced))
            elif sec == "energy" and f == "monthly_effective_budget":
                coerced = max(10_000, int(coerced))
            elif sec == "energy" and f.endswith("_budget") and f != "window_5h_budget":
                coerced = max(1000, int(coerced))
            setattr(target_obj, f, coerced)
            changed = True
        if changed:
            if sec == "transport":
                if cfg.transport.send_interval_max_sec < cfg.transport.send_interval_min_sec:
                    cfg.transport.send_interval_max_sec = cfg.transport.send_interval_min_sec
                if cfg.transport.outbox_same_chat_max_sec < cfg.transport.outbox_same_chat_min_sec:
                    cfg.transport.outbox_same_chat_max_sec = cfg.transport.outbox_same_chat_min_sec
                if cfg.transport.outbox_cross_chat_max_sec < cfg.transport.outbox_cross_chat_min_sec:
                    cfg.transport.outbox_cross_chat_max_sec = cfg.transport.outbox_cross_chat_min_sec
            applied_sections.append(sec)

    # 3. 提示词切换热清缓存
    if "prompts" in applied_sections and prompt_manager is not None:
        try:
            prompt_manager.clear_cache()
        except Exception:
            pass

    # 4. 校验四池预算阶梯不等式并返回告警
    _, _, _, _, _, budget_warnings = resolve_validated_budgets(cfg.energy, cfg.rhythm)
    return {
        "applied_sections": applied_sections,
        "notices": notices,
        "budget_warnings": budget_warnings,
    }


def _extract_live_calibration_dict(cfg: KatBotConfig, db: Any = None) -> dict[str, Any] | None:
    """从运行期 SQLite（或 cfg.calibration）提取可导出的零隐私单耗校准先验（含 5 类会话变体表）。"""
    variants_json = ""
    if db is not None:
        try:
            from .state.planner import VariantCostEstimator

            variants_json = VariantCostEstimator(db, full_cfg=cfg).export_compact_json()
        except Exception:
            variants_json = ""
        try:
            raw = db.get_state("energy_calibration")
            if isinstance(raw, dict):
                ema_pts = float(raw.get("ema_pts") or 0.0)
                ema_tok = float(raw.get("ema_tok") or 0.0)
                waves = float(raw.get("sample_waves") or 0.0)
                peek_tok = float(raw.get("peek_ema_tok") or 0.0)
                if (ema_pts > 1.0 and ema_tok > 0.0 and waves >= 0.5) or variants_json:
                    tpp = round(ema_tok / ema_pts, 2) if (ema_pts > 1.0 and ema_tok > 0.0) else 0.0
                    return {
                        "tokens_per_pt": tpp,
                        "tokens_per_peek": round(max(0.0, peek_tok), 1),
                        "source_model": str(raw.get("source_model") or cfg.llm.route("main").model or "").strip(),
                        "prompt_pack": str(raw.get("prompt_pack") or cfg.prompts.pack or "Basic").strip(),
                        "thinking_mode": str(raw.get("thinking_mode") or "").strip(),
                        "sample_waves": round(waves, 2),
                        "calibrated_at": float(raw.get("updated_at") or time.time()),
                        "variants_json": variants_json,
                    }
        except Exception:
            pass
    cal = cfg.calibration
    if cal.tokens_per_pt > 0.0 or variants_json or getattr(cal, "variants_json", ""):
        return {
            "tokens_per_pt": round(float(cal.tokens_per_pt), 2),
            "tokens_per_peek": round(max(0.0, float(cal.tokens_per_peek)), 1),
            "source_model": str(cal.source_model or cfg.llm.route("main").model or "").strip(),
            "prompt_pack": str(cal.prompt_pack or cfg.prompts.pack or "Basic").strip(),
            "thinking_mode": str(cal.thinking_mode or "").strip(),
            "sample_waves": round(max(0.0, float(cal.sample_waves)), 2),
            "calibrated_at": float(cal.calibrated_at or time.time()),
            "variants_json": variants_json or str(getattr(cal, "variants_json", "") or ""),
        }
    return None


def snapshot_config_dict(
    cfg: KatBotConfig,
    *,
    meta: dict[str, Any] | None = None,
    db: Any = None,
    include_calibration: bool = True,
) -> dict[str, Any]:
    """提取当前运行配置的完整脱敏快照（零密钥，可直接保存为配置包或导出分享）。"""
    skim_r = cfg.llm.route("skim")
    mem_r = cfg.llm.route("memory")
    emb_raw = cfg.llm.embedding

    snap: dict[str, Any] = {
        "format_version": 1,
        "bundle_type": "katbot_config_pack",
        "exported_at": time.time(),
        "meta": {
            "name": (meta or {}).get("name") or cfg.config_pack or "Custom",
            "description": (meta or {}).get("description") or "KatBot 导出配置包（不含任何密钥与隐私账号信息）",
            "author": (meta or {}).get("author") or "",
            "version": (meta or {}).get("version") or "1.0.0",
            "extends": (meta or {}).get("extends") or "",
            "tags": list((meta or {}).get("tags") or []),
        },
        "llm_preset": {
            "main": {
                "source": cfg.llm.main.source,
                "model": cfg.llm.main.model,
                "temperature": cfg.llm.main.temperature,
                "max_tokens": cfg.llm.main.max_tokens,
                "enable_thinking": cfg.llm.main.enable_thinking,
                "thinking_budget": cfg.llm.main.thinking_budget,
                "thinking_effort": cfg.llm.main.thinking_effort,
                "thinking_param_mode": cfg.llm.main.thinking_param_mode,
            },
            "skim": {
                "source": skim_r.source,
                "model": skim_r.model,
                "temperature": skim_r.temperature,
                "max_tokens": skim_r.max_tokens,
                "enable_thinking": skim_r.enable_thinking,
                "thinking_budget": skim_r.thinking_budget,
                "thinking_effort": skim_r.thinking_effort,
                "thinking_param_mode": skim_r.thinking_param_mode,
            },
            "memory": {
                "source": mem_r.source,
                "model": mem_r.model,
                "temperature": mem_r.temperature,
                "max_tokens": mem_r.max_tokens,
                "enable_thinking": mem_r.enable_thinking,
                "thinking_budget": mem_r.thinking_budget,
                "thinking_effort": mem_r.thinking_effort,
                "thinking_param_mode": mem_r.thinking_param_mode,
            },
            "embedding": {
                "enabled": bool(emb_raw.enabled) if emb_raw is not None else False,
                "source": emb_raw.source if emb_raw is not None else "",
                "model": emb_raw.model if emb_raw is not None else "",
                "dimensions": emb_raw.dimensions if emb_raw is not None else None,
            },
        },
    }
    for sec, allowed_fields in SAFE_SECTION_FIELDS.items():
        if sec == "calibration":
            if include_calibration:
                cal_dict = _extract_live_calibration_dict(cfg, db=db)
                if cal_dict is not None:
                    snap["calibration"] = cal_dict
            continue
        obj = getattr(cfg, sec)
        snap[sec] = {f: getattr(obj, f) for f in allowed_fields}
    return snap


class ConfigPackManager:
    """配置包管理器：扫描 configs/、解析多级 extends 继承、热保存 runtime_config.toml 及统一导入导出。"""

    def __init__(self, cfg: KatBotConfig, *, db: Any = None) -> None:
        self._cfg = cfg
        self._db = db

    @property
    def configs_dir(self) -> Path:
        return Path(self._cfg.configs_dir)

    @property
    def runtime_override_path(self) -> Path:
        return self._cfg.runtime_config_path

    def _pack_file(self, pack_name: str) -> Path:
        safe = validate_pack_name(pack_name)
        return self.configs_dir / safe / "pack.toml"

    def list_pack_names(self) -> list[str]:
        root = self.configs_dir
        if not root.is_dir():
            return []
        names = [
            p.name
            for p in root.iterdir()
            if p.is_dir() and not p.name.startswith(".") and (p / "pack.toml").is_file()
        ]
        names.sort(key=lambda n: (0 if n == "Default" else 1, n.lower()))
        return names

    def _read_pack_raw(self, pack_name: str) -> dict[str, Any]:
        pf = self._pack_file(pack_name)
        if not pf.is_file():
            raise FileNotFoundError(f"配置包不存在: {pack_name} ({pf})")
        with pf.open("rb") as f:
            return tomllib.load(f)

    def resolve_pack(self, pack_name: str) -> tuple[dict[str, Any], list[str]]:
        """沿 extends 链解析配置包并合并字段，返回 (脱敏合并字典, 继承链)。"""
        chain: list[str] = []
        raw_layers: list[dict[str, Any]] = []
        seen: set[str] = set()
        cur: str | None = validate_pack_name(pack_name)

        while cur:
            if cur in seen:
                raise ValueError(f"配置包存在循环继承: {' -> '.join([*chain, cur])}")
            seen.add(cur)
            raw = self._read_pack_raw(cur)
            chain.append(cur)
            raw_layers.append(raw)
            meta = raw.get("meta") if isinstance(raw.get("meta"), dict) else raw
            parent = str(meta.get("extends") or "").strip() if isinstance(meta, dict) else ""
            cur = parent if parent and self._pack_file(parent).is_file() else None

        merged: dict[str, Any] = {}
        for layer in reversed(raw_layers):
            merged = _deep_merge_config_dicts(merged, sanitize_config_payload(layer))
        # 保留当前最顶层包的 meta
        top_meta = sanitize_config_payload(raw_layers[0]).get("meta") or {}
        top_meta["name"] = chain[0]
        merged["meta"] = top_meta
        return merged, chain

    def list_packs(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        active = (self._cfg.config_pack or "").strip()
        for name in self.list_pack_names():
            try:
                raw = self._read_pack_raw(name)
                merged, chain = self.resolve_pack(name)
                meta = merged.get("meta") or {}
                out.append(
                    {
                        "name": name,
                        "description": meta.get("description") or "",
                        "author": meta.get("author") or "",
                        "version": meta.get("version") or "1.0.0",
                        "extends": meta.get("extends") or "",
                        "tags": meta.get("tags") or [],
                        "chain": chain,
                        "is_active": name == active,
                        "sections": [k for k in merged.keys() if k not in ("meta", "config_pack")],
                        "has_own_energy": "energy" in raw,
                        "has_own_rhythm": "rhythm" in raw,
                        "has_own_prompts": "prompts" in raw,
                        "has_own_llm": ("llm_preset" in raw or "llm" in raw),
                    }
                )
            except Exception as exc:
                logger.warning("读取配置包 %s 失败: %s", name, exc)
        return out

    def persist_runtime_overrides(self) -> Path:
        """将当前脱敏运行配置持久化到 <data_dir>/runtime_config.toml，确保重启不丢失且不污染密钥文件。"""
        snap = snapshot_config_dict(self._cfg, db=self._db)
        doc: dict[str, Any] = {
            "config_pack": self._cfg.config_pack or "",
            "updated_at": time.time(),
            "llm_preset": snap["llm_preset"],
        }
        for sec in SAFE_SECTION_FIELDS:
            if sec in snap:
                doc[sec] = snap[sec]

        path = self.runtime_override_path
        path.parent.mkdir(parents=True, exist_ok=True)
        toml_text = dump_toml_dict(
            doc,
            header_comment=(
                "KatBot WebUI / CLI 运行期非密钥配置覆写文件（自动生成，启动时叠加在 config.toml 之上）\n"
                "注意：本文件绝不包含 API Key、Bot Token、管理员 QQ 号或群白名单。"
            ),
        )
        path.write_text(toml_text, encoding="utf-8")
        return path

    def apply_patch(
        self,
        patch: dict[str, Any],
        *,
        persist: bool = True,
        prompt_manager: Any = None,
        psyche: Any = None,
    ) -> dict[str, Any]:
        res = apply_sanitized_payload_to_config(
            self._cfg, patch, prompt_manager=prompt_manager
        )
        if psyche is not None and hasattr(psyche, "energy_engine"):
            try:
                psyche.energy_engine.on_config_changed(self._cfg)
            except Exception:
                logger.exception("配置变更通知精力自校准器失败（已忽略）")
        if persist:
            saved_path = self.persist_runtime_overrides()
            res["persisted_to"] = str(saved_path)
        return res

    def apply_pack(
        self,
        pack_name: str,
        *,
        persist: bool = True,
        prompt_manager: Any = None,
        psyche: Any = None,
    ) -> dict[str, Any]:
        merged, chain = self.resolve_pack(pack_name)
        merged["config_pack"] = chain[0]
        res = apply_sanitized_payload_to_config(
            self._cfg, merged, prompt_manager=prompt_manager
        )
        if psyche is not None and hasattr(psyche, "energy_engine"):
            try:
                psyche.energy_engine.on_config_changed(self._cfg)
            except Exception:
                logger.exception("配置包应用通知精力自校准器失败（已忽略）")
        res["pack"] = chain[0]
        res["chain"] = chain
        if persist:
            saved_path = self.persist_runtime_overrides()
            res["persisted_to"] = str(saved_path)
        return res

    def save_pack(
        self,
        pack_name: str,
        *,
        payload: dict[str, Any] | None = None,
        description: str = "",
        author: str = "",
        extends: str = "",
        tags: list[str] | None = None,
        include_calibration: bool = True,
    ) -> Path:
        safe = validate_pack_name(pack_name)
        if payload is None:
            data = snapshot_config_dict(
                self._cfg,
                db=self._db,
                include_calibration=include_calibration,
                meta={
                    "name": safe,
                    "description": description or f"从当前配置保存的配置包 ({safe})",
                    "author": author,
                    "version": "1.0.0",
                    "extends": extends,
                    "tags": tags or [],
                },
            )
            doc = {
                "meta": data["meta"],
                "llm_preset": data["llm_preset"],
                **{sec: data[sec] for sec in SAFE_SECTION_FIELDS if sec in data},
            }
        else:
            clean = sanitize_config_payload(payload)
            meta = dict(clean.get("meta") or {})
            meta["name"] = safe
            if description:
                meta["description"] = description
            if author:
                meta["author"] = author
            if extends:
                meta["extends"] = extends
            if tags is not None:
                meta["tags"] = tags
            doc = {"meta": meta}
            if "llm_preset" in clean:
                doc["llm_preset"] = clean["llm_preset"]
            for sec in SAFE_SECTION_FIELDS:
                if sec in clean:
                    doc[sec] = clean[sec]

        pf = self._pack_file(safe)
        pf.parent.mkdir(parents=True, exist_ok=True)
        pf.write_text(
            dump_toml_dict(
                doc,
                header_comment=(
                    f"KatBot 可分享配置包：{safe}\n"
                    "本文件仅包含非密钥配置（模型选型、成本预算、活跃节律、人格包、校准先验等），可直接导出分享。"
                ),
            ),
            encoding="utf-8",
        )
        return pf

    def export_pack_text(
        self,
        *,
        fmt: str = "toml",
        pack_name: str | None = None,
        name: str = "",
        description: str = "",
        author: str = "",
        include_calibration: bool = True,
    ) -> tuple[str, str]:
        """导出配置包为 TOML 或 JSON 文本，返回 (文本内容, 建议文件名)。"""
        if pack_name:
            merged, _ = self.resolve_pack(pack_name)
            meta = dict(merged.get("meta") or {})
            pack_label = name or meta.get("name") or pack_name
            meta["name"] = pack_label
            if description:
                meta["description"] = description
            if author:
                meta["author"] = author
            payload = {
                "format_version": 1,
                "bundle_type": "katbot_config_pack",
                "exported_at": time.time(),
                "meta": meta,
                **{
                    k: v
                    for k, v in merged.items()
                    if k not in ("meta", "config_pack")
                    and (include_calibration or k != "calibration")
                },
            }
        else:
            pack_label = name or self._cfg.config_pack or "katbot_config"
            payload = snapshot_config_dict(
                self._cfg,
                db=self._db,
                include_calibration=include_calibration,
                meta={
                    "name": pack_label,
                    "description": description or "KatBot 导出的脱敏配置包（可直接分享导入）",
                    "author": author,
                },
            )

        safe_stem = re.sub(r"[^A-Za-z0-9_\-\u4e00-\u9fff]+", "_", pack_label).strip("_") or "katbot_config"
        fmt_norm = (fmt or "toml").strip().lower()
        if fmt_norm == "json":
            return json.dumps(payload, ensure_ascii=False, indent=2) + "\n", f"{safe_stem}.config.json"

        toml_doc = {k: v for k, v in payload.items() if k not in ("format_version", "bundle_type", "exported_at")}
        text = dump_toml_dict(
            toml_doc,
            header_comment=(
                f"KatBot 配置包导出：{pack_label} (format_version=1)\n"
                "绝不包含 API Key / Bot Token / QQ 号白名单，可直接通过 WebUI 或 `katbot config import` 导入。"
            ),
        )
        return text, f"{safe_stem}.pack.toml"

    def import_pack_text(
        self,
        raw_text: str,
        *,
        fmt: str = "",
        save_as: str = "",
        apply_now: bool = True,
        prompt_manager: Any = None,
        psyche: Any = None,
    ) -> dict[str, Any]:
        """解析并导入 TOML 或 JSON 格式配置包，支持存入 configs/ 包库及/或立即热生效。"""
        text = (raw_text or "").strip()
        if not text:
            raise ValueError("导入内容不能为空")

        fmt_norm = (fmt or "").strip().lower()
        if not fmt_norm:
            fmt_norm = "json" if text.startswith("{") else "toml"

        if fmt_norm == "json":
            parsed = json.loads(text)
        elif fmt_norm == "toml":
            parsed = tomllib.loads(text)
        else:
            raise ValueError(f"不支持的配置包格式: {fmt_norm}（仅支持 toml / json）")

        if not isinstance(parsed, dict):
            raise ValueError("配置包顶层必须是对象/表结构")

        clean = sanitize_config_payload(parsed)
        has_any_section = bool(clean.get("llm_preset")) or any(
            sec in clean for sec in SAFE_SECTION_FIELDS
        )
        if not has_any_section:
            raise ValueError("配置包中未包含任何有效配置段（llm_preset / prompts / energy / calibration / rhythm / session / horizon / profiles / memory）")

        saved_pack_name: str | None = None
        saved_path: str | None = None
        if save_as:
            safe_name = validate_pack_name(save_as)
            pf = self.save_pack(safe_name, payload=clean)
            saved_pack_name = safe_name
            saved_path = str(pf)

        apply_res: dict[str, Any] | None = None
        if apply_now:
            if saved_pack_name:
                clean["config_pack"] = saved_pack_name
            apply_res = self.apply_patch(
                clean, persist=True, prompt_manager=prompt_manager, psyche=psyche
            )

        return {
            "format": fmt_norm,
            "meta": clean.get("meta") or {},
            "sections": [k for k in clean.keys() if k not in ("meta", "config_pack")],
            "saved_pack": saved_pack_name,
            "saved_path": saved_path,
            "applied": apply_res is not None,
            "apply_result": apply_res,
        }
