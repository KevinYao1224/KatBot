"""基于场景的统一思考档位策略（Thinking Tier Policy）。

以全量 `low` 为基准点，支持用户按不同场景自定义切换思考档位（`off | minimal | low | medium | high`）：
- 主对话基础场景：default / resting_heartbeat / direct_call / admin / proactive
- 主对话提档场景：active / multi_chat / multi_step（与基础场景取更高档位）
- 后台子任务场景：sleep_consolidate / memory_consolidate / skim
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..config import KatBotConfig, ThinkingConfig

THINKING_LEVELS: tuple[str, ...] = ("off", "minimal", "low", "medium", "high")
THINKING_RANK: dict[str, int] = {
    "off": 0,
    "minimal": 1,
    "low": 2,
    "medium": 3,
    "high": 4,
}
DEFAULT_TIER_BUDGETS: dict[str, int] = {
    "off": 0,
    "minimal": 256,
    "low": 512,
    "medium": 1536,
    "high": 4096,
}

_LEVEL_ALIASES: dict[str, str] = {
    "off": "off",
    "none": "off",
    "false": "off",
    "0": "off",
    "minimal": "minimal",
    "min": "minimal",
    "low": "low",
    "medium": "medium",
    "med": "medium",
    "high": "high",
}


def normalize_thinking_level(
    value: Any,
    *,
    allow_empty: bool = False,
    default: str = "low",
) -> str:
    """将用户输入或配置值归一化为标准思考档位（off/minimal/low/medium/high）。"""
    if value is None:
        return "" if allow_empty else default
    if isinstance(value, bool):
        return default if value else "off"
    raw = str(value).strip().lower()
    if not raw:
        return "" if allow_empty else default
    mapped = _LEVEL_ALIASES.get(raw)
    if mapped is not None:
        return mapped
    return "" if allow_empty else default


def max_thinking_level(*levels: str) -> str:
    """在多个有效档位中取最高档。"""
    best = "off"
    best_rank = -1
    for lv in levels:
        norm = normalize_thinking_level(lv, allow_empty=True)
        if not norm:
            continue
        r = THINKING_RANK[norm]
        if r > best_rank:
            best = norm
            best_rank = r
    return best


def resolve_main_thinking(
    thinking_cfg: ThinkingConfig | None,
    *,
    wake_reason: Any = "",
    is_admin_wake: bool = False,
    is_active: bool = False,
    chat_count: int = 1,
    step_index: int = 1,
) -> tuple[str, str]:
    """解析主对话当前步的最终思考档位与命中场景标签 `(level, scene)`。

    规则：
    1. 按唤醒类型先取基础场景档位（admin / direct_call / proactive / resting_heartbeat），留空则继承 default；
    2. 再检查叠加提档场景（active / multi_chat / multi_step），与基础档位取更高者；
    3. 返回 `(level, scene_tag)`，供客户端翻译与用量归因使用。
    """
    reason_str = (
        str(getattr(wake_reason, "value", wake_reason) or "").strip().lower()
    )
    if thinking_cfg is None:
        default_lv = "low"
        base_override = ""
        base_tag = "default"
        mod_active = "medium"
        mod_multi_chat = "medium"
        mod_multi_step = ""
    else:
        default_lv = normalize_thinking_level(thinking_cfg.default, default="low")
        if is_admin_wake or reason_str == "admin_message":
            base_override = normalize_thinking_level(thinking_cfg.admin, allow_empty=True)
            base_tag = "admin" if base_override else "default"
        elif reason_str in ("at_bot", "special_private"):
            base_override = normalize_thinking_level(thinking_cfg.direct_call, allow_empty=True)
            base_tag = "direct_call" if base_override else "default"
        elif reason_str in ("proactive_topic", "plan_due"):
            base_override = normalize_thinking_level(thinking_cfg.proactive, allow_empty=True)
            base_tag = "proactive" if base_override else "default"
        elif reason_str == "heartbeat" and not is_active:
            base_override = normalize_thinking_level(
                thinking_cfg.resting_heartbeat, allow_empty=True
            )
            base_tag = "resting_heartbeat" if base_override else "default"
        else:
            base_override = ""
            base_tag = "default"
        mod_active = normalize_thinking_level(thinking_cfg.active, allow_empty=True)
        mod_multi_chat = normalize_thinking_level(thinking_cfg.multi_chat, allow_empty=True)
        mod_multi_step = normalize_thinking_level(thinking_cfg.multi_step, allow_empty=True)

    base_lv = base_override or default_lv
    base_rank = THINKING_RANK[base_lv]
    is_rest_heartbeat = reason_str == "heartbeat" and not is_active

    candidates: list[tuple[str, str]] = []
    if is_active and mod_active:
        candidates.append((mod_active, "active"))
    # 休息期普通心跳巡检不因多群同时有未读自动升档（留给 ACTIVE / 直接触发 / 主动等场景），避免巡检耗费翻倍
    if int(chat_count or 0) >= 2 and mod_multi_chat and not is_rest_heartbeat:
        candidates.append((mod_multi_chat, "multi_chat"))
    if int(step_index or 1) >= 2 and mod_multi_step:
        candidates.append((mod_multi_step, "multi_step"))

    best_lv = base_lv
    best_rank = base_rank
    upgrade_tags: list[str] = []
    for mod_lv, mod_tag in candidates:
        r = THINKING_RANK[mod_lv]
        if r > best_rank:
            best_lv = mod_lv
            best_rank = r
            upgrade_tags = [mod_tag]
        elif r == best_rank and r > base_rank:
            upgrade_tags.append(mod_tag)

    scene = "+".join(upgrade_tags) if upgrade_tags else base_tag
    return best_lv, scene


def resolve_subtask_thinking(
    thinking_cfg: ThinkingConfig | None,
    subtask: str,
) -> tuple[str, str]:
    """解析后台子任务（sleep_consolidate / memory_consolidate / skim）的独立思考档位。"""
    key = str(subtask or "").strip().lower()
    if key == "sleep_consolidate":
        raw = getattr(thinking_cfg, "sleep_consolidate", "medium") if thinking_cfg is not None else "medium"
        return normalize_thinking_level(raw, default="medium"), "sleep_consolidate"
    if key == "memory_consolidate":
        raw = getattr(thinking_cfg, "memory_consolidate", "off") if thinking_cfg is not None else "off"
        return normalize_thinking_level(raw, default="off"), "memory_consolidate"
    if key == "skim":
        raw = getattr(thinking_cfg, "skim", "off") if thinking_cfg is not None else "off"
        return normalize_thinking_level(raw, default="off"), "skim"
    raw = getattr(thinking_cfg, "default", "low") if thinking_cfg is not None else "low"
    return normalize_thinking_level(raw, default="low"), key or "default"


def thinking_budget_for_level(
    thinking_cfg: ThinkingConfig | None,
    level: str,
    *,
    route_budget: int | None = None,
) -> int:
    """将标准思考档位映射为 Qwen/DeepSeek-v3 等模型使用的 thinking_budget Token 上限。"""
    lv = normalize_thinking_level(level, default="off")
    if lv == "off":
        return 0
    if thinking_cfg is not None:
        attr = f"budget_{lv}"
        if hasattr(thinking_cfg, attr):
            return max(0, int(getattr(thinking_cfg, attr) or 0))
    if lv == "low" and route_budget is not None and int(route_budget) > 0:
        return int(route_budget)
    return DEFAULT_TIER_BUDGETS.get(lv, 512)


def summarize_thinking_fingerprint(cfg: KatBotConfig | None) -> str:
    """生成用于 OnlineCostCalibrator 环境指纹的稳定思考策略签名。"""
    if cfg is None:
        return ""
    try:
        main_r = cfg.llm.route("main")
        if main_r.enable_thinking is False:
            return "off"
    except Exception:
        pass
    t = getattr(cfg, "thinking", None)
    if t is None:
        return "low"
    base = normalize_thinking_level(t.default, default="low")
    extras: list[str] = []
    for field_name in (
        "resting_heartbeat",
        "direct_call",
        "admin",
        "proactive",
        "active",
        "multi_chat",
        "multi_step",
    ):
        lv = normalize_thinking_level(getattr(t, field_name, ""), allow_empty=True)
        if lv and lv != base:
            extras.append(f"{field_name}:{lv}")
    if not extras:
        return base
    return f"{base}|" + ",".join(extras)
