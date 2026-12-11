"""KatBot 配置模型与 TOML 加载器（仅依赖 Python 标准库 tomllib）。"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class BotIdentityConfig:
    """机器人自身身份与人设基调配置。"""

    name: str = "Kat"
    self_id: str = "0"  # QQ 号（接入 LLBot 后由握手事件自动补全，也可手动指定）
    admin_ids: list[str] = field(default_factory=list)
    admin_labels: dict[str, str] = field(default_factory=dict)  # 管理员 QQ -> 展示称呼（如 "kyee (开发者)"）
    special_private_ids: list[str] = field(default_factory=list)  # 触发即时唤醒的特殊私聊用户
    allowed_groups: list[str] = field(default_factory=list)  # 空列表表示不限制群白名单
    persona_prompt: str = (
        "你是 Kat，一个以群友身份混在 QQ 群和私聊里的机器人（由 LLM 驱动）。\n"
        "说话自然、简短、口语化，不装真人也不端客服架子。"
    )

    def is_admin(self, user_id: str) -> bool:
        uid = str(user_id or "")
        return bool(uid) and (uid in self.admin_ids or uid in self.admin_labels)

    def all_admin_ids(self) -> set[str]:
        return {str(x) for x in self.admin_ids if str(x)} | {str(k) for k in self.admin_labels if str(k)}

    def format_sender_label(self, sender_id: str, sender_name: str) -> str:
        """格式化消息发送者显示名：对管理员/开发者自动附加身份标识。"""
        uid = str(sender_id or "")
        if not self.is_admin(uid):
            return sender_name
        label = str(self.admin_labels.get(uid) or "").strip()
        if not label:
            return f"{sender_name} [开发者/维护者]"
        if sender_name and sender_name.lower() in label.lower():
            return label
        return f"{sender_name} [{label}]"

    def format_admins_list(self) -> str:
        """仅返回管理员名单列表行（不含指令文案，交由 persona/relations.md 自由组织）。"""
        ids = sorted(self.all_admin_ids())
        if not ids:
            return ""
        lines: list[str] = []
        for uid in ids:
            label = str(self.admin_labels.get(uid) or "开发者/维护者").strip()
            lines.append(f"- {label}（QQ: {uid}）")
        return "\n".join(lines)

    def format_admins_section(self) -> str:
        """为 System Prompt 生成开发者/维护者名单说明块（未配置管理员时返回空串）。"""
        admins_list = self.format_admins_list()
        if not admins_list:
            return ""
        return (
            "【你的开发者与维护者】\n"
            f"{admins_list}\n"
            "以上人员是开发和维护你的人：他们私聊找你时必须明确回应，不可已读潜水；交流保持自然熟人口吻即可。"
        )


@dataclass(slots=True)
class TransportConfig:
    """底层通讯模块配置（OneBot v11 反向 WebSocket）。"""

    mode: str = "onebot_ws"  # "onebot_ws" | "mock"
    ws_host: str = "127.0.0.1"
    ws_port: int = 8090
    ws_path: str = "/onebot/v11/ws"
    access_token: str = ""
    send_interval_min_sec: float = 0.8  # 连发多条短句之间的最小拟人间隔
    send_interval_max_sec: float = 2.2
    # v1.9.0 Plane 1 拟人异步发射队列（PacedOutbox）节拍与温和刷屏保护
    outbox_same_chat_min_sec: float = 1.0  # 同群批量连发相邻短句最小间隔（秒，贴近真人连敲回车节奏）
    outbox_same_chat_max_sec: float = 2.8  # 同群批量连发相邻短句最大间隔（秒）
    outbox_cross_chat_min_sec: float = 0.8  # 跨群错峰发射最小间隔（秒）
    outbox_cross_chat_max_sec: float = 2.2  # 跨群错峰发射最大间隔（秒）
    outbox_extreme_stale_msgs: int = 0  # Outbox 延迟期极端刷屏取消门槛（0 表示关闭；>0 时仅在首条发出前生效，绝不腰斩连发）


@dataclass(slots=True)
class LLMSourceConfig:
    """可复用的模型服务商 / 中转站连接源配置（供各角色按名称引用）。"""

    api_base: str = "https://api.openai.com/v1"
    api_key: str = ""
    api_key_env: str = ""  # 可选：指定从哪个环境变量读取 API Key（如 SILICONFLOW_API_KEY）
    timeout_sec: float = 60.0
    extra_headers: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class ModelPricingConfig:
    """单个模型的 Token 定价（单位：每百万 1M Tokens，用于 WebUI 成本核算与预算/投喂金额换算）。"""

    currency: str = "USD"
    input_per_1m: float | None = None
    cached_input_per_1m: float | None = None
    output_per_1m: float | None = None

    @property
    def is_configured(self) -> bool:
        return (
            self.input_per_1m is not None
            or self.cached_input_per_1m is not None
            or self.output_per_1m is not None
        )

    @property
    def currency_symbol(self) -> str:
        return currency_symbol(self.currency)

    def effective_input_rate(self) -> float:
        return max(0.0, float(self.input_per_1m or 0.0))

    def effective_cached_rate(self) -> float:
        if self.cached_input_per_1m is not None:
            return max(0.0, float(self.cached_input_per_1m))
        return self.effective_input_rate()

    def effective_output_rate(self) -> float:
        return max(0.0, float(self.output_per_1m or 0.0))

    def compute_cost(
        self,
        *,
        prompt_tokens: int,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> float:
        """按未命中输入 / 缓存命中输入 / 输出分别计费（返回对应币种金额）。"""
        p = max(0, int(prompt_tokens))
        c = max(0, min(p, int(cached_tokens)))
        uncached = max(0, p - c)
        out = max(0, int(completion_tokens))
        return (
            uncached * self.effective_input_rate()
            + c * self.effective_cached_rate()
            + out * self.effective_output_rate()
        ) / 1_000_000.0


def currency_symbol(currency: str) -> str:
    cur = (currency or "USD").strip().upper()
    return {"USD": "$", "CNY": "¥", "RMB": "¥", "EUR": "€", "GBP": "£", "JPY": "¥"}.get(
        cur, f"{cur} "
    )


def format_money(amount: float, currency: str = "USD") -> str:
    """按金额量级自适应小数位格式化展示（兼顾 Flash 模型千分之一美元级精细开销）。"""
    sym = currency_symbol(currency)
    val = float(amount)
    abs_v = abs(val)
    sign = "-" if val < 0 else ""
    if abs_v == 0.0:
        return f"{sym}0.00"
    if abs_v >= 1.0:
        return f"{sign}{sym}{abs_v:.2f}"
    if abs_v >= 0.01:
        return f"{sign}{sym}{abs_v:.3f}"
    return f"{sign}{sym}{abs_v:.4f}"


def _infer_model_family_ratios(
    model: str, *, allow_gpt4o: bool = True
) -> tuple[float, float, str] | None:
    """当未显式配置 [pricing] 时，按主流模型族官方定价特征推导 (cached/input, output/input, family_tag)。"""
    m = (model or "").strip().lower()
    if not m or m.startswith(("test-", "test_", "mock")):
        return None
    if any(k in m for k in ("qwen3.8", "qwen3", "qwen-flash", "qwen-plus", "qwen-max", "qwen-turbo", "qwq")):
        return (0.1067, 3.1333, "family:qwen3")
    if m == "deepseek-flash" or "deepseek-v4" in m:
        return (0.0200, 4.0000, "family:deepseek-v4")
    if "deepseek" in m:
        return (0.1000, 4.0000, "family:deepseek")
    if "claude" in m:
        return (0.1000, 5.0000, "family:claude")
    if "gemini" in m:
        return (0.2500, 4.0000, "family:gemini")
    if any(k in m for k in ("gpt-6", "gpt-5")):
        return (0.1000, 5.0000, "family:gpt5+")
    if any(k in m for k in ("gpt-4.1", "o3", "o4", "o1")):
        return (0.2500, 4.0000, "family:openai-4.1")
    if allow_gpt4o and "gpt-4o" in m:
        return (0.5000, 4.0000, "family:gpt-4o")
    if any(k in m for k in ("kimi", "moonshot")):
        return (0.2500, 3.0000, "family:kimi")
    if "glm" in m:
        return (0.2000, 3.0000, "family:glm")
    if "doubao" in m:
        return (0.2000, 3.0000, "family:doubao")
    return None


@dataclass(slots=True)
class LLMRouteConfig:
    """单个逻辑对话模型路由配置（OpenAI-Compatible）。"""

    source: str = ""  # 推荐：引用 [llm.sources.<name>] 中的源名称
    api_base: str = ""  # 也可直接填写以覆盖 source
    api_key: str = ""
    model: str = "gpt-4o-mini"
    temperature: float = 0.7
    max_tokens: int = 1024
    timeout_sec: float | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)
    # 可选思考/推理总闸（None=由 [thinking] 场景策略决定；false=强制关闭该路由思考）
    enable_thinking: bool | None = None
    thinking_budget: int = 512  # 兼容旧配置：未传 thinking_level 时的默认低档 Token 上限
    thinking_effort: str = "low"  # 兼容旧配置：未传 thinking_level 时的默认低档推理档位
    thinking_param_mode: str = "auto"  # "auto" | "qwen" | "openai" | "none"
    # 可选内联定价覆盖（每百万 Token）；未填写时自动从 models.toml 的 [pricing."<model>"] 查找
    currency: str = ""
    input_per_1m: float | None = None
    cached_input_per_1m: float | None = None
    output_per_1m: float | None = None


@dataclass(slots=True)
class EmbeddingRouteConfig:
    """可选的远程 Embedding API 路由配置（未启用或失败时自动降级为纯 FTS5）。"""

    enabled: bool = False
    source: str = ""  # 引用 [llm.sources.<name>]
    api_base: str = ""
    api_key: str = ""
    model: str = ""
    dimensions: int | None = None
    timeout_sec: float | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)
    # 可选内联定价覆盖（每百万 Token）
    currency: str = ""
    input_per_1m: float | None = None
    cached_input_per_1m: float | None = None
    output_per_1m: float | None = None


@dataclass(slots=True)
class LLMConfig:
    """多模型路由配置：支持从独立 models.toml 加载 Provider 源与模型定价 + 按角色引用。"""

    provider: str = "openai"  # "openai" | "mock"
    models_file: str = "models.toml"  # 独立模型供应商与密钥文件（列入 .gitignore 防泄露）
    sources: dict[str, LLMSourceConfig] = field(default_factory=dict)
    pricing: dict[str, ModelPricingConfig] = field(default_factory=dict)
    main: LLMRouteConfig = field(default_factory=LLMRouteConfig)
    skim: LLMRouteConfig | None = None  # 为 None 时复用 main
    memory: LLMRouteConfig | None = None  # 为 None 时复用 main
    embedding: EmbeddingRouteConfig | None = None  # 可选远程向量模型

    def _resolve_connection(
        self,
        source_name: str,
        api_base: str,
        api_key: str,
        timeout_sec: float | None,
        extra_headers: dict[str, str],
    ) -> tuple[str, str, float, dict[str, str]]:
        src = self.sources.get(source_name) if source_name else None
        resolved_base = api_base or (src.api_base if src else "") or "https://api.openai.com/v1"
        resolved_key = api_key or (src.api_key if src else "")
        if not resolved_key and src and src.api_key_env:
            resolved_key = os.environ.get(src.api_key_env, "")
        if not resolved_key:
            resolved_key = os.environ.get("OPENAI_API_KEY", "")
        resolved_timeout = (
            timeout_sec
            if timeout_sec is not None
            else (src.timeout_sec if src else 60.0)
        )
        headers: dict[str, str] = {}
        if src and src.extra_headers:
            headers.update(src.extra_headers)
        if extra_headers:
            headers.update(extra_headers)
        return resolved_base, resolved_key, resolved_timeout, headers

    def route(self, role: str) -> LLMRouteConfig:
        """解析指定逻辑角色的最终生效连接配置（自动合并所引用的 source）。"""
        raw = self.main
        if role == "skim" and self.skim is not None:
            raw = self.skim
        elif role == "memory" and self.memory is not None:
            raw = self.memory

        base, key, timeout, headers = self._resolve_connection(
            raw.source, raw.api_base, raw.api_key, raw.timeout_sec, raw.extra_headers
        )
        return LLMRouteConfig(
            source=raw.source,
            api_base=base,
            api_key=key,
            model=raw.model,
            temperature=raw.temperature,
            max_tokens=raw.max_tokens,
            timeout_sec=timeout,
            extra_headers=headers,
            enable_thinking=raw.enable_thinking,
            thinking_budget=raw.thinking_budget,
            thinking_effort=raw.thinking_effort,
            thinking_param_mode=raw.thinking_param_mode,
            currency=raw.currency,
            input_per_1m=raw.input_per_1m,
            cached_input_per_1m=raw.cached_input_per_1m,
            output_per_1m=raw.output_per_1m,
        )

    def resolve_embedding(self) -> EmbeddingRouteConfig | None:
        """若已启用 Embedding 路由则返回合并 source 后的完整配置，否则返回 None。"""
        raw = self.embedding
        if raw is None or not raw.enabled or not raw.model:
            return None
        base, key, timeout, headers = self._resolve_connection(
            raw.source, raw.api_base, raw.api_key, raw.timeout_sec, raw.extra_headers
        )
        return EmbeddingRouteConfig(
            enabled=True,
            source=raw.source,
            api_base=base,
            api_key=key,
            model=raw.model,
            dimensions=raw.dimensions,
            timeout_sec=timeout,
            extra_headers=headers,
            currency=raw.currency,
            input_per_1m=raw.input_per_1m,
            cached_input_per_1m=raw.cached_input_per_1m,
            output_per_1m=raw.output_per_1m,
        )

    def resolve_pricing(
        self, model: str, *, role: str | None = None
    ) -> ModelPricingConfig | None:
        """解析指定模型的生效定价（优先路由内联覆盖，其次 models.toml/config.toml 的 [pricing] 表）。"""
        model_key = (model or "").strip()
        base: ModelPricingConfig | None = None
        if model_key:
            base = self.pricing.get(model_key)
            if base is None:
                lower = model_key.lower()
                for k, v in self.pricing.items():
                    if k.lower() == lower:
                        base = v
                        break

        # 查找对应逻辑角色上的内联定价覆盖
        route_obj: LLMRouteConfig | EmbeddingRouteConfig | None = None
        if role == "embedding":
            route_obj = self.embedding
        elif role in ("main", "skim", "memory"):
            route_obj = self.route(role)
        elif model_key:
            for cand in (self.main, self.skim, self.memory, self.embedding):
                if cand is not None and cand.model == model_key:
                    if (
                        cand.input_per_1m is not None
                        or cand.cached_input_per_1m is not None
                        or cand.output_per_1m is not None
                    ):
                        route_obj = cand
                        break

        if route_obj is not None and (not model_key or route_obj.model == model_key):
            has_inline = (
                route_obj.input_per_1m is not None
                or route_obj.cached_input_per_1m is not None
                or route_obj.output_per_1m is not None
            )
            if has_inline:
                merged = ModelPricingConfig(
                    currency=route_obj.currency or (base.currency if base else "USD"),
                    input_per_1m=(
                        route_obj.input_per_1m
                        if route_obj.input_per_1m is not None
                        else (base.input_per_1m if base else None)
                    ),
                    cached_input_per_1m=(
                        route_obj.cached_input_per_1m
                        if route_obj.cached_input_per_1m is not None
                        else (base.cached_input_per_1m if base else None)
                    ),
                    output_per_1m=(
                        route_obj.output_per_1m
                        if route_obj.output_per_1m is not None
                        else (base.output_per_1m if base else None)
                    ),
                )
                return merged if merged.is_configured else None

        return base if (base is not None and base.is_configured) else None

    def resolve_token_weights(
        self,
        energy_cfg: EnergyConfig,
        *,
        role: str = "main",
        model: str = "",
    ) -> tuple[float, float, float, str]:
        """解析以「主模型未命中输入 Token = 1.0」为单位基准的 (prompt_w, cached_w, completion_w, source)。

        优先级：
        1. `auto_weights_from_pricing=True` 且存在配置定价（`models.toml [pricing]` 或路由内联定价）：
           直接按真实 `rate / main_input_rate` 归一化（支持主/子模型跨模型相对单价折算及免费向量 0 权重）；
        2. 未配定价表但模型名命中主流模型族（Qwen3 / DeepSeek / Claude / Gemini / GPT / Kimi / GLM）：
           按该模型族典型官方缓存折扣与输出倍率特化；
        3. 回退到 `energy_cfg` 中的手动 `prompt_weight / cached_weight / completion_weight`。
        """
        manual_in = max(0.0, float(getattr(energy_cfg, "prompt_weight", 1.0)))
        manual_cache = max(0.0, float(getattr(energy_cfg, "cached_weight", 0.2)))
        manual_out = max(0.0, float(getattr(energy_cfg, "completion_weight", 3.0)))
        if not bool(getattr(energy_cfg, "auto_weights_from_pricing", True)):
            return (manual_in, manual_cache, manual_out, "manual")

        target_model = (model or "").strip()
        if not target_model:
            if role == "embedding":
                target_model = (self.embedding.model if self.embedding else "").strip()
            else:
                target_model = self.route(role).model.strip()

        target_p = self.resolve_pricing(target_model, role=role) if target_model else None
        main_model = self.route("main").model.strip()
        main_p = self.resolve_pricing(main_model, role="main") if main_model else None

        if target_p is not None:
            t_in = target_p.effective_input_rate()
            t_cache = target_p.effective_cached_rate()
            t_out = target_p.effective_output_rate()
            if t_in <= 0.0 and t_cache <= 0.0 and t_out <= 0.0:
                return (0.0, 0.0, 0.0, f"pricing:{target_model}(free)")
            if (
                main_p is not None
                and main_p.effective_input_rate() > 0.0
                and target_p.currency.strip().upper() == main_p.currency.strip().upper()
            ):
                base_in = main_p.effective_input_rate()
            elif t_in > 0.0:
                base_in = t_in
            else:
                base_in = max(1e-6, t_out / max(0.5, manual_out))
            return (
                round(t_in / base_in, 6),
                round(t_cache / base_in, 6),
                round(t_out / base_in, 6),
                f"pricing:{target_model}",
            )

        fam = _infer_model_family_ratios(
            target_model, allow_gpt4o=(self.provider != "mock")
        )
        if fam is not None:
            c_ratio, o_ratio, fam_tag = fam
            return (1.0, round(c_ratio, 6), round(o_ratio, 6), fam_tag)

        return (manual_in, manual_cache, manual_out, "manual")

    def estimate_effective_tokens_cost(
        self,
        effective_tokens: float,
        energy_cfg: EnergyConfig,
        *,
        role: str = "main",
    ) -> dict[str, Any] | None:
        """按当前主模型定价与生效等效 Token 权重，将等效 Token 预算/投喂量折算为估算金额与上限金额。"""
        route_cfg = self.route(role)
        pricing = self.resolve_pricing(route_cfg.model, role=role)
        if pricing is None:
            return None

        w_in, w_cache, w_out, w_src = self.resolve_token_weights(
            energy_cfg, role=role, model=route_cfg.model
        )
        eff_w_in = max(1e-6, w_in)
        rate_in = pricing.effective_input_rate() / eff_w_in
        rate_cache = (pricing.effective_cached_rate() / w_cache) if w_cache > 1e-6 else rate_in
        rate_out = (pricing.effective_output_rate() / w_out) if w_out > 1e-6 else rate_in

        # 当 auto_weights_from_pricing 开启且按定价归一化时，rate_in == rate_cache == rate_out，折算零误差
        est_per_1m_eff = 0.55 * rate_in + 0.15 * rate_cache + 0.30 * rate_out
        max_per_1m_eff = max(rate_in, rate_cache, rate_out)
        min_per_1m_eff = min(rate_in, rate_cache, rate_out)

        tokens = max(0.0, float(effective_tokens))
        est_cost = (tokens / 1_000_000.0) * est_per_1m_eff
        max_cost = (tokens / 1_000_000.0) * max_per_1m_eff

        return {
            "model": route_cfg.model,
            "currency": pricing.currency,
            "symbol": pricing.currency_symbol,
            "weights": {
                "prompt": round(w_in, 4),
                "cached": round(w_cache, 4),
                "completion": round(w_out, 4),
                "source": w_src,
            },
            "est_per_1m_eff": round(est_per_1m_eff, 6),
            "max_per_1m_eff": round(max_per_1m_eff, 6),
            "min_per_1m_eff": round(min_per_1m_eff, 6),
            "est_cost": round(est_cost, 6),
            "max_cost": round(max_cost, 6),
            "est_formatted": format_money(est_cost, pricing.currency),
            "max_formatted": format_money(max_cost, pricing.currency),
        }


@dataclass(slots=True)
class RhythmConfig:
    """节律状态机配置（ACTIVE / RESTING / SLEEPING）。"""

    active_tick_min_sec: float = 28.0  # 活跃期心跳默认约 30 秒（28-32s 微抖动）
    active_tick_max_sec: float = 32.0
    active_brief_rest_min_sec: float = 12.0  # 活跃连聊结束后选择“歇十几秒再来一轮”的短间隔
    active_brief_rest_max_sec: float = 18.0
    rest_tick_min_sec: float = 240.0  # 非活跃期最低 4 分钟瞥一眼，主要判断是否变活跃
    rest_tick_max_sec: float = 600.0
    rest_min_unread: int = 2  # v1.8.2 休息期无@时至少攒满 N 条未读才心跳唤醒（过滤单条碎句空转，设为1恢复旧行为）
    rest_max_unread_age_sec: float = 900.0  # 休息期单条未读最长晾置兜底（15分钟），超时哪怕只有1条也放行看一眼
    sleep_tick_min_sec: float = 1200.0
    sleep_tick_max_sec: float = 3000.0
    active_idle_decay_sec: float = 420.0  # 活跃波次内连续无互动超过 7 分钟则自然冷场下线回休息期
    active_max_duration_sec: float = 1800.0  # 单次活跃波次兜底时长上限（规划器启用时按波次信封 D_eff 动态控制）
    at_wake_cooldown_sec: float = 45.0  # 非管理员 @Bot 的强唤醒冷却时间（防连环 @ 刷 Token）
    ignore_at_during_sleep: bool = True  # 深夜睡眠期忽略普通群友 @ 强唤醒（仅管理员可吵醒）
    message_debounce_sec: float = 3.5  # 收到普通消息后的最小静默防抖时间
    sleep_start_hour: int = 1  # 凌晨 1:00 进入睡眠基线时段
    sleep_end_hour: int = 8  # 早 8:00 退出睡眠基线时段
    rest_maintenance_interval_sec: float = 600.0  # 休息期维护任务间隔
    # 拟人化 RESTING ⇄ ACTIVE 周期循环（蓄势后自然上线水群，冷场或聊够后下线休整）
    active_cycle_enabled: bool = True
    active_cycle_min_energy_pct: float = 60.0  # 旧模式兼容阈值
    active_cycle_min_interval_min: float = 90.0  # 旧模式兼容间隔（分钟）
    active_cycle_max_interval_min: float = 180.0
    active_cycle_hot_unread: int = 6  # 单群短时热聊提前兑换活跃波次的未读条数门槛
    active_cycle_hot_window_min: float = 10.0  # 热聊统计时间窗（分钟）
    active_idle_heartbeats_exit: int = 10  # ACTIVE 连续 N 次心跳无新未读则判定冷场自然下线回 RESTING
    active_batch_unread_trigger: int = 10  # v1.9.0 ACTIVE 期间未满心跳即攒够 N 条未读时提前触发下一波批处理


@dataclass(slots=True)
class HorizonConfig:
    """三层视野分辨率与交接原文配置（支持与上次唤醒间隔及未读条数动态挂钩）。"""

    handoff_tail_count: int = 8  # 两次唤醒交接自动附带的最后 5-10 句原文
    open_chat_latest_count: int = 8  # 进群默认展示的最新原文条数
    wake_preview_enabled: bool = True  # v1.8.1 醒来快照自动内联最优先会话最新原文预览，省去“看一眼就潜水”的多余 read_chat
    wake_preview_messages: int = 10  # 醒来内联预览最多展示的最新消息条数（与活跃期一致，避免休息期只看半截话被迫二次翻屏）
    wake_preview_max_chars: int = 900  # 单群醒来预览字符软预算（多群受 wake_preview_total_max_chars 封顶）
    wake_preview_active_messages: int = 10  # 高意向唤醒(@/私聊/活跃周期/计划到点)内联预览最大条数
    wake_preview_active_max_chars: int = 900  # 高意向唤醒内联预览字符软预算
    wake_preview_max_chats: int = 3  # v1.9.0 单次多群并发唤醒最多同时展开的会话数（1=单群模式）
    wake_preview_total_max_chars: int = 1600  # 多群并发预览总字符硬预算（防多群叠爆动态区）
    scroll_page_size: int = 12  # 相对向上翻一屏的条数
    near_max_messages: int = 100  # 近景高清原文基础回溯条数（动态最高可扩展至 2.5x = 250 条）
    near_max_age_sec: int = 4 * 3600  # 近景高清原文基础回溯时间（4小时，动态最高可扩展至 3x = 12 小时）
    mid_max_messages: int = 800  # 中景模糊速览基础回溯条数（动态最高可扩展至 2x = 1600 条）
    mid_max_age_sec: int = 5 * 86400  # 中景模糊速览基础回溯时间（5天，动态最高可扩展至 2x = 10 天）
    dynamic_unread_near_ratio: float = 1.0  # 未读条数拉升近景上限的权重（0 表示关闭动态扩界）
    dynamic_near_max_mult: float = 2.5  # 动态近景条数上限相对基线的最大倍率
    dynamic_near_age_max_mult: float = 3.0  # 动态近景时间上限相对基线的最大倍率（覆盖整晚睡眠）
    dynamic_mid_max_mult: float = 2.0  # 动态中景上限相对基线的最大倍率


@dataclass(slots=True)
class SessionConfig:
    """单次 Agent Session 的预算护栏与连聊参数（区分非活跃轻聊与 ACTIVE 连续发言监听）。"""

    max_duration_sec: float = 90.0  # 非活跃期单次清醒最长时长（90 秒）
    max_steps: int = 8  # 非活跃期单次 Session 最大步数（读写能力同活跃期一致，鼓励 1-2 步批处理收尾）
    soft_limit_ratio: float = 0.8  # 达到预算 80% 注入温和收尾提醒
    max_messages_sent: int = 4  # 非活跃期单群最大发送消息条数（鼓励同话题拆成 2-3 条连发短句）
    rest_batch_max_messages: int = 6  # v1.13.0 非活跃期跨群批处理单轮总发言上限（单群受 max_messages_sent 限制）
    active_max_duration_sec: float = 180.0  # ACTIVE 活跃连聊单次 Session 最长时长（3 分钟）
    active_max_steps: int = 20  # ACTIVE 活跃连聊单次 Session 最大步数
    active_max_messages_sent: int = 10  # ACTIVE 活跃连聊单次允许连续多气泡发言（最高 10 条短句）
    default_listen_wait_sec: float = 18.0  # listen_chat 默认等待回复时间
    max_listen_wait_sec: float = 35.0  # listen_chat 允许的最大单次等待时间
    listen_debounce_sec: float = 2.5  # 连聊等待到首条新消息后的短防抖窗口
    max_listen_calls_group: int = 1  # v1.9.0 普通群聊单轮 listen_chat 硬限次（防副轨退化为逐条轮询）
    max_listen_calls_private: int = 3  # 私聊/管理员 1v1 单轮 listen_chat 上限
    stale_check_threshold: int = 35  # 思考期间同群暴涨超过该条数触发过时提醒（宽松兜底；0 表示关闭，带 reply_to 豁免）
    rolling_compact_enabled: bool = True  # 达到上下文大小阈值时才压缩较早的完整回合
    compact_context_max_chars: int = 24_000  # 消息文本大小阈值（含系统/唤醒前缀、工具调用/结果和回放的思考）
    compact_max_chars: int = 400  # 压缩后会话检查点的字数上限
    dynamic_thinking_enabled: bool = False  # 已弃用（仅保留读取兼容；思考档位统一改由 [thinking] 场景策略控制）
    active_window_token_budget: int = 35_000  # 单次 ACTIVE 水群窗口软预算上限（超额自然收尾回 RESTING）


@dataclass(slots=True)
class ThinkingConfig:
    """基于场景的思考档位策略配置（以全量 low 为默认基准，支持按场景自定义升/降档）。

    可选档位：""（继承 default，仅主对话覆盖项允许）| "off" | "minimal" | "low" | "medium" | "high"
    """

    # 1. 主对话基础档位（全量基准点）
    default: str = "low"
    # 可选按唤醒类型覆盖（留空 "" 继承 default）
    resting_heartbeat: str = ""  # RESTING 普通心跳巡检（默认跟随 low；省钱可设 "off" / "minimal"）
    direct_call: str = ""  # 群 @Bot / 普通私聊 / 特别关注私聊
    admin: str = ""  # 开发者私聊 / 群 @
    proactive: str = ""  # 主动挑起话题 / 计划到点

    # 2. 主对话复杂场景自动提档（与基础档位取更高者；留空 "" 表示不额外提档）
    active: str = "medium"  # 处于 ACTIVE 活跃水群状态时
    multi_chat: str = "medium"  # 并发处理 >= 2 个活跃会话（多群并发唤醒 / 跨群并发回复）时
    multi_step: str = ""  # 进入 Step 2+ 深入回合（翻前情/查记忆后继续决策）

    # 3. 后台子任务独立档位
    sleep_consolidate: str = "medium"  # 深夜全局睡眠记忆整理（每天最多 1 次）
    memory_consolidate: str = "off"  # 日间/按次常规记忆巩固
    skim: str = "off"  # read_chat(action="skim") 中景速览子模型

    # 4. Qwen / DeepSeek-v3 等 budget 类模型各档位 Token 上限
    budget_minimal: int = 256
    budget_low: int = 512
    budget_medium: int = 1536
    budget_high: int = 4096


@dataclass(slots=True)
class EnergyConfig:
    """v1.16.0 第一性原理分类单耗 + 星期/时段加权日预算 + 会话后滚动节律规划配置（含向后兼容旧字段）。"""

    # 控制拟人节律规划与动态节流；无论是否启用，都严格执行自然月硬限额。
    enabled: bool = True
    # 默认以主模型未命中输入=1.0 为单位，自动从模型定价或模型族特征特化缓存与输出权重；关闭或无匹配时回退下方手动权重
    auto_weights_from_pricing: bool = True
    # 手动回退等效 Token 权重：未命中输入 1.0, KV Cache 命中 0.2, 输出(含CoT) 3.0
    prompt_weight: float = 1.0
    cached_weight: float = 0.2
    completion_weight: float = 3.0
    # 本地自然月已入账的等效 Token 硬上限；仅投喂或提高此配置可增加额度。
    monthly_effective_budget: int = 12_000_000

    # --- v1.16.0 星期/时段加权日预算与会话后滚动节律规划（一级核心旋钮） ---
    planner_enabled: bool = True  # 启用新版分类单耗 + 滚动时域节律规划器
    weekend_budget_mult: float = 1.5  # 周六/周日相对工作日的日额度权重倍率
    weekday_weights: list[float] = field(default_factory=list)  # 可选 7 天自定义权重 [周一..周日]，留空由 weekend_budget_mult 生成
    rhythm_style: str = "balanced_waves"  # "balanced_waves" | "long_deep" | "frequent_short" | "custom"
    target_active_bouts_per_day: int = 3  # 期望每日活跃波次数（超出物理/预算边界时自动截断并告警）
    target_active_bout_minutes: float = 20.0  # 期望单次活跃波次持续分钟数（硬边界 5~60m）
    evening_activity_weight: float = 1.6  # 晚间黄金档（18:00~入睡）活跃分布密度先验权重
    morning_activity_weight: float = 0.65  # 早间（起床~12:00）活跃分布密度先验权重
    auto_activity_weights: bool = True  # 自动从 messages 表近 N 天消息分布平滑学习 24h 与星期活跃权重（混合上述先验）
    activity_learn_days: int = 14  # 自动学习群活跃曲线的滚动历史天数窗口（3~60 天）
    max_active_duty_ratio: float = 0.40  # 防话痨硬上限：每日总活跃时长最多占清醒时长的比例
    rest_patrol_per_chat_messages: int = 1  # 休息期普通心跳单群轻发言上限（0 表示沿用 session.max_messages_sent）
    rest_patrol_total_messages: int = 2  # 休息期普通心跳跨群总发言上限
    rest_patrol_max_steps: int = 4  # 休息期普通心跳最大步数（鼓励潜水或随口 1 句，想深聊则提前兑换 ACTIVE 波次）

    # --- 兼容旧配置字段（静默保留读取兼容，防止旧 config.toml / 旧配置包报错） ---
    window_5h_budget: int = 0
    window_5h_ratio: float = 0.55
    window_5h_enter_pct: float = 10.0
    window_5h_exit_pct: float = 40.0
    hourly_effective_budget: int = 150_000
    daily_effective_budget: int = 650_000
    weekly_effective_budget: int = 3_600_000
    comfort_waves_per_day: float = 4.5
    idle_budget_share: float = 0.22
    drain_per_session: float = 3.0
    drain_per_loop: float = 2.2
    drain_per_message: float = 0.0
    drain_per_active_min: float = 1.5
    drain_per_10k_tokens: float = 0.8
    abundant_threshold: float = 0.70
    normal_threshold: float = 0.35
    tired_threshold: float = 0.15
    recharge_enter_pct: float = 15.0
    recharge_exit_pct: float = 70.0
    chatter_soft_msgs_15m: int = 0
    chatter_hard_msgs_15m: int = 0
    # 心情条与长期均值死区负反馈参数（死区内零梯度保留个性，越界平滑拉回）
    mood_baseline: float = 50.0
    mood_half_life_hours: float = 4.0
    mood_deadband_low: float = 30.0
    mood_deadband_high: float = 70.0
    mood_ema_hours: float = 48.0
    mood_adapt_rate: float = 0.08
    energy_deadband_low: float = 0.35
    energy_deadband_high: float = 0.78
    energy_ema_hours: float = 24.0
    energy_adapt_rate: float = 0.06
    # 主动挑起话题（非齐次泊松 0-Token 触发，非硬指标软目标每天 1-2 次）
    proactive_enabled: bool = True
    proactive_target_per_day: float = 1.5
    proactive_min_cooldown_hours: float = 3.0
    proactive_quiet_min_minutes: float = 15.0
    proactive_self_monologue_cooldown_hours: float = 8.0
    # 预期消耗 ROI 与探索加成参数
    roi_base_cost_tokens: float = 16_000.0
    roi_prior_alpha: float = 1.5
    roi_prior_beta: float = 1.5
    roi_decay: float = 0.85
    roi_exploration_weight: float = 0.12
    # 开发者投喂 Token 的心情加成参数
    feed_mood_per_10k: float = 1.5
    feed_mood_max_bonus: float = 12.0
    consolidation_batch_min_msgs: int = 16


@dataclass(slots=True)
class CalibrationConfig:
    """在线成本自校准先验（零隐私；导出配置包时自动写入，供同模型新实例免磨合冷启动）。"""

    tokens_per_pt: float = 0.0
    tokens_per_peek: float = 0.0
    source_model: str = ""
    prompt_pack: str = ""
    thinking_mode: str = ""
    sample_waves: float = 0.0
    calibrated_at: float = 0.0
    variants_json: str = ""  # v1.16.0 5 类会话变体校准快照 JSON


@dataclass(slots=True)
class HomeostasisConfig:
    """旧版自我统计稳态配置（保留以向后兼容旧 config.toml，核心控制已升级由 [energy] 接管）。"""

    enabled: bool = True
    soft_msgs_15m: int = 4
    hard_msgs_15m: int = 8
    soft_msgs_60m: int = 14
    target_active_ratio_30m: float = 0.12
    max_active_ratio_30m: float = 0.35
    mid_fatigue_min_unread: int = 3
    high_fatigue_min_unread: int = 6
    max_tick_multiplier: float = 2.5
    quiet_boost_minutes: float = 45.0
    quiet_quota_bonus: int = 1
    quiet_steps_bonus: int = 2


@dataclass(slots=True)
class ProfilesConfig:
    """群成员个人印象档案与个体 @ 概率忽略/负反馈稳态配置。"""

    enabled: bool = True
    base_at_accept_prob: float = 0.70  # 普通群友被 @ 的基础响应概率（默认 70%，再按熟络度与好感微调）
    min_at_accept_prob: float = 0.05  # 响应概率下限（极端刷屏/极低好感时仍留 5% 极低概率）
    max_at_accept_prob: float = 0.95  # 普通群友响应概率上限（管理员与特殊私聊始终为 100%）
    familiarity_stranger_mult: float = 0.85  # 熟络度微调倍率：陌生（0.70 × 0.85 ≈ 60%）
    familiarity_acquaintance_mult: float = 1.00  # 熟络度微调倍率：眼熟（0.70 × 1.00 = 70%）
    familiarity_close_mult: float = 1.15  # 熟络度微调倍率：熟络（0.70 × 1.15 ≈ 80.5%）
    target_at_success_per_hour: float = 2.0  # 每个普通群友每小时成功 @ 出 Bot 的基础稳态目标值
    active_talker_bonus_cap: float = 1.0  # 正常聊天较活跃的群友最多额外获得的每小时目标加成
    active_talker_log_weight: float = 0.35  # 正常发言频率与目标值的对数关联权重
    affinity_weight: float = 0.70  # 好感系数 affinity ∈ [-1, 1] 对响应概率的指数修正强度
    private_at_prob_mult: float = 1.0  # 普通用户私聊相对群内 @ 的响应概率倍率（默认 1.0 与群 @ 一致）
    open_chat_brief_max_people: int = 4  # open_chat 末尾最多附带几名眼熟群友的极简提示


@dataclass(slots=True)
class MemoryConfig:
    """v1.11.0 记忆系统、优先级衰减中期记忆池、人物标签与随机联想配置。"""

    enable_background_consolidation: bool = True
    consolidation_schedule: str = "sleep_nightly"  # v1.14.0: "sleep_nightly"(夜晚睡眠全局单次巩固) | "realtime"(旧版每轮) | "off"
    consolidation_two_stage: bool = True  # realtime 模式下的两阶段精确巩固（sleep_nightly 默认单阶段全局整理）
    sleep_consolidation_min_interval_hours: float = 18.0  # 夜晚自动全局整理的最小间隔（防跨午夜同夜重复跑）
    sleep_consolidation_max_retries_per_night: int = 2  # 每晚睡眠整理失败最大重试次数（达上限后暂停至次夜，防截断死循环烧钱）
    sleep_consolidation_retry_backoff_sec: float = 1800.0  # 睡眠整理失败后的最小重试冷却（秒，默认 30 分钟）
    sleep_consolidation_max_transcript_chars: int = 3600  # 夜晚整理注入当天已观察聊天片段的总字符硬上限
    sleep_consolidation_max_recent_memories: int = 24  # 夜晚整理注入今日新增与相关旧记忆的最大条数
    sleep_consolidation_max_profiles: int = 12  # 夜晚整理注入今日活跃人物档案的最大人数
    serendipity_count: int = 1  # 非紧急唤醒时随机联想抽样条数（0 表示关闭）
    recall_default_top_k: int = 6
    # v1.8.2 / v1.11.0 醒来混合 Embedding RAG 高阈值预注入（touch=False、短超时降级、与中期池/人物标签互补去重）
    wake_rag_enabled: bool = True
    wake_rag_top_k: int = 2  # v1.11.0 中期池(8条)+人物标签直查已承接近期话题，远期 RAG 缩至 2 条省 Token
    wake_rag_min_vec_sim: float = 0.50  # 向量余弦相似度硬门槛（不达标不注入，防止噪声污染）
    wake_rag_min_fts_rel: float = 0.45  # 降级纯 FTS5 时的相关性硬门槛
    wake_rag_max_chars: int = 200  # 预注入记忆总字数硬上限
    wake_rag_timeout_sec: float = 1.5  # 外部 Embedding 短超时，超时自动静默降级为 FTS5
    wake_person_tag_max_items: int = 3  # 醒来时按在场人物标签 0-Embedding 直查的长期记忆条数上限
    default_half_life_days: float = 14.0  # 默认长期记忆衰减半衰期
    archive_score_threshold: float = 0.12  # 长期记忆衰减到该阈值以下转入软归档
    # 中期记忆池：按 1~3 轮 ACTIVE 周期快速流转（易晋升长期记忆、易自然过期，不长期占位）
    board_max_items: int = 8
    board_max_total_chars: int = 320
    board_max_item_chars: int = 55
    board_half_life_low_hours: float = 3.0  # low 档优先级半衰期（小时，约 1 轮活跃期淡出）
    board_half_life_mid_hours: float = 6.0  # mid 档优先级半衰期（小时，约 2 轮活跃期淡出）
    board_half_life_high_hours: float = 10.0  # high 档优先级半衰期（小时，约 3 轮活跃期淡出）
    board_expire_eff_threshold: float = 0.18  # 有效优先级跌破该阈值自动过期移出中期板（未到期定时提醒豁免）
    board_ping_boost: float = 0.18  # 单次轻量 ping 小幅回血量（封顶 base_priority，不升档）
    board_auto_ping_enabled: bool = True  # 发消息命中中期记忆关键词/关联人物时 0-Token 自动小幅续命
    board_auto_ping_cooldown_sec: float = 7200.0  # 单条被动自动续命最小冷却（秒，防刷屏永生）
    board_review_idle_wakes: int = 3  # 连续几轮有效唤醒未用到后标为「待评估」并触发温和加速衰减
    board_max_idle_wakes: int = 6  # 连续几轮有效唤醒未用到后自动过期移出中期板（0 表示关闭）
    board_idle_debounce_sec: float = 1800.0  # 两次闲置计次最小间隔（秒，防活跃期短时连醒误杀）
    board_remove_on_promote: bool = True  # 晋升长期记忆后立即移出中期板释放槽位（未到期定时提醒除外）
    board_promote_min_age_hours: float = 0.0  # 兼容旧配置：无互动纯久留自动晋升时长（0 表示关闭，避免无用条目自动入长期）
    board_promote_min_eff_priority: float = 0.42  # 兼容旧配置：纯久留自动晋升所需的最低有效优先级
    board_promote_boost_count: int = 2  # 有效使用/续命达到该次数触发自动晋升长期记忆
    board_promote_boost_min_age_hours: float = 2.0  # 复用自动晋升的最小驻留时长（小时，跨波次即可轻松晋升）


@dataclass(slots=True)
class PromptsConfig:
    """包式可组合提示词配置（五层正交结构 + Basic 基础包回退 + {Pack/...} 跨包引用）。"""

    base_dir: Path = field(default_factory=lambda: Path("prompts"))
    base_pack: str = "Basic"  # 兜底基础包目录名
    pack: str = "Basic"  # 当前启用的人格/提示词扩展包（未覆写的模块自动回退到 base_pack）
    hot_reload: bool = True  # True 表示每次 Session 醒来实时读取磁盘文件，无需重启
    system: str = "system.md"
    wake_observation: str = "context/wake_observation.md"
    state_psyche: str = "state/psyche_block.md"
    wake_active: str = "harness/wake_active.md"
    wake_resting: str = "harness/wake_resting.md"
    wake_sleeping: str = "harness/wake_sleeping.md"
    midterm_empty: str = "context/midterm_empty.md"
    soft_limit_hint: str = "harness/soft_limit_hint.md"
    no_tool_reminder: str = "harness/no_tool_reminder.md"
    skim_subagent: str = "subagents/skim_chat.md"
    memory_consolidate: str = "subagents/memory_extract.md"
    memory_dedup: str = "subagents/memory_dedup.md"
    sleep_consolidate: str = "subagents/sleep_consolidate.md"
    tool_overrides: str = "tools/overrides.toml"

    def get_path(self, key: str) -> str:
        val = getattr(self, key, "")
        return str(val) if val else ""


@dataclass(slots=True)
class WebUIConfig:
    """内置只读状态观测 WebUI 配置（默认仅监听本机回环，推荐 SSH 隧道拉回本地访问）。"""

    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 3090


@dataclass(slots=True)
class KatBotConfig:
    """KatBot 顶层配置聚合对象。"""

    data_dir: Path = field(default_factory=lambda: Path("data"))
    skills_dir: Path = field(default_factory=lambda: Path("skills"))
    configs_dir: Path = field(default_factory=lambda: Path("configs"))
    config_pack: str = ""  # 可选激活配置包名（如 "Default" / "EcoSaver"）
    log_level: str = "INFO"
    bot: BotIdentityConfig = field(default_factory=BotIdentityConfig)
    prompts: PromptsConfig = field(default_factory=PromptsConfig)
    transport: TransportConfig = field(default_factory=TransportConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    rhythm: RhythmConfig = field(default_factory=RhythmConfig)
    energy: EnergyConfig = field(default_factory=EnergyConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    homeostasis: HomeostasisConfig = field(default_factory=HomeostasisConfig)
    profiles: ProfilesConfig = field(default_factory=ProfilesConfig)
    horizon: HorizonConfig = field(default_factory=HorizonConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    thinking: ThinkingConfig = field(default_factory=ThinkingConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    webui: WebUIConfig = field(default_factory=WebUIConfig)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "katbot.db"

    @property
    def runtime_config_path(self) -> Path:
        return self.data_dir / "runtime_config.toml"


def _merge_dataclass(instance: Any, data: dict[str, Any] | None) -> Any:
    """将字典中的已知字段安全合并到 dataclass 实例中。"""
    if not data:
        return instance
    for key, value in data.items():
        if hasattr(instance, key):
            setattr(instance, key, value)
    return instance


def _build_llm_source(data: dict[str, Any] | None) -> LLMSourceConfig:
    src = LLMSourceConfig()
    _merge_dataclass(src, data)
    return src


def _build_model_pricing(data: dict[str, Any] | None) -> ModelPricingConfig:
    p = ModelPricingConfig()
    if not data:
        return p
    if "currency" in data and data["currency"] is not None:
        p.currency = str(data["currency"]).strip().upper() or "USD"
    for field_name in ("input_per_1m", "cached_input_per_1m", "output_per_1m"):
        if field_name in data and data[field_name] is not None:
            setattr(p, field_name, float(data[field_name]))
    # 兼容简写别名 input / cached_input / cached / output
    if p.input_per_1m is None and data.get("input") is not None:
        p.input_per_1m = float(data["input"])
    if p.cached_input_per_1m is None:
        if data.get("cached_input") is not None:
            p.cached_input_per_1m = float(data["cached_input"])
        elif data.get("cached") is not None:
            p.cached_input_per_1m = float(data["cached"])
    if p.output_per_1m is None and data.get("output") is not None:
        p.output_per_1m = float(data["output"])
    return p


def _build_llm_route(data: dict[str, Any] | None) -> LLMRouteConfig:
    route = LLMRouteConfig()
    _merge_dataclass(route, data)
    return route


def _build_embedding_route(data: dict[str, Any] | None) -> EmbeddingRouteConfig:
    emb = EmbeddingRouteConfig()
    _merge_dataclass(emb, data)
    # 若用户在 [llm.embedding] 中填写了 model 且未显式写 enabled = false，默认自动启用
    if data and "enabled" not in data and emb.model:
        emb.enabled = True
    return emb


def load_config(path: str | Path | None = None) -> KatBotConfig:
    """从 TOML 文件加载配置；若路径为空或文件不存在则返回默认配置。"""
    cfg = KatBotConfig()
    if path is None:
        return cfg

    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with config_path.open("rb") as f:
        raw = tomllib.load(f)

    if "data_dir" in raw:
        cfg.data_dir = Path(raw["data_dir"])
    if "skills_dir" in raw:
        cfg.skills_dir = Path(raw["skills_dir"])
    if "configs_dir" in raw:
        cfg.configs_dir = Path(raw["configs_dir"])
    if "config_pack" in raw and raw["config_pack"] is not None:
        cfg.config_pack = str(raw["config_pack"]).strip()
    if "log_level" in raw:
        cfg.log_level = str(raw["log_level"])

    _merge_dataclass(cfg.bot, raw.get("bot"))
    prompts_raw = dict(raw.get("prompts") or {})
    if "base_dir" in prompts_raw:
        prompts_raw["base_dir"] = Path(prompts_raw["base_dir"])
    _merge_dataclass(cfg.prompts, prompts_raw)
    _merge_dataclass(cfg.transport, raw.get("transport"))
    _merge_dataclass(cfg.rhythm, raw.get("rhythm"))
    _merge_dataclass(cfg.energy, raw.get("energy"))
    _merge_dataclass(cfg.calibration, raw.get("calibration"))
    _merge_dataclass(cfg.homeostasis, raw.get("homeostasis"))
    _merge_dataclass(cfg.profiles, raw.get("profiles"))
    _merge_dataclass(cfg.horizon, raw.get("horizon"))
    _merge_dataclass(cfg.session, raw.get("session"))
    _merge_dataclass(cfg.thinking, raw.get("thinking"))
    _merge_dataclass(cfg.memory, raw.get("memory"))
    _merge_dataclass(cfg.webui, raw.get("webui"))

    llm_raw = raw.get("llm") or {}
    if "provider" in llm_raw:
        cfg.llm.provider = str(llm_raw["provider"])
    if "models_file" in llm_raw:
        cfg.llm.models_file = str(llm_raw["models_file"])

    # 1. 优先从独立的 models.toml（默认与 config.toml 同目录，已加入 .gitignore）加载模型供应商及密钥
    if cfg.llm.models_file:
        models_path = Path(cfg.llm.models_file)
        if not models_path.is_absolute():
            models_path = config_path.parent / models_path
        if models_path.is_file():
            with models_path.open("rb") as mf:
                models_raw = tomllib.load(mf)
            # 同时兼容顶层 [sources.<name>] 与 [llm.sources.<name>] 两种写法
            ext_sources = models_raw.get("sources") or (models_raw.get("llm") or {}).get("sources") or {}
            if isinstance(ext_sources, dict):
                for name, src_data in ext_sources.items():
                    if isinstance(src_data, dict):
                        cfg.llm.sources[str(name)] = _build_llm_source(src_data)
            # 加载模型定价表（兼容顶层 [pricing."<model>"] 与 [llm.pricing."<model>"]）
            ext_pricing = models_raw.get("pricing") or (models_raw.get("llm") or {}).get("pricing") or {}
            if isinstance(ext_pricing, dict):
                for mname, pdata in ext_pricing.items():
                    if isinstance(pdata, dict):
                        mp = _build_model_pricing(pdata)
                        if mp.is_configured:
                            cfg.llm.pricing[str(mname)] = mp

    # 2. 再合并主配置文件内联的 [llm.sources.<name>] 与 [llm.pricing."<model>"]（若存在则覆盖同名项）
    sources_raw = llm_raw.get("sources") or {}
    if isinstance(sources_raw, dict):
        for name, src_data in sources_raw.items():
            if isinstance(src_data, dict):
                cfg.llm.sources[str(name)] = _build_llm_source(src_data)
    pricing_raw = llm_raw.get("pricing") or raw.get("pricing") or {}
    if isinstance(pricing_raw, dict):
        for mname, pdata in pricing_raw.items():
            if isinstance(pdata, dict):
                mp = _build_model_pricing(pdata)
                if mp.is_configured:
                    cfg.llm.pricing[str(mname)] = mp
    cfg.llm.main = _build_llm_route(llm_raw.get("main"))
    if "skim" in llm_raw:
        cfg.llm.skim = _build_llm_route(llm_raw.get("skim"))
    if "memory" in llm_raw:
        cfg.llm.memory = _build_llm_route(llm_raw.get("memory"))
    if "embedding" in llm_raw:
        cfg.llm.embedding = _build_embedding_route(llm_raw.get("embedding"))

    # 允许通过环境变量覆盖敏感 Token
    if not cfg.transport.access_token:
        cfg.transport.access_token = os.environ.get("KATBOT_ONEBOT_TOKEN", "")

    # 3. 若配置了 config_pack，则叠加 configs/<pack>/pack.toml（非密钥可分享层）
    if cfg.config_pack:
        try:
            from .config_packs import ConfigPackManager

            mgr = ConfigPackManager(cfg)
            if cfg.config_pack in mgr.list_pack_names():
                mgr.apply_pack(cfg.config_pack, persist=False)
        except Exception:
            pass

    # 4. 若存在 WebUI / CLI 保存的运行期覆写文件 <data_dir>/runtime_config.toml，最后叠加（零密钥）
    rt_path = cfg.runtime_config_path
    if rt_path.is_file():
        try:
            from .config_packs import apply_sanitized_payload_to_config

            with rt_path.open("rb") as rf:
                rt_raw = tomllib.load(rf)
            if isinstance(rt_raw, dict):
                apply_sanitized_payload_to_config(cfg, rt_raw)
        except Exception:
            pass

    return cfg
