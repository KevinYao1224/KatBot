# KatBot 架构设计文档（v0.16.4）

> **项目定位**：一个独立、轻量、拟人化、非工具向的实验性 QQ 机器人运行时（Standalone Cognitive Bot Runtime）。  
> **核心理念**：以“坦荡知道自己由 LLM 驱动的普通群友机器人”为定位，不采用“来一条消息就回一条”的被动客服管线，而是通过**异步双平面解耦**、**第一性原理预算与节律规划**、**三层有限视野**与**昼夜双轨主观记忆**驱动有界生命周期的 Agent Session。  
> **快速交接与红线**：请见根目录 [`AGENTS.md`](../AGENTS.md)；五层提示词包规范见 [`prompts/README.md`](../prompts/README.md)。

---

## 1. 设计目标与反目标

### 1.1 设计目标
1. **去工具化与强拟人**：既不承担客服/助手职责，也不做迎合式情感陪伴；表现得像一个活在 QQ 群和私聊里的普通群友——有作息节律、会潜水、会连发短句、会串群吃瓜、会忘事、会突然想起旧梗。
2. **预算可控下的多步判断**：普通消息静默入库；被唤醒后，模型可以依据上一步及更早的原始工具结果继续决策，也可以立即退场，不为利用缓存额外调用模型。
3. **有限视界与真实记忆边界**：近景原文 → 中景模糊速览 → 远景“翻不到”，且严守**所见即所记（Observed-Only）**，未看过的刷屏消息绝不进入长期记忆。
4. **轻量与零重型依赖**：纯 Python `asyncio` + 单文件 SQLite WAL（仅依赖 `httpx` 与 `websockets`），常驻内存约 `16–40 MB`，适合 3–4 GiB 轻量云主机。
5. **通讯解耦与可观测**：直连 LuckyLilliaBot（OneBot v11 反向 WebSocket），内建离线 CLI 仿真器（`--sim`）与纯标准库四台 WebUI。

### 1.2 明确的反目标（Non-Goals）
- 不做大而全的多平台聚合框架或重型插件生态（扩展集中在 `prompts/` 五层包、轻量 `skills/*.md` 与源码级 `Capability`）。
- 不引入 Milvus / Neo4j / Redis / 本地大尺寸 Embedding 模型。
- 不追求全知全能的历史搜索机，也不引入复杂的群间/私聊人格隔离分支。

---

## 2. 总体架构：双平面异步解耦（Plane 1 // Plane 2）

KatBot 严格以异步事件总线为界，划分为 **Plane 1（世界底座与能力层）** 和 **Plane 2（调度与认知会话层）**：

```mermaid
flowchart TB
    subgraph P1["Plane 1：底座与能力层（常驻异步 I/O，永不阻塞于大脑推理）"]
        Transport["Transport & QQ Faces (OneBot v11 WS / Mock)"]
        Outbox["PacedOutbox (同群错峰 · 跨群并发异步出站)"]
        LLM["LLM Gateway & Thinking Router (main / skim / memory / embedding)"]
        Store["SQLite WAL Store (消息流 / 游标 / 记忆 / 档案 / 账本 / 审计)"]
        BotState["BotState 统一状态门面 (交接 / 中期池 / 长期记忆 / 人物 / 节律规划 / 控制台)"]
        Prompts["PromptManager & SubagentRegistry (五层提示词包 + 4 子代理)"]
        Skills["SkillManager & Capabilities (按需 Skill + 源码扩展)"]
        Broker["ToolBroker (12 核心工具 + 动态工具挂载与护栏)"]
        WebUI["四台 WebUI (监控 / 配置 / 提示词工坊 / 调试台)"]
    end

    Bus(("AsyncEventBus\nWakeSignal / NewMessageEvent\nSessionClosedEvent / PendingNotice"))

    subgraph P2["Plane 2：调度与认知会话层（单意识锁内运行）"]
        Planner["RhythmState & RhythmPlanner (ACTIVE / RESTING / SLEEPING + 预算排期)"]
        Policy["SessionPolicy (8 唤醒源 × 3 节律唯一策略源)"]
        Sched["CognitiveScheduler (单意识锁 / @门控 / PendingNotice / 夜间整理调度)"]
        Ctx["WakeContextBuilder (多群批预览 + 在场人物 + 混合 RAG + 交接尾巴)"]
        Sess["AgentSessionRunner (追加工具历史 / 按量压缩 / 并发只读工具 / 软硬退场)"]
    end

    Transport -->|"1. 毫秒级落盘"| Store
    Transport -->|"2. 轻量信号"| Bus
    BotState -->|"计划到点 / 主动话题"| Bus
    Bus -->|"异步唤醒"| Sched
    Sched <--> Planner
    Sched --> Policy
    Sched -->|"单意识锁内启动"| Sess
    Sess --> Ctx
    Ctx --> Prompts
    Ctx --> BotState
    Sess <-->|"一切读写发查经 Tool"| Broker
    Broker --> Outbox
    Outbox --> Transport
    Broker --> Store
    Broker --> BotState
    Broker --> Skills
    Sess <-->|"推理 / 场景思考档位"| LLM
    Sess -.->|"SessionClosedEvent (ObservedSpan)"| Bus
    Bus -.->|"入队睡眠整理 / 熟络度演进"| BotState
    WebUI <--> BotState
    WebUI <--> Prompts
```

### 双平面异步契约
| 交互方向 | 通道 | 特性与约束 |
| :--- | :--- | :--- |
| **Plane 1 → Plane 2** | `AsyncEventBus`（`WakeSignal` / `NewMessageEvent`） | **Fire-and-Forget**。收包繁忙时有界排队，落盘 SQLite 后立刻投递轻量事件，绝不阻塞于 LLM 推理。 |
| **Plane 2 → Plane 1** | `ToolBroker.execute(name, args, ctx)` | Session 层不直接耦合 OneBot 或 SQLite 细节；发信批量包交由 `PacedOutbox` 异步发射，立刻释放单意识锁。 |
| **Plane 2 → Plane 1（退场）** | `SessionClosedEvent` | 同步写入轻量交接与中期笔记（`notes`），记录本轮 `ObservedSpan` 进睡眠整理队列并做 0-Token 熟络度演进；重型长期记忆巩固延后至夜间 `SLEEPING` 统一执行。 |

---

## 3. 核心机制详细设计

### 3.1 第一性原理预算与滚动节律规划（`state/planner.py`, `state/energy.py`, `runtime/rhythm.py`）

机器人具备三个自然节律状态（`ACTIVE` / `RESTING` / `SLEEPING`），由 **`VariantCostEstimator` + `RhythmPlanner`** 驱动而非固定轮询或旧版虚拟电量：

```mermaid
stateDiagram-v2
    [*] --> RESTING
    SLEEPING --> RESTING : 到达白天基线时段
    SLEEPING --> ACTIVE : 管理员 / 特殊强唤醒
    RESTING --> ACTIVE : ACTIVE_ARMED 蓄势点火 / 自主 enter_active / 调试强切
    ACTIVE --> RESTING : 波次额度耗尽 / 冷场退出 / 主动退回休息
    RESTING --> SLEEPING : 进入深夜静默窗口（每日至多触发 1 次 sleep_consolidate）
```

1. **两层变体单耗估算（`VariantCostEstimator`）**：
   - 静态层：实时测算当前激活提示词包与工具 Schema 的底盘 Token；
   - 动态层：针对 5 类标准变体（`rest_peek`、`rest_light`、`direct_call`、`active_turn`、`sleep_consolidate`）做在线 Winsorize EMA 自校准，结果可通过 `[calibration].variants_json` 随配置包共享，实现同模型新实例免磨合冷启动。
2. **星期/时段加权日预算与自然月硬护栏**：
   - 按本地自然月总预算与剩余天数动态计算今日可用额度（支持周末权重如 `1.5x` 与昼夜分时段活跃密度权重），安静日结余 100% 滚入剩余月池；
   - 月度硬限额按已入账等效 Token 严格执行，触顶后**不豁免管理员**，阻止新付费调用。
3. **会话后滚动规划（`RhythmPlanner`）**：
   - 将 **活跃波次（`ActiveBoutEnvelope`）** 与单轮 **Session Turn** 解耦；
   - 支持 `ACTIVE_ARMED` 0-Token 蓄势点火（有新聊天才真正消耗波次）、冷场假启动保护以及 `RESTING` 轻巡检通过 `enter_active` 提前兑换波次；
   - 配合死区心情控制器（`MoodTracker`）、群/用户预期性价比（`ROIStateManager`）、0-Token 泊松主动挑话题（`ProactiveTopicManager`）与热投喂（`token_feeds`）。

---

### 3.2 统一会话策略、多群批唤醒与有界追加历史（`runtime/policy.py`, `context.py`, `session.py`）

1. **单一事实来源 `SessionPolicy`**：
   - 收口全部 8 种 `WakeReason`（`HEARTBEAT` / `AT_BOT` / `ADMIN_MESSAGE` / `SPECIAL_PRIVATE` / `PLAN_DUE` / `PROACTIVE_TOPIC` / `ACTIVE_CYCLE` / `CUSTOM_HOOK`）× 3 种节律的视野规模、单发/批量发信配额、最大步数/时长/Token 软硬帽以及两段式唤醒引导语。
   - `ACTIVE` 正常收尾省略 `next_mode` 时默认维持 `active`；单意识锁内运行期间的高优新事件写入 `PendingNotice` 并可打断 `listen_chat` 等待。
2. **多群并发批唤醒（`WakeContextBuilder`）**：
   - 最多并行展开 3 个高优未读会话（单群 10 条/900 字、总字数 1,600 硬帽），每条消息附 `[m1]..[mN]` 局部精确引用句柄与该群最近一次互动锚点；未展开红点附末尾 1–2 句扫视摘要；
   - 底部合并注入统一在场人物印象档案、0-Embedding 在场人物标签记忆直查（与中期池去重）、以及高阈值混合 RAG 预浮现（`touch=False`、短超时降级）。
3. **Session 内追加历史，与跨 Session 交接分离**：
   - 系统提示和醒来快照保持稳定；后续模型回复、工具调用与对应结果按序追加。`rolling_compact_enabled` 开启时，超出 `compact_context_max_chars` 才压缩更早的历史，保留最近的完整交互，不额外调用摘要模型。该阈值按消息字符计，不是月度等效 Token 硬限。`memo` 是可选提示，不替代工具返回的证据；
   - 单步内多个只读工具（含 `read_chat(chat_ids=[...])`）经 `asyncio.gather` 真并发执行；
   - `listen_chat` 保持双轨硬限次（群聊 1 次 / 私聊 3 次）防退化为逐条轮询；
   - 思考期过时检查默认阈值 `35` 条（可设为 `0` 关闭，带 `reply_to` 引用豁免）。

---

### 3.3 视野分辨率、出站队列与双向 QQ 表情（`tools/builtin_chat.py`, `transport/`）

| 视野层级 | 判定边界（默认可配） | 工具行为 |
| :--- | :--- | :--- |
| **近景层（Near）** | 进群默认最新 `8` 条；原文回溯基础上限 `100` 条、`4` 小时 | 原文、相对时间和本轮引用句柄 |
| **中景层（Mid）** | 超出近景，但仍在中景基础上限 `800` 条、`5` 天内 | 通过 `skim_chat` 返回模糊印象 |
| **远景界（Far）** | 超过有效中景条数或时间上限（近、中景均可按实际未读动态放宽） | 硬截断返回“翻不到/想不起来” |

- **路由安全与 `PacedOutbox`**：发信必须可唯一定位会话（群与好友同号须带前缀）；`send_message` 支持单发、批量包与 `and_close=true`；批量包提交至 Plane 1 `PacedOutbox` 按拟人节拍同群错峰、跨群并发发射，真实送达后才落盘并记录互动锚点，默认关闭刷屏截断且绝不腰斩已开始的连发气泡。
- **双向 QQ 表情（`transport/qq_faces.py`）**：覆盖 240+ QQ 系统小黄脸静态表与同义词，入站 0 成本解析小黄脸/`mface`/引用/合并转发（懒拉取缓存），出站自动将 `[表情:名称]` 转回 OneBot `face` 消息段。

---

### 3.4 昼夜双轨主观记忆与人物档案（`state/short_term.py`, `plans.py`, `long_term.py`, `people.py`）

1. **四层记忆闭环**：
   - **短期交接（`HandoffState`）**：上一世简短备忘 + 最后聚焦会话的 5–10 句真实原文尾巴（`verbatim_tail`）。
   - **优先级衰减中期记忆池（`plans` / `notes`）**：默认 8 条 / 320 字，`low/mid/high` 三档半衰期衰减，保护未到点定时提醒，支持 `boost` 续火、`replace` 去重及双条件自动晋升长期记忆；集成在 `close_session` 与 `send_message(..., and_close=true)` 的 `notes` 参数中实现 0 额外步数维护。
   - **白天主观人物印象（`notes.people`）+ 客观熟络度演进**：主模型白天可用自身人格直接微调人物印象与好感，`陌生→眼熟→熟络` 由程序按互动记录 0-Token 自动演进；同时记录 `ObservedSpan` 至 `sleep_consolidation_queue`。
   - **长期记忆库（`memories`）+ 夜间全局整理（`sleep_consolidate`）**：统一池（`user` / `group` / `self`），CJK unigram+bigram FTS5 + `float32 BLOB` 余弦相似度 RRF 融合 + 艾宾浩斯遗忘强化；多人物标签（`memory_person_tags`）锚定底层 `user_id` 改名零滞后同步；夜间进入 `SLEEPING` 后每日至多执行 1 次全局单阶段睡眠整理（亦可由 WebUI 调试台或 `katbot memory consolidate` 手动触发）。
2. **人物命名与 `@`/私聊对称门控（`PeopleStateManager`）**：
   - 首次见到某 QQ 号时 0-Token 优先以 QQ 昵称分配全局唯一 `canonical_name`（撞名附初识群简称或“私聊”），支持 `rename_person` 改外号；
   - 全身份层级「私聊 == 群内 `@`」对称；开发者与特殊私聊 100% 豁免，普通群友基础响应率 `0.70`（上限 `0.95`），叠加熟络度三档倍率（`0.85x / 1.00x / 1.15x`）、频率负反馈、好感指数与 ROI 因子；冷却按会话独立且不拦截运行中 Session 的 `PendingNotice`。

---

### 3.5 五层提示词包、子代理与场景思考档位（`prompts/`, `subagents/`, `llm/thinking.py`）

- **五层正交结构**：`persona/`（性格与口吻）· `harness/`（运行时机制与醒来指引）· `tools/overrides.toml`（工具与参数文案无侵入覆写）· `state/`（身心状态块）· `context/`（动态观察装配）+ `subagents/`（`skim_chat`、`sleep_consolidate`、`memory_extract`、`memory_dedup`）。
- 支持 `pack.toml` 多级 `extends`、`{other.md}` / `{Basic/...}` 显式跨包引用、`{{#if}}` 条件块、循环检测、热重载与缺文件内置兜底。
- **场景思考档位（`katbot/llm/thinking.py`）**：统一按场景配置 `off/minimal/low/medium/high`（主对话基准 `low`，`active` / `multi_chat` / `sleep_consolidate` 自动升 `medium`，`skim` / `memory_consolidate` 默认 `off`），按模型族映射 `thinking_budget` 或 `reasoning_effort`；模型路由 `enable_thinking=false` 为硬总闸。

---

### 3.6 工具系统、Skill 与内置四台 WebUI（`tools/`, `skills/`, `webui/`）

- **工具与 Skill**：12 个常驻核心工具（`read_chat`、`glance_keyword`、`send_message`、`react_or_poke`、`listen_chat`、`close_session`、`load_skill`、`memory`、`note_impression`、`check_person`、`update_person_impression`、`rename_person`），配合 `skills/*.md` 渐进式披露按需解锁专属工具（如 `casual_games` → `roll_or_pick`）以及 `Capability` 源码扩展。
- **内置四台 WebUI（`127.0.0.1:3090`，零第三方框架，内置同源 + `X-KatBot-CSRF` 校验）**：
  1. **监控台**：总览与预算排期推演、24h/7d 用量与思考归因分析、长期记忆浏览与同源 RAG 检索（单条作废/硬删、`POST /api/memories/purge_person`、`POST /api/memories/purge_all`）、用户画像与 `@` 门控拆解、会话与游标、实时 CoT/Tool 轨迹；
  2. **配置台**：热改配置并持久化至 `<data_dir>/runtime_config.toml`、脱敏配置包管理、v3 状态包导出与原子恢复；
  3. **提示词工坊（`prompt_routes.py`）**：五层文件树在线编辑、引用 DAG 与变量透视、Tools/Skills 编辑、Subagents 管理、只读全量场景模拟器与双包 Unified Diff；
  4. **调试台（`console_routes.py`）**：统一经 `DeveloperConsoleManager` 干预心情/月额度/节律/活跃波次/睡眠整理/单条记忆与人物档案/分项批量清空全部 RAG 长期记忆与人物档案、发送可撤销 `Console Message` 并记录 `console_events` 审计日志。

---

## 4. 数据存储设计（SQLite WAL 单文件）

单文件 `data/katbot.db` 承载全部持久态，启动时自动执行向前列/索引迁移：

| 表名 | 用途 | 关键字段 |
| :--- | :--- | :--- |
| `chats` | 会话元信息与互动锚点 | `chat_id (PK)`, `chat_type`, `name`, `last_active_at`, `status (active/left)`, `last_interaction_summary`, `last_interaction_at` |
| `messages` | 全量 Append-Only 原始消息流 | `seq (PK AUTOINCREMENT)`, `chat_id`, `platform_msg_id`, `sender_id`, `sender_name`, `is_self`, `content`, `reply_to_seq`, `is_at_bot`, `created_at`, `meta_json` |
| `chat_cursors` | 各会话未读红点游标 | `chat_id (PK)`, `last_read_seq`, `updated_at` |
| `memories` | 长期记忆条目（含向量） | `id (PK)`, `scope_type`, `scope_id`, `category`, `content`, `keywords`, `search_tokens`, `embedding (BLOB float32)`, `importance`, `confidence`, `access_count`, `created_at`, `last_accessed_at`, `expires_at`, `status` |
| `memories_fts` | FTS5 虚拟全文索引表 | `search_tokens`（经触发器与 `memories` 同步，支持 CJK unigram+bigram） |
| `memory_person_tags` | 长期记忆多人物锚定表 | `(memory_id, user_id)` 复合主键，改名零滞后同步 |
| `skim_cache` | Skim Subagent 速览缓存 | `chat_id`, `start_seq`, `end_seq`, `impression`, `created_at` |
| `plans` | 中期记忆笔记板与定时提醒 | `id (PK)`, `content`, `due_at`, `chat_id`, `status`, `base_priority`, `priority_tier`, `last_boosted_at`, `boost_count`, `promoted_to_ltm`, `person_ids_json`, `created_at` |
| `user_profiles` | 群成员个人印象档案 | `user_id (PK)`, `canonical_name (UNIQUE)`, `last_nickname`, `aliases_json`, `impression`, `familiarity`, `affinity`, `at_attempt_ts_json`, `at_success_ts_json`, `last_interaction_summary`, `first_seen_chat_id`, `first_seen_chat_name`, `updated_at` |
| `runtime_state` | 运行态 KV 持久化 | `key (PK)`, `value_json`, `updated_at`（存 `handoff`、`last_wake`、`mood`、`cost_variants`、`rhythm_planner`、`proactive_state`、`sleep_consolidation_queue`、`sleep_consolidation_state` 等） |
| `token_usage` | 细粒度 LLM 用量与思考归因账本 | `ts`, `day_key`, `role`, `model`, `prompt_tokens`, `cached_tokens`, `completion_tokens`, `reasoning_tokens`, `effective_tokens`, `session_id`, `wake_reason`, `step_index`, `thinking_enabled`, `thinking_level`, `thinking_scene`, `compact_chars` |
| `token_feeds` | 开发者热投喂记录 | `id`, `day_key`, `amount`, `mood_bonus`, `note`, `source`, `consumed_at`, `created_at` |
| `roi_stats` | 群/用户预期性价比统计 | `entity_key (PK)`, `eff_n`, `pos_weight`, `neg_weight`, `ema_mood_delta`, `ema_cost`, `last_seen_at`, `updated_at` |
| `console_events` | 开发者调试台审计与消息队列表 | `id (PK)`, `action`, `changes_json`, `console_message`, `notify_ai`, `source`, `created_at`, `consumed_at` |

---

## 5. 目录结构

```text
KatBot/
├── pyproject.toml              # 项目元信息与最小依赖（httpx / websockets）
├── config.example.toml         # 行为、预算、思考与记忆配置模板
├── models.example.toml         # 独立供应商密钥与定价模板（真实文件入 .gitignore）
├── AGENTS.md                   # 开发者与 AI Agent 交接总览与不可违背红线
├── README.md                   # 项目简介、快速上手与常用 CLI 命令
├── docs/
│   └── ARCHITECTURE.md         # 架构设计说明
├── prompts/                    # 五层正交提示词包（Basic 基础包 + 扩展包）
│   ├── README.md
│   ├── Basic/                  # persona / harness / tools / state / context / subagents
│   └── SleepyCat/              # 示例人格扩展包
├── skills/                     # Markdown 声明式按需 Skill（含 casual_games.md）
├── katbot/
│   ├── __init__.py             # 版本号定义
│   ├── config.py               # TOML 配置模型、预算校验与热覆写加载
│   ├── config_packs.py         # 零密钥脱敏配置包继承、导入导出与校准先验
│   ├── bus.py                  # Plane 1 // Plane 2 异步事件总线
│   ├── app.py                  # 顶层装配器（组装双平面、WebUI 与启停）
│   ├── main.py                 # CLI 启动与子命令入口（feed/state/config/console/memory）
│   ├── cli_sim.py              # 本地交互式 CLI 仿真器（--sim / --real-llm）
│   ├── store/                  # SQLite WAL 存储（db.py）与核心领域模型（models.py）
│   ├── transport/              # OneBot v11 WS、PacedOutbox、双向 QQ 表情、MockTransport
│   ├── llm/                    # OpenAI-Compatible 客户端、场景思考路由（thinking.py）、MockLLM
│   ├── state/                  # BotState 统一状态域（planner/energy/psyche/short_term/plans/
│   │                           #   long_term/people/proactive/roi/console/tools/cli）
│   ├── prompts/                # 五层包加载器（manager.py）、目录元数据（catalog.py）、场景预览（preview.py）
│   ├── subagents/              # SubagentRegistry 统一注册与提示词绑定
│   ├── skills/                 # 渐进式披露 Skill 管理器
│   ├── tools/                  # ToolBroker 与 12 核心内置工具（builtin_chat / builtin_memory）
│   ├── capabilities/           # 源码级极简 Capability 扩展基类与示例（fun_dice.py）
│   ├── runtime/                # SessionPolicy、Rhythm、Scheduler、WakeContextBuilder、SessionRunner
│   └── webui/                  # 纯 asyncio 四台 WebUI（server / console_routes / prompt_routes / dashboard.html）
└── tests/                      # 按领域拆分的离线回归
```
