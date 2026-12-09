# KatBot 架构设计文档 (`v1.0.0`)

> **项目定位**：一个独立、轻量、拟人化、非工具向的实验性 QQ 机器人运行时（Standalone Cognitive Bot Runtime）。  
> **核心理念**：以“坦荡知道自己由 LLM 驱动的普通群友机器人”为定位，不围绕“来一条消息就回一条”的被动客服管线运行，而是模拟真人周期性刷手机、按注意力选会话、渐进翻阅聊天记录、进入连续聊天或直接潜水的**节律驱动 Agent Session 架构**。  
> **快速交接总览**：项目意图、核心硬限制与后续迭代计划请见根目录 [`AGENTS.md`](../AGENTS.md)。

---

## 1. 设计目标与反目标

### 1.1 设计目标
1. **去工具化与强拟人**：既不承担助手职责，也不承担迎合式情感陪伴；表现得像一个活在 QQ 群和私聊里的普通群友——有作息节律、会潜水、会连发短句、会串群吃瓜、会忘事、会突然想起旧梗。
2. **低成本下的高思考上限**：通过消息蓄水池与节律唤醒大幅减少无效 LLM 调用，将算力和 Token 预算集中用于**少数高密度的深度思考回合**（长上下文理解 + 思维链 CoT + 多步 Tool Calling + 跨会话决策）。
3. **有限视界与真实记忆边界**：模拟人类视野与记忆的自然衰减（近景原文 → 中景模糊速览 → 远景翻不到/遗忘），防止高频群聊冲垮注意力。
4. **轻量与源码级可扩展**：纯 Python `asyncio` + 单文件 SQLite（WAL），零外部重型中间件；不引入复杂插件规范与社区脚手架，通过极简代码抽象（`Capability` / `Tool` / `Skill`）实现快速实验与扩展。
5. **与通讯层彻底解耦**：主协议直连 LuckyLilliaBot（OneBot v11 反向 WebSocket），同时内建 CLI 本地仿真器，支持零 QQ 风控的离线调试。

### 1.2 明确的反目标（Non-Goals）
- 不做大而全的多平台 Bot 聚合框架（不与 AstrBot / NoneBot2 竞争平台生态）。
- 不依赖重型独立向量库/图数据库（如 Milvus / Neo4j），确保在 3–4 GB 内存的轻量云主机上常驻内存 < 100 MB。
- 不追求“全知全能的聊天记录检索机”——机器人**没看过的消息不进入长期记忆**，太久远的原文**刻意限制为翻不到**。

---

## 2. 总体架构：双平面异步解耦（Plane 1 // Plane 2）

KatBot 严格以异步事件总线为界，划分为 **Plane 1（世界底座与能力层）** 和 **Plane 2（调度与认知会话层）**：

```mermaid
flowchart TB
    subgraph P1["Plane 1：底座与能力层（常驻异步 I/O，永不阻塞于大脑推理）"]
        Transport["Transport\nOneBot v11 反向 WS / MockTransport"]
        LLM["LLM Gateway\n多模型路由 (main / skim / memory)"]
        MsgStore["Message & Inbox Store\nSQLite 全量消息流 + 游标 + 速览缓存"]
        MemSys["Memory System\n短期交接 + 长期记忆(FTS5) + 计划 + 随机联想"]
        SkillSys["Skill System\n渐进式披露 (索引 → 按需加载)"]
        Caps["Capabilities\n源码级小型扩展能力"]
        Broker["Tool Registry & Broker\n统一工具抽象、动态挂载与护栏"]
    end

    Bus(("Async Event Bus\nWakeSignal / ChatMessageEvent\nSessionClosedEvent / PendingNotice"))

    subgraph P2["Plane 2：调度与认知会话层（单意识周期调度）"]
        Rhythm["Rhythm Engine\nACTIVE / RESTING / SLEEPING 状态机"]
        Sched["Scheduler\n心跳 + @ / 管理员 / 计划 / Hook 唤醒源"]
        Ctx["Wake Context Builder\n人设 + 交接备忘 + 最后5-10句原文 + 联想 + 红点"]
        Sess["Agent Session Runner\n单一 Think-Act 循环 + listen_chat 连聊 + 软/硬退出"]
    end

    Transport -->|"1. 原始消息毫秒级入库"| MsgStore
    Transport -->|"2. 投递轻量信号"| Bus
    MemSys -->|"计划到点触发"| Bus
    Bus -->|"异步唤醒"| Sched
    Sched <--> Rhythm
    Sched -->|"单意识锁内启动"| Sess
    Sess --> Ctx
    Sess <-->|"一切读写发查统一经 Tool"| Broker
    Broker --> Transport
    Broker --> MsgStore
    Broker --> MemSys
    Broker --> SkillSys
    Broker --> Caps
    Sess <-->|"推理 / CoT"| LLM
    Sess -.->|"SessionClosedEvent\n仅携带本轮实际观察区间"| Bus
    Bus -.->|"异步后台记忆巩固"| MemSys
```

### 双平面异步契约
| 交互方向 | 通道 | 特性与约束 |
| :--- | :--- | :--- |
| **Plane 1 → Plane 2** | `AsyncEventBus`（`WakeSignal` / `NewMessageEvent`） | **Fire-and-Forget**。通讯层把消息落盘 SQLite 后立刻投递轻量事件并返回，绝不等待大模型推理。 |
| **Plane 2 → Plane 1** | `ToolBroker.execute(name, args, session_ctx)` | Session 层**零直接依赖** OneBot/SQLite/Skill 实现细节；所有读、写、查、发动作全部经中间层注册为标准 Tool。 |
| **Plane 2 → Plane 1（退场）** | `SessionClosedEvent` | Session 结束时只同步写极轻的 Handoff 交接数据，立即释放单意识锁；重型记忆提取由 Plane 1 后台异步执行。 |

---

## 3. 核心机制详细设计

### 3.1 节律状态机与唤醒调度（`runtime/rhythm.py` & `runtime/scheduler.py`）

机器人具备三个自然节律状态，而非固定轮询定时器：

```mermaid
stateDiagram-v2
    [*] --> RESTING
    SLEEPING --> ACTIVE : 管理员私聊 / 强唤醒
    SLEEPING --> RESTING : 到达白天基线时段
    RESTING --> ACTIVE : 被 @ / 管理员私聊 / 醒来后主动发言 / 计划到点
    RESTING --> SLEEPING : 进入深夜时段且长时间无互动
    ACTIVE --> RESTING : 连续空闲超时 (如 2~5 分钟无新互动)
```

- **L0 零 Token 心跳**：
  - `ACTIVE`：每 `5–10` 秒（带随机抖动）执行一次纯代码巡检；仅当存在未读消息且通过自然防抖窗口（如最新消息已静默 `2–4` 秒）时才唤醒 Session。
  - `RESTING`：每 `2–10` 分钟（随机抖动）巡检一次。
  - `SLEEPING`：深夜低频巡检（如 `20–60` 分钟），默认仅响应管理员或明确配置的强唤醒。
- **单意识模型（Single Active Session）与旁路提醒**：
  - 全局同一时刻最多只存在 **1 个活跃 Agent Session**，避免并行意识往同一群发冲突回复。
  - 若 Session 运行期间收到新的高优先级触发器（如管理员私聊、另一群被 `@`），调度器不新建第二个 Session，而是：
    1. 将其写入 `PendingNotice` 队列，附加到当前 Session 下一轮 `tool_result` 末尾；
    2. 若当前 Session 正处于 `listen_chat` 挂起等待中，立即中断等待并将提醒交由当前 Session 自行决断（先收尾当前聊天还是立刻切群）。

---

### 3.2 Agent Session 生命周期与连续专注对话（`runtime/session.py`）

每次被唤醒创建一个独立生命周期的 `AgentSession`：

1. **Wake（醒来注入）**：
   - **System Prompt（高稳定性，最大化命中 Prefix KV Cache）**：角色人格、去工具化行为准则（不允许说“根据记忆库/已记录”、允许沉默潜水、发消息简短口语）。
   - **Initial User Observation（醒来脑内快照）**：
     - 唤醒原因与当前时间节律（如 `周三 15:10 · 常规心跳` 或 `在 [测试群] 被 [阿明] @ 了`）；
     - **上一世短期交接备忘**（`short_term_memo`，50–100 字宏观状态）；
     - **最后 5–10 句原文直接引用**（`recent_verbatim_tail`，自动从上一世最后聚焦会话提取，原汁原味保留语感、心情与对话主题）；
     - **计划栈**（`plans`，待办/未完意图）；
     - **随机联想**（`serendipity_sparks`，非紧急唤醒时由纯代码加权随机抽样 1–2 条旧记忆碎片，零额外 LLM 成本）；
     - **极简未读红点栏**（仅列会话名与未读数，不直接展开正文）；
     - **Skill 目录索引**（每个 Skill 仅一行名称与触发简介）。
2. **Think-Act 单一主循环**：
   - 模型输出文本/Reasoning 内容**仅作为内部思维链（CoT）记录，永不直接发往 QQ**；
   - 一切外部行为（读群、翻历史、速览、查记忆、发消息、贴表情、戳一戳、载入 Skill、等待回复、退场）全部通过 Tool Calling 完成。
3. **连续专注对话模式（`listen_chat` Tool）**：
   - 当机器人认为当前对话连续性重要时，不退出 Session，而是调用 `listen_chat(chat_id, max_wait_sec=30)`；
   - 工具内部异步等待该 `chat_id` 的新消息到达，收到首条后叠加 `2–4` 秒短防抖聚合连发短句，直接作为 `tool_result` 返回给**当前同一个 Session**；
   - 整个连续聊天过程保持同一上下文与 100% KV Cache 命中，直到模型主动调用 `close_session`、切去别的群、等待超时或触发程序退出护栏。
4. **两段式优雅退场（Soft Prompt → Hard Close）**：
   - 每个 Session 受三项预算约束：`max_duration`、`max_steps`、`max_messages_sent`。
   - 达到 **85% 预算** 时，向 `tool_result` 注入温和倦意提示，让机器人自然收尾并调用 `close_session`；
   - 达到 **100% 预算** 仍未退出时，运行时强制收尾并生成兜底交接状态。
5. **Close 交接与异步沉淀**：
   - 同步写入新的 `short_term_memo`、更新 `plans`、自动截取最后聚焦会话的最后 `5–10` 句原文存为下一世 `recent_verbatim_tail`；
   - 释放单意识锁，并根据 `next_wake_hint` 微调节律；
   - 异步发射 `SessionClosedEvent(observed_spans=...)`，供记忆系统在后台巩固长期记忆。

---

### 3.3 视野分辨率衰减模型与相对坐标工具（`tools/builtin_chat.py`）

机器人访问聊天消息时，底层为每个 Session 维护一份隐式 **视口指针（Viewport）**，彻底屏蔽数据库 `msg_id`，全部采用**相对坐标**与**时间锚点**：

| 分辨率层级 | 判定边界（默认可配） | 工具返回行为 |
| :--- | :--- | :--- |
| **近景层（Near）** | 进群默认返回最新 `8` 条（可配 `5–10`）；往上翻屏在最近 `60` 条且 `2` 小时内 | **高清原文直接引用**（保留完整语气、昵称、相对时间） |
| **中景层（Mid）** | 更早的积压未读，或 `60–400` 条 / `2 小时–3 天` 内的消息 | 调用独立轻量 **Skim Subagent** 生成 2–4 句口语化模糊印象（附 SQLite 区间缓存，不把几十条原文塞进主大脑） |
| **远景界（Far）** | 超过 `400` 条或 `3 天` 之前 | **硬截断**，直接返回拟人化提示：*“太往前了，划了半天翻不到，也想不起来具体说过啥了。”* |

核心消息视野工具：
- `open_chat(chat_id)`：进入会话，默认显示底部最新 `8` 条原文，并提示前面还积压多少条更早未读；同时将该会话未读红点清零（推进 `read_cursor`），并登记已观察区间。
- `scroll_up(chat_id, steps=1)`：将当前视口相对向上滑动 `steps` 屏（无需模型自己算条数或记 ID）；跨出近景层时提示改用速览，撞到远景界时直接返回“翻不到”。
- `skim_chat(chat_id, target="earlier_unread")`：驱动 **Skim Subagent** 速览积压未读或按相对时间锚点（如 `"30分钟前"`、`"2小时前"`、`"昨晚"`、`"昨天下午"`）查找某时刻附近对话的模糊印象；超过远景界直接返回“翻不到”。
- `glance_keyword(chat_id, keyword)`：仅在近/中景边界内粗略搜索最近提及，搜不到远古消息。

---

### 3.4 记忆系统与“所见即所记”原则（`memory/manager.py`）

1. **所见即所记（Observed-Only Memory）**：
   - 只有在本轮 Session 中被机器人**实际看过原文**（`open_chat` / `scroll_up` / `listen_chat`）或**速览过**（`skim_chat`）的消息区间（`ObservedSpan`），才会被送入后台异步记忆巩固。跳过没看的凌晨刷屏不会神奇地出现在机器人的记忆里。
2. **统一轻量记忆池（不做复杂私聊隔离）**：
   - `user:<uid>`：跨会话跟随某个人的印象与偏好；
   - `group:<gid>`：群内公共梗、共识与群氛围；
   - `self`：机器人自身的经历与自我一致性；
   - 统一归入同一召回与随机联想池，降低系统复杂度并方便未来各类小扩展直接复用记忆接口。
3. **检索与遗忘**：
   - 混合本地检索：SQLite **FTS5（中文 unigram+bigram）** + 可选远程 **Embedding（SQLite `float32 BLOB` + 内存余弦相似度）** → **RRF 融合** + 综合评分：
     $$\text{score} = w_{\text{rel}} \cdot \text{relevance} + w_{\text{imp}} \cdot \text{importance} \cdot \exp\left(-\frac{\Delta t}{\tau \cdot (1 + \alpha \ln(1 + c))}\right)$$
     （其中 $c$ 为命中强化次数，$\tau$ 由记忆类型决定半衰期；若未配置 Embedding 或接口超时，自动静默降级为纯 FTS5）。
   - 被召回命中时自动刷新 `last_accessed_at` 与 `access_count`；休息期定期将低分过期记忆软归档。
4. **随机联想（Serendipity Spark）**：
   - 纯代码在非紧急心跳醒来时，从活跃长期记忆中按“近期微加权 + 趣味/重要度”随机抽样 1–2 条注入 Wake Context，不消耗额外 LLM 调用。

---

### 3.5 Skill 系统与源码级可扩展性（`skills/` & `capabilities/`）

- **渐进式披露 Skill（`skills/*.md`）**：
  - 每个 Markdown Skill 文件用顶部元数据声明 `name`、`description`、`tools`（可选绑定工具名）；
  - Wake 开头只放一行目录；只有当模型调用 `load_skill(name)` 后，才将正文指引返回并把该 Skill 专属工具**动态挂载到当前 Session 的活跃工具集**中，Session 结束自动卸载，保持常驻工具永远精简（约 8–10 个）。
- **源码级 Capability 扩展（`capabilities/base.py`）**：
  - 只需继承 `Capability` 并实现任意子集方法（`tools()`、`on_message()`、`build_wake_blocks()`、`on_rest_tick()`），在启动入口列表注册即可生效，无复杂插件打包或发现协议。

### 3.6 包式可组合提示词体系与多源模型路由（`prompts/` & `config.py`）

- **Prompt Pack 包式继承体系（`prompts/Basic/` + 扩展包）**：
  - `prompts/Basic/` 为完整基础包，包含 `system.md`、`personas/`、`rules/`、`subagents/`、`runtime/` 全部模块；
  - 新人格只需新建扩展包目录（如 `prompts/SleepyCat/`）并仅覆写需要修改的文件（甚至只需 1 个 `personas/persona.md`），未写的所有文件自动沿继承链（支持可选 `pack.toml` 多级 `extends`）回退到 `Basic`；
  - 包内普通引用（如 `{personas/persona.md}`）按激活包继承链解析；显式跨包引用（如 `{Basic/rules/behavior_guidelines.md}` 或 `{@Basic/...}`）直达目标包，支持同名文件“继承 `Basic` 并追加规则”（`super()` 模式）且零循环冲突。
- **Provider 源定义 + 独立 `models.toml`（防密钥泄露）**：
  - 将各服务商/中转站的 `api_base`、`api_key` / `api_key_env` 与 `timeout_sec` 独立存放在 `models.toml`（已加入 `.gitignore`，仓库仅保留 `models.example.toml` 模板）；
  - `config.toml` 中通过 `[llm].models_file = "models.toml"` 加载，并让 `[llm.main]`、`[llm.skim]`、`[llm.memory]` 与可选的 `[llm.embedding]` 按 `source = "<name>"` 引用，彻底分离敏感密钥与常规行为配置。

---

## 4. 数据存储设计（SQLite WAL 单文件）

单文件 `data/katbot.db` 承载全部持久态：

| 表名 | 用途 | 关键字段 |
| :--- | :--- | :--- |
| `chats` | 会话元信息 | `chat_id (PK)`, `chat_type (group/private)`, `name`, `last_active_at`, `status (active/left)` |
| `messages` | 全量 Append-Only 原始消息流 | `seq (PK AUTOINCREMENT)`, `chat_id`, `platform_msg_id`, `sender_id`, `sender_name`, `is_self`, `content`, `reply_to_seq`, `is_at_bot`, `created_at` |
| `chat_cursors` | 各会话未读红点游标 | `chat_id (PK)`, `last_read_seq`, `updated_at` |
| `memories` | 长期记忆条目 | `id (PK)`, `scope_type`, `scope_id`, `category`, `content`, `keywords`, `embedding (BLOB float32)`, `importance`, `confidence`, `access_count`, `created_at`, `last_accessed_at`, `expires_at`, `status (active/invalidated/archived)` |
| `memories_fts` | FTS5 虚拟全文索引表 | `content`, `keywords`（与 `memories` 同步维护） |
| `skim_cache` | Skim Subagent 速览缓存 | `chat_id`, `start_seq`, `end_seq`, `impression`, `created_at` |
| `plans` | 机器人自主计划/意图栈 | `id (PK)`, `content`, `due_at`, `chat_id`, `status (pending/done/cancelled)`, `created_at` |
| `runtime_state` | 交接备忘与节律持久化 KV | `key (PK)`, `value_json`, `updated_at`（存 `handoff`, `rhythm_state` 等） |

---

## 5. 目录结构

```text
KatBot/
├── pyproject.toml              # 项目元信息与最小依赖定义
├── config.example.toml         # 完整中文注释配置模板
├── README.md                   # 快速上手、CLI 仿真与 LLBot 对接指南
├── docs/
│   └── ARCHITECTURE.md         # 本文档：完整架构设计说明
├── prompts/                    # 包式可组合提示词目录（Basic 基础包 + 扩展包自动回退）
│   ├── README.md
│   ├── Basic/                  # 完整基础包（system.md / personas / rules / subagents / runtime）
│   └── SleepyCat/              # 示例人格扩展包（仅覆写 personas/persona.md，其余回退 Basic）
├── skills/                     # Markdown 声明式 Skill 示例
│   └── casual_games.md         # 示例 Skill：群里玩轻量抛硬币/抽签互动
├── katbot/
│   ├── __init__.py
│   ├── config.py               # TOML 配置加载（含 [prompts] 与 [llm.sources]）
│   ├── prompts/                # 可组合提示词加载器（{other.md} 展开、循环检测、热重载）
│   ├── bus.py                  # Plane 1 // Plane 2 异步事件总线
│   ├── app.py                  # 顶层装配器（组装双平面并管理启停）
│   ├── main.py                 # 正式启动入口（支持 --config / --sim）
│   ├── cli_sim.py              # 本地交互式 CLI 仿真器（离线测试节律/连聊/视野/记忆）
│   ├── store/
│   │   ├── models.py           # 核心领域模型（Message/WakeSignal/MemoryItem/Handoff 等）
│   │   └── db.py               # SQLite WAL 存储实现（含 FTS5 与区间查询）
│   ├── transport/
│   │   ├── base.py             # 通讯层抽象基类
│   │   ├── onebot_ws.py        # OneBot v11 反向 WebSocket 服务端（直连 LuckyLilliaBot）
│   │   └── mock.py             # 本地仿真/单测用 MockTransport
│   ├── llm/
│   │   ├── base.py             # 统一 LLM 接口与数据结构
│   │   ├── openai_client.py    # OpenAI-Compatible 异步客户端（支持多模型路由）
│   │   └── mock_llm.py         # 离线仿真/单测用脚本化 MockLLMClient
│   ├── memory/
│   │   └── manager.py          # 短期交接、长期记忆检索/衰减、随机联想与后台异步巩固
│   ├── skills/
│   │   └── manager.py          # 渐进式披露 Skill 加载器
│   ├── tools/
│   │   ├── registry.py         # 中间层 Tool Registry & Broker（常驻/动态两级挂载）
│   │   ├── builtin_chat.py     # 视野工具(open/scroll/skim/glance) + 发消息 + listen_chat + close_session
│   │   └── builtin_memory.py   # recall_memory / note_impression / manage_plan / load_skill
│   ├── capabilities/
│   │   ├── base.py             # 源码级极简 Capability 扩展基类
│   │   └── fun_dice.py         # 示例源码扩展：抽签/抛硬币/随机数（配合 Skill 按需挂载）
│   └── runtime/
│       ├── rhythm.py           # ACTIVE / RESTING / SLEEPING 节律状态机
│       ├── scheduler.py        # 唤醒调度器（单意识锁、旁路提醒、休息期维护）
│       ├── context.py          # Wake Context 组装与拟人行为 Prompt
│       └── session.py          # Agent Session 统一主循环、预算软硬退出与观察区间追踪
└── tests/
    └── test_katbot_core.py     # 端到端异步测试（双平面解耦、三层视野、连聊、记忆、节律）
```

---

## 6. 版本基线与演进路线

- **`v1.0.0`（当前已发布基线）**：完成双平面异步架构、SQLite WAL 存储与自动迁移、三层视野分辨率 + Skim Subagent、原文尾巴交接、`listen_chat` 连续专注对话、FTS5 + 远程 Embedding（RRF 混合召回与静默降级）+ 艾宾浩斯衰减 + 随机联想 + 所见即所记后台巩固、包式提示词（`Basic` + 扩展包自动回退）、自我认知 `self_architecture` Skill、开发者身份标注与私聊必回、进退群感知 + 启动群列表同步 + `list_chats`、记忆管理 CLI（`list/export/import/clear`）、OneBot v11 反向 WS 与 CLI 仿真器（12 项端到端测试通过并完成真实 QQ 联调）。
- **后续迭代计划（`v1.1+`）**：详见根目录 [`AGENTS.md`](../AGENTS.md) 第 4 节（含后台巩固蓄水门槛、Token 用量账本、Core Tool Schema 精简、两阶段精确记忆巩固、QQ 表情映射与按需看图、结构化 Trace 观测台与回放基准）。
