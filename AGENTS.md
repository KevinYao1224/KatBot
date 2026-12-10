# KatBot v1.16.1 — Agent 开发交接与项目总览

> **本文档面向后续接手开发的 AI Agent 与维护者**：聚焦项目意图、不可违背的核心限制、当前已落地范围及后续计划。具体架构图、表结构与实现细节请直接阅读 `docs/ARCHITECTURE.md`、`prompts/README.md` 及源码。

---

## 1. 项目意图与核心定位

- **本质**：一个独立、极简、低资源占用的**认知型 QQ 机器人运行时**（Python `asyncio` + 单文件 SQLite WAL），直连 LuckyLilliaBot（OneBot v11 反向 WebSocket），不依附于 AstrBot 或 NoneBot2。
- **人设哲学（杜绝“伪人感”）**：
  - 定位为**“以普通群友身份混在群里的机器人”**——既不是工作助手/客服，也不是迎合式情感陪伴。
  - **坦然知道自己是由 LLM 驱动的程序**，绝不为了装真人而编造虚假人类生活经历；说话松弛、简短、口语化、克制、允许沉默潜水。
- **核心范式（非事件驱动，而是节律与注意力驱动）**：
  - 平时普通消息静默落入本地蓄水池，按活跃/休息/睡眠节律周期性唤醒（或由 `@Bot` / 开发者 / 特殊私聊 / 计划到点 / 入群事件触发）；
  - 每次唤醒启动一个**有界生命周期的 Agent Session**，把省下的调用次数集中在少数高思考密度回合（CoT + 多步 Tool Calling + 跨会话决策），用低成本 Flash 模型也能打出高拟人感。
- **扩展哲学**：不构建重型插件规范与社区生态；**最大的扩展性集中在 `prompts/` 包体系**，其余功能通过极简源码级 `Capability` 与 `skills/*.md` 按需接入。

---

## 2. 最重要的限制与不可破坏的红线（Hard Constraints）

后续修改任何代码或设计时，**必须遵守以下约束**：

1. **轻量与零重型依赖**：目标部署机为 3.6 GiB 内存共享云主机（常驻内存目前约 `16 MB`）。禁止引入 Milvus、Neo4j、Redis、本地大尺寸 Embedding 模型或重型框架；保持纯 Python + SQLite WAL + 轻量远程 API（当前仅依赖 `httpx` 与 `websockets`）。
2. **双平面严格异步解耦（`Plane 1 // Plane 2`）**：通讯层收到消息必须毫秒级落盘并投递事件信号，**绝不能阻塞于 LLM 推理**；Session 层只能经中间层 `ToolBroker` 交互，不直接耦合 OneBot 或具体存储细节。
3. **单意识锁（Single Active Session）**：全局同一时刻最多运行 1 个 Agent Session；运行期间的高优先级新事件必须转为旁路通知或打断 `listen_chat` 等待，绝不并发开启多个平行 Session。
4. **发消息必须是 Tool，CoT 绝不直发**：模型普通文本输出与 `reasoning_content` 仅作为内部思维链日志；沉默潜水（0 次 `send_message` 直接 `close_session`）是一等合法行为。
5. **三层视野分辨率与有限记忆边界**：
   - 进群默认只看最底部最新几条原话（绝不一口气灌入几十上百条积压未读）；
   - 翻屏仅使用相对视口与相对时间锚点，不向模型暴露原始数据库 `msg_id`；
   - 超过远景界限的历史必须硬截断返回“翻不到/想不起来”；
   - **所见即所记（Observed-Only）**：后台长期记忆巩固仅处理机器人本轮实际看过或速览过的消息区间。
6. **统一记忆池（不做复杂私聊隔离）**：本项目不面向大规模公开发放或情感隐私陪护，长期记忆与随机联想统一管理（`user` / `group` / `self`），不要重新引入复杂的私聊隔离分支增加维护和扩展成本。
7. **防话痨与群聊克制**：保持单轮活跃时长上限（`active_max_duration_sec`）、单次 Session 步数/时长/发言条数配额（`max_messages_sent`）以及“先辨别对话是谁和谁说的、不懂就问或谨慎潜水”的行为强规则。
8. **密钥绝对隔离**：所有真实 API Key、Bot Token、个人 QQ 配置必须只存在于 `.gitignore` 忽略的 `models.toml` 与 `config.toml` 中，绝不提交进 Git（仓库只留 `*.example.toml`）。
9. **Prompt 包结构约定**：默认基础模板统一维护在 `prompts/Basic/`，新人格以独立扩展包形式覆写局部文件并自动回退 `Basic`；保留热重载与缺文件兜底。

---

## 3. 功能基线与 v1.16.1 维护约定

v1.11.1 起，发信仅接受可唯一定位的会话，群和好友同号时必须带类型；收包繁忙时有界排队。速览被拒或引用来源、视野不可证时，不把该范围视为已观察。月度硬限额不豁免管理员，按已入账用量阻止新调用。v3 状态包用于恢复其声明的记忆与状态范围，不代替聊天库备份；旧包只支持增量导入。v1.11.2 起，非活跃期（含心跳、群 `@` 与私聊唤醒）与活跃期统一共享多群满视野（10 条/900 字，3 群/1,600 字总帽）、跨群批读/批发/混排轻互动与退场 `notes` 中期记忆池维护（空池亦展示占位提示），仅保留配额与节律差异；列表/未展开红点附带末尾 1–2 句扫视摘要，`read_chat` 支持 `chat_ids` 批量读与单步多只读工具 `asyncio.gather` 真并发。v1.12.0 起，引入单一事实来源 `SessionPolicy`（`katbot/runtime/policy.py`），收口全部 8 种 `WakeReason` × 3 种节律的视野、单发/批量发信统一配额、步数/时长/Token 软帽与两段式统一唤醒引导语；并修复 `ACTIVE` 正常收尾省略 `next_mode` 时默认维持 `active`。v1.13.0 起，移除 15 分钟防刷屏刹车，将社交电量消耗重构为按「Session 次数（`drain_per_session`）+ Agent Loop 步数（`drain_per_loop`）+ 活跃时长」结算（彻底与单步拆句条数解耦，1 步纯潜水仅 0.25x），放宽默认发言配额（RESTING `4/6`、ACTIVE `10`）、收紧 Outbox 同群连发节拍（`1.0–2.8s`），并在 `Basic` 提示词与唤醒引导中正向鼓励主动接茬与同话题 2–3 条连发短句。v1.14.0 起，升级为昼夜双轨主观记忆体系：白天主模型通过 `notes.people` 0 额外步数用自身人格主观记写人物印象与好感微调，客观熟络度（`陌生→眼熟→熟络`）由程序 0-Token 自动演进，观察区间持久化缓存在 SQLite；夜晚进入 `SLEEPING` 后每天最多执行 1 次全局单阶段睡眠整理（`consolidation_schedule="sleep_nightly"`），支持调试台 `sleep_consolidate` 与 CLI `katbot memory consolidate` 手动触发。v1.15.0 起，重组提示词包为五层正交结构（`persona/`、`harness/`、`tools/`、`state/`、`context/`）+ `subagents/`（含原硬编码的 `memory_dedup.md`），抽离 Python 硬编码醒来指引与身心状态模板、新增 `{{#if}}` 条件区块、`SubagentRegistry` 统一注册与 `tools/overrides.toml` 描述覆写；WebUI 升级为独立四台架构，新增一级工作台「提示词工坊（Prompt Studio）」支持五层文件树、正反向引用 DAG 与变量透视、Skills/Tools 在线精校、Subagents 管理及严格只读的全量场景模拟器（含草稿实时预览、Token 占比拆解与双包 Unified Diff）。v1.15.1 起，撤除模型自行传 `think_next` 切换思考与 Step 1 强制关思考机制，升级为基于场景的统一思考档位策略（`[thinking]` / `katbot/llm/thinking.py`）：全量主对话以 `low` 为默认基准，支持用户按场景自由配置 `off/minimal/low/medium/high`（默认 `active`、`multi_chat` 并发多群及每日夜间 `sleep_consolidate` 自动升 `medium`，`memory_consolidate`/`skim` 默认 `off`），按模型族自动映射 `thinking_budget` 或 `reasoning_effort`，修复路由 `enable_thinking=false` 硬总闸优先级，并在 SQLite 账本、成本自校准指纹与 WebUI 配置台/监控台同步接入思考档位与场景归因。v1.15.2 起，重构 `@`/普通私聊概率门控与过时防截断：默认基础响应率调升至 `0.70`（上限 `0.95`）并按熟络度三档微调（`陌生 0.85x` / `眼熟 1.00x` / `熟络 1.15x`），修复 `ROI` 把 `neutral` 正常聊天算作负向样本及 `roi_base_cost_tokens` 偏低（校准至 `16,000`）导致的静默降权，将 `@` 冷却改为按会话独立且不再拦截运行中 Session 的 `PendingNotice` 旁路提醒；放宽思考期 `stale_check_threshold` 至 `35`（支持 `0` 关闭且带 `reply_to` 引用豁免），默认关闭 `PacedOutbox` 延迟期刷屏截断（`outbox_extreme_stale_msgs=0`，开启时亦以入队实时 `seq` 为基线且绝不腰斩已开头的连发气泡），并将熟络度三档倍率与 Transport/Outbox 队列参数同步接入配置包与 WebUI 配置台/用户详情页。v1.16.0 起，全面重构精力与节律系统为「第一性原理两层变体单耗估算（`VariantCostEstimator` 实时测算提示词/工具静态底盘 + `rest_peek`/`rest_light`/`direct_call`/`active_turn`/`sleep_consolidate` 5 类变体在线 Winsorize EMA 校准与 `[calibration].variants_json` 配置包共享）+ 加权日额度（默认周末 `1.5x`、安静日结余 100% 滚入剩余月池）+ 会话后滚动节律规划器（`RhythmPlanner`，支持昼夜分时段活跃密度权重、`ActiveBoutEnvelope` 活跃波次与单轮 `Turn` 解耦、`ACTIVE_ARMED` 0-Token 蓄势点火、冷场假启动保护与 `RESTING` 轻巡检 `1/2` 句 + `enter_active` 提前兑换波次）」，彻底撤除旧虚拟社交电量、四池 ODE、5h/小憩滞回锁与 `15m` 防刷屏死控件；同时实现双向 QQ 系统小黄脸（出站 `[表情:名称]` 自动解析为 OneBot `face` 段，贴表情覆盖全量 240+ 小黄脸及同义词），简化重构 WebUI 预算规划与实时推演界面，并将 `tests/` 按领域模块全面去版本号重组。v1.16.1 起，WebUI 监控台（长期记忆页）与调试台（记忆与人物档案干预页）新增「清空全部 RAG 长期记忆与人物印象」按钮及 `POST /api/memories/purge_all` 原子接口（支持一次清空 `user/group/self` 全状态长期记忆、FTS5 索引、人物档案 `user_profiles`、中期笔记人物标签及待整理睡眠队列，同时保留原始聊天记录与用量账本并写入调试台审计日志）。

| 模块 | 关键路径 | 当前已实现能力 |
| :--- | :--- | :--- |
| **配置包与多源模型路由** | `katbot/config.py`, `katbot/config_packs.py`, `configs/`, `models.example.toml`, `config.example.toml` | `models.toml` 独立管理 `[sources.<name>]` 密钥与 `[pricing."<model>"]` 输入/缓存/输出定价；**可分享配置包体系（`configs/` 目录按需保存，支持 `extends` 继承与 `.toml`/`.json` 零密钥导入导出，v1.10.0 自动附带零隐私 `[calibration]` 单耗先验与环境指纹供同模型新实例免磨合冷启动）**；WebUI / CLI 修改热生效并持久化至 `<data_dir>/runtime_config.toml`（不污染密钥文件） |
| **底层通讯与群态感知** | `katbot/transport/onebot_ws.py`, `qq_faces.py`, `mock.py` | OneBot v11 反向 WS（对接 LuckyLilliaBot）；连接时 `get_group_list` 对齐在群状态；实时感知自身进/退群、**被戳一戳（poke）、消息被贴表情（`group_msg_emoji_like`）**；**0 成本解析 QQ 小黄脸（190+ 静态表）/ 商城大表情（`mface`）/ Emoji、消息回复引用关系与合并转发条数及懒拉取缓存**；支持发消息、引用、贴表情、戳一戳 |
| **单文件存储** | `katbot/store/db.py`, `models.py` | SQLite WAL + 自动列迁移；Append-Only 消息流与游标；中英文 unigram+bigram FTS5；`float32 BLOB` 向量存储；`user_profiles` 群成员档案表；`token_usage` / `token_feeds` / `roi_stats` 账本与 ROI 表；Skim 区间缓存；计划栈；交接状态；会话 `active/left` 状态 |
| **独立统一状态模块（`BotState`）** | `katbot/state/` (`manager.py`, `console.py`, `energy.py`, `short_term.py`, `plans.py`, `long_term.py`, `people.py`, `psyche.py`, `proactive.py`, `roi.py`, `tools.py`, `cli.py`) | 收口全部状态域：短期记忆截断（`HandoffState`）、上一次唤醒行为（`LastWakeRecord`）、**v1.11.0 优先级+快速时间衰减中期记忆池（默认 8 条/320 字，三档 `low/mid/high` 半衰期衰减，满额自动淘汰最低有效优先级并保护未到点定时提醒，支持 `boost` 续火、`replace`/近似合并及双条件自动晋升长期记忆，直接集成在 `close_session` 与 `send_message` 的 `notes` 参数里实现 0 额外步数维护）**、长期记忆库（**v1.11.0 `memory_person_tags` 多人物标签锚定底层 `user_id` 改名零滞后同步 + 醒来 0-Embedding 在场人物直查与中期池去重 + 远期 RAG `top_k=2`** + CJK FTS5 + **两阶段 Mem0 精确巩固与人物印象增量融合防覆写** + ASC/TTL 衰减维护）、人物印象档案（**v1.11.0 QQ 个人昵称优先初始化 + 撞名附初识群简称/私聊标注** + 全身份层级「私聊 == 群内 `@`」对称权限）、**v1.10.0 解耦双层拟人精力系统（Layer 1 进度归一化月预算 + 5h 弹性保险丝 ⇄ Layer 2 节律耦合社交电量 + 在线单耗自校准 PFM 闭环）** + 心情死区控制器 + 主动挑起话题 + ROI + 统一开发者状态干预管道（`DeveloperConsoleManager`） |
| **双平面总线、多群并发批处理、拟人延时 Outbox、滚动 Compact 与拟人水群循环** | `katbot/bus.py`, `katbot/transport/outbox.py`, `katbot/runtime/scheduler.py`, `session.py`, `context.py`, `katbot/tools/builtin_chat.py` | **v1.9.0 多群并发批唤醒（`wake_preview_max_chats=3` / 总字数 1,600 硬预算 + `[m1..mN]` 精确引用句柄 + 统一在场人物与并行混合 RAG 印象池，不做群间人格/信息隔离）+ `send_message(messages=[...])` 跨群/跨支线批量发信包 + Plane 1 拟人异步发射队列 `PacedOutbox`（同群错峰、跨群并发、温和极端刷屏保护、真实送达才落盘与记互动锚点）+ `listen_chat` 双轨防退化硬限次（群 1 / 私聊 3）与 `ACTIVE` 攒够未读提前批触发**；**滚动 Compact 定长 4 消息循环（$O(N^2)\to O(N)$）**；**基于场景的统一思考档位策略（全量 `low` 基准 + 按场景自动提/降档）**；每群/每人最近一次互动锚点（0 额外 LLM 调用、自动避重）；`send_message(and_close=true)` 与 `close_session(react=...)` 1 步贴表情/回戳；休息期温和蓄水门槛（`rest_min_unread=2` + `15m` 超时兜底）；社交电量小憩充能锁（`15%→70%`）+ 5h 保险丝冷却锁（`10%→40%`）+ 拟人 `RESTING ⇄ ACTIVE` 水群周期循环 |
| **内置三台 WebUI** | `katbot/webui/` | 监控台查看节律、用量、记忆与会话；配置台热改运行参数、编辑提示词、管理配置包与 v3 状态包；调试台干预状态、处理通知与审计。单管理员使用，默认回环监听。 |
| **包式提示词体系** | `katbot/prompts/manager.py`, `prompts/Basic/`, `prompts/SleepyCat/` | `Basic` 基础包 + 扩展包自动回退；可选 `pack.toml` 多级 `extends`；`{other.md}` 动态覆盖与 `{Basic/...}` 显式跨包 `super()` 引用；循环检测、热重载、断链自检与内置兜底 |
| **Skill 与源码扩展** | `katbot/skills/manager.py`, `skills/`, `katbot/capabilities/` | 渐进式披露 Skill + **极简 6 核心工具 Schema（`read_chat`/`send_message`/`listen_chat`/`memory`/`load_skill`/`close_session`，仅 2,966 字符，较旧版 6,441 字符降幅 53.9%，零 Schema 成本兼容旧工具名）** + 精简 `Basic` System Prompt（1,221 字符含开发者身份）；内置 `casual_games`、`self_architecture`、`person_profile`（含 `rename_person`）与 `chat_extras` |
| **仿真与测试** | `katbot/cli_sim.py`, `tests/` | 离线交互式仿真器（`--sim`）；定向回归覆盖传输收发、会话与引用护栏、月度预算和状态恢复。 |

**当前线上基线**：部署于云主机 `~/QQBot/katbot`（systemd 用户服务 `qqbot-katbot.service`，GitHub `git pull --ff-only` 同步代码，私有 `config.toml`/`models.toml` 留存本机），主/速览/记忆模型为 `qwen3.8-flash`，Embedding 为硅基流动 `BAAI/bge-m3`。

---

## 4. 后续计划与已知可优化项（Roadmap）

### P1（高价值、低改动）
1. **精简 Core Tool Schema**：当前常驻工具 Schema 约占 4.9k 字符（~1.8k tokens/步）；压缩描述或将低频工具下沉到按需 Skill，可立省 30–40% 输入 Token。
2. **单源 HTTP 代理配置**：为 `LLMSourceConfig` 增加可选 `proxy` 字段，方便本地网络环境调试海外模型源。
3. **`katbot stats` 命令行统计**：基于已落盘的 `token_usage` / `token_feeds` / `roi_stats` 表补充终端汇总报表命令。

### P2（记忆质量与拟人体验进阶）
5. **两阶段精确记忆巩固（Mem0 管线）**：将当前“整段前 200 字单次查旧记忆”升级为“先抽候选原子事实 → 逐条混合检索 Top-3 旧记忆 → 精细 `ADD/UPDATE/INVALIDATE`”，减少跨话题重复记忆。
6. **群聊具体发言人记忆归属**：为 `note_impression` 增加可选 `about_nickname`，自动绑定到对应群友的 `user:<uid>`。
7. **休息期高层反思与合并**：定期将同一对象/群的零散情景记忆浓缩为高密度印象。
8. **QQ 表情与按需看图**：
   - 为 `onebot_ws.py` 补充 `face_id -> 表情名` 静态表与 `mface` 的 `summary` 读取（0 成本）；
   - `messages` 增加 `media_json` 元数据 + 哈希去重缓存 `media_cache` + 按需 `look_at_image` 工具（绝不对未读刷屏全量识图）；可选接入表情包收集与发送 Capability。

### P3（实验与可观测性）
9. **结构化 Trace 持久化 / 轻量只读观测页**：便于复盘 CoT、发言率、潜水原因与记忆演化。
10. **群聊回放基准（Replay Harness）**：用真实群聊样本横向对比不同 Prompt Pack 或模型表现。
11. **按兴趣接入实验性 Capability / Skill**：如轻量联网查梗、链接卡片速览、外部事件 Hook 唤醒等。

---

## 5. 给后续 Agent 的快速上手命令

```bash
# 运行离线测试（无需 QQ 或模型 API）
python -m unittest discover -s tests -v

# 启动离线 CLI 仿真器（--real-llm 可接真实 API）
python -m katbot.main --sim

# 热投喂 Token（提高本日限额、提升心情并在下次唤醒通知 Bot，无需停服）
python -m katbot.main feed 50000 -m "加个鸡腿" -c config.toml

# 导出 / 还原记忆与运行状态（v3 范围声明，CLI 与 WebUI 同源；不含原始聊天记录）
python -m katbot.main state export -o katbot_state.json -c config.toml
python -m katbot.main state import katbot_state.json --replace -c config.toml

# 脱敏配置包管理（list / apply / export / import，零密钥可分享）
python -m katbot.main config list -c config.toml
python -m katbot.main config export -o my_pack.toml -c config.toml
python -m katbot.main config import my_pack.toml --save-pack MyPack --apply -c config.toml

# 查看/导出/清空记忆与人物档案（list/profiles/export 支持热执行，无需停服）
python -m katbot.main memory list -c config.toml
python -m katbot.main memory profiles -c config.toml
```

- 详细架构、事件契约与 SQLite Schema：见 `docs/ARCHITECTURE.md`
- 提示词包继承与引用规则：见 `prompts/README.md`
