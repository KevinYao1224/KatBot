# KatBot v0.16.4 — Agent 开发交接与项目总览

> **本文档面向后续接手开发的 AI Agent 与维护者**：聚焦项目意图、不可违背的核心限制、当前 `v0.16.4` 基线及后续计划。架构、表结构与实现细节见 `docs/ARCHITECTURE.md`、`prompts/README.md` 及源码。

---

## 1. 项目意图与核心定位

- **本质**：一个独立、极简、低资源占用的**认知型 QQ 机器人运行时**（Python `asyncio` + 单文件 SQLite WAL），直连 LuckyLilliaBot（OneBot v11 反向 WebSocket），不依附于 AstrBot 或 NoneBot2。
- **人设哲学（杜绝“伪人感”）**：
  - 定位为**“以普通群友身份混在群里的机器人”**——既不是工作助手/客服，也不是迎合式情感陪伴。
  - **坦然知道自己是由 LLM 驱动的程序**，绝不为了装真人而编造虚假人类生活经历；说话松弛、简短、口语化、克制、允许沉默潜水。
- **核心范式（非事件驱动，而是节律与注意力驱动）**：
  - 平时普通消息静默落入本地蓄水池，按活跃/休息/睡眠节律与预算规划器周期性唤醒（或由 `@Bot` / 开发者 / 特殊私聊 / 计划到点 / 主动挑话题 / 外部 Hook 触发）；
  - 每次唤醒启动一个**有界生命周期的 Agent Session**，把省下的调用次数集中在少数高思考密度回合（CoT + 多步 Tool Calling + 跨会话决策），用低成本 Flash 模型也能打出高拟人感。
- **扩展哲学**：不构建重型插件规范与社区生态；**最大的扩展性集中在 `prompts/` 五层包体系**，其余功能通过极简源码级 `Capability` 与 `skills/*.md` 按需接入。

---

## 2. 最重要的限制与不可破坏的红线（Hard Constraints）

后续修改任何代码或设计时，**必须遵守以下约束**：

1. **轻量与零重型依赖**：目标部署机为 3.6 GiB 内存共享云主机（常驻内存约 `16–40 MB`）。禁止引入 Milvus、Neo4j、Redis、本地大尺寸 Embedding 模型或重型框架；保持纯 Python + SQLite WAL + 轻量远程 API（当前仅依赖 `httpx` 与 `websockets`）。
2. **双平面严格异步解耦（`Plane 1 // Plane 2`）**：通讯层收到消息必须毫秒级落盘并投递事件信号（繁忙时有界排队），**绝不能阻塞于 LLM 推理**；Session 层只能经中间层 `ToolBroker` 交互，不直接耦合 OneBot 或具体存储细节。
3. **单意识锁（Single Active Session）**：全局同一时刻最多运行 1 个 Agent Session；运行期间的高优先级新事件必须转为 `PendingNotice` 旁路通知或打断 `listen_chat` 等待，绝不并发开启多个平行 Session。
4. **发消息必须是 Tool，CoT 绝不直发**：模型普通文本输出与 `reasoning_content` 仅作为内部思维链日志；沉默潜水（0 次 `send_message` 直接 `close_session`）是一等合法行为。
5. **三层视野分辨率与有限记忆边界**：
   - 进群默认只看最底部最新几条原话（绝不一口气灌入几十上百条积压未读）；
   - 翻屏仅使用相对视口与相对时间锚点，不向模型暴露原始数据库 `msg_id`；
   - 超过远景界限的历史必须硬截断返回“翻不到/想不起来”；
   - **所见即所记（Observed-Only）**：长期记忆巩固仅处理机器人实际看过或速览过的消息区间；速览被拒或视野/引用不可证时不计为已观察。
6. **统一记忆池（不做复杂私聊隔离）**：长期记忆与随机联想统一管理（`user` / `group` / `self`），不要重新引入复杂的私聊隔离分支增加维护成本。
7. **防话痨、路由安全与预算硬护栏**：
   - 发信仅接受可唯一定位的会话，群号与好友 QQ 同号时必须显式带类型；
   - 月度硬限额按本地自然月已入账等效 Token 计算，触顶后**不豁免管理员**，阻止新的付费调用；
   - 保持 `SessionPolicy` 统一配额、单轮活跃波次上限及“先辨别对话是谁和谁说的、不懂就问或谨慎潜水”的行为强规则。
8. **密钥绝对隔离**：所有真实 API Key、Bot Token、个人 QQ 配置必须只存在于 `.gitignore` 忽略的 `models.toml` 与 `config.toml` 中，绝不提交进 Git（仓库只留 `*.example.toml`）；WebUI 与 OneBot 默认保持回环监听。
9. **五层 Prompt 包约定**：默认基础模板统一维护在 `prompts/Basic/`（`persona/`、`harness/`、`tools/`、`state/`、`context/` + `subagents/`），新人格以独立扩展包形式覆写局部文件并沿继承链自动回退 `Basic`；保留热重载与缺文件兜底。

---

## 3. 当前基线与核心模块（v0.16.4）

### 3.1 当前行为与系统基线
- **预算与节律（`RhythmPlanner` + `VariantCostEstimator`）**：已彻底撤除旧虚拟社交电量、四池 ODE、5h/小憩滞回锁与 `15m` 防刷屏刹车；改为两层第一性原理变体单耗估算（静态底盘 + `rest_peek` / `rest_light` / `direct_call` / `active_turn` / `sleep_consolidate` 五类变体在线 Winsorize EMA 校准，支持 `[calibration].variants_json` 配置包共享）+ 星期/昼夜加权日额度（默认周末 `1.5x`、安静日结余 100% 滚入剩余月池）+ 会话后滚动节律规划（`ActiveBoutEnvelope` 活跃波次、`ACTIVE_ARMED` 0-Token 蓄势点火、冷场假启动保护、`RESTING` 轻巡检 + `enter_active` 提前兑换波次）。
- **统一会话策略（`SessionPolicy`）**：`katbot/runtime/policy.py` 为全部 8 种 `WakeReason` × 3 种节律的策略来源，统一管控多群视野（最多 3 群 / 1,600 字）、发信配额、步数、时长与 Token 软帽。一次唤醒中串行追加完整工具轮次，仅超过上下文阈值才压缩；收到工具结果的模型请求成功后才确认为已观察。跨 Session 不复用旧工具记录或引用句柄。
- **场景化思考档位（`[thinking]`）**：撤除模型自传 `think_next` 开关，改由 `katbot/llm/thinking.py` 按场景统一映射 `off/minimal/low/medium/high`（主对话默认 `low`，`active` / `multi_chat` / `sleep_consolidate` 默认升 `medium`，`memory_consolidate` / `skim` 默认 `off`；路由 `enable_thinking=false` 为硬总闸）。
- **`@`/私聊门控与过时防截断**：全身份层级「私聊 == 群内 `@`」对称；普通群友基础响应率 `0.70`（上限 `0.95`）+ 熟络度三档倍率（`陌生 0.85x` / `眼熟 1.00x` / `熟络 1.15x`），`neutral` 正常聊天不计入负向 ROI，冷却按会话独立且不拦截运行中 Session 的 `PendingNotice`；思考期过时检查默认阈值 `35`（支持 `0` 关闭且 `reply_to` 豁免），`PacedOutbox` 默认关闭刷屏截断且绝不腰斩已开始的连发气泡。
- **昼夜双轨主观记忆与 WebUI 清理**：短期交接（备忘 + 最后 5–10 句原文尾巴）+ 快速衰减中期记忆池（`notes`，8 条/320 字，按 1–3 轮活跃期 `low 3h / mid 6h / high 10h` 半衰期自动过期退场；支持 `notes.ping` + 0-Token 发言关键词被动轻续命、`notes.promote` 一键沉淀长期并出板、连续 3 轮未用「待评估」与 6 轮自动过期、复用 2 次且满 2h 自动晋升出板、`notes.people` 白天 0 额外步数主观记写人物印象与好感微调，熟络度 `陌生→眼熟→熟络` 0-Token 自动演进）+ 长期记忆（FTS5 + Embedding 混合 RRF + 多人物 `memory_person_tags` 锚定 `user_id` 改名零滞后同步）+ 夜间 `SLEEPING` 每日至多 1 次全局睡眠整理（`sleep_consolidate`，支持 `midterm_actions` 顺手 `promote/drop` 中期条目）；WebUI 与 CLI 支持单条手动新增/编辑/续命/转长期/移除/清空（`memory plans`）、长期记忆作废/硬删、`POST /api/memories/purge_person` 与 `POST /api/memories/purge_all`。
- **状态包与配置包**：v3 状态包声明完整范围用于原子恢复记忆与状态（不含原始聊天消息，不代替整库备份；旧包仅增量导入）；脱敏配置包（`configs/`）零密钥可分享并附带单耗校准先验。

### 3.2 核心模块一览

| 模块 | 关键路径 | 当前已实现能力 |
| :--- | :--- | :--- |
| **配置与配置包** | `katbot/config.py`, `katbot/config_packs.py`, `configs/`, `models.example.toml`, `config.example.toml` | `models.toml` 独立管理 `[sources.<name>]` 密钥与 `[pricing."<model>"]`；可分享脱敏配置包（`extends` 继承、`.toml`/`.json` 导入导出、附带 `[calibration]` 变体先验）；热修改持久化至 `<data_dir>/runtime_config.toml` |
| **通讯、出站队列与表情** | `katbot/transport/onebot_ws.py`, `outbox.py`, `qq_faces.py`, `mock.py` | OneBot v11 反向 WS（有界排队、在群状态同步、戳一戳、`group_msg_emoji_like`）；双向 240+ QQ 小黄脸解析与 `[表情:名称]` 出站映射、`mface` / 回复引用 / 合并转发懒拉取；Plane 1 `PacedOutbox` 拟人延时异步发射（同群错峰、跨群并发、真实送达才落盘） |
| **LLM 网关与思考路由** | `katbot/llm/openai_client.py`, `thinking.py`, `base.py`, `mock_llm.py` | 多源多角色路由（`main` / `skim` / `memory` / `embedding`）；场景思考档位按模型族自动映射 `thinking_budget` / `reasoning_effort`；Token 与缓存用量实时记账 |
| **单文件存储** | `katbot/store/db.py`, `models.py` | SQLite WAL + 自动向前迁移；`chats` / `messages` / `chat_cursors` / `memories` / `memories_fts` / `memory_person_tags` / `skim_cache` / `plans` / `runtime_state` / `user_profiles` / `token_usage` / `token_feeds` / `roi_stats` / `console_events` |
| **统一状态模块（`BotState`）** | `katbot/state/` (`manager.py`, `planner.py`, `energy.py`, `psyche.py`, `short_term.py`, `plans.py`, `long_term.py`, `people.py`, `proactive.py`, `roi.py`, `console.py`, `tools.py`, `cli.py`) | 统一门面收口短期交接、中期优先级衰减池、长期记忆与夜间全局整理、人物档案（QQ 昵称优先 + 初识群标注 + `@` 门控）、`RhythmPlanner` + `VariantCostEstimator`、心情死区、主动挑话题、ROI、开发者统一干预管道（`DeveloperConsoleManager`）及 CLI 状态导入导出 |
| **双平面总线与认知运行时** | `katbot/bus.py`, `katbot/runtime/` (`policy.py`, `scheduler.py`, `session.py`, `context.py`, `rhythm.py`) | 单意识锁调度与 `PendingNotice` 旁路提醒；多群批唤醒（局部句柄、互动锚点、在场人物直查、并行混合 RAG）；Session 内有界追加历史、成组保留工具结果；`listen_chat` 双轨限次 |
| **五层提示词与子代理** | `katbot/prompts/` (`manager.py`, `catalog.py`, `preview.py`), `katbot/subagents/registry.py`, `prompts/Basic/`, `prompts/SleepyCat/` | 五层正交包结构 + `subagents/`（`skim_chat`、`sleep_consolidate`、`memory_extract`、`memory_dedup`）；`pack.toml` 多级 `extends`、`{other.md}` / `{Basic/...}` 引用、`{{#if}}` 条件块、`tools/overrides.toml` 描述覆写、热重载与场景只读预览 |
| **工具、Skill 与源码扩展** | `katbot/tools/` (`registry.py`, `builtin_chat.py`, `builtin_memory.py`), `katbot/skills/manager.py`, `skills/`, `katbot/capabilities/` | 12 个常驻核心工具（`read_chat`/`glance_keyword`/`send_message`/`react_or_poke`/`listen_chat`/`close_session`/`load_skill`/`memory`/`note_impression`/`check_person`/`update_person_impression`/`rename_person`，支持单步只读 `asyncio.gather` 并发）+ `skills/*.md` 渐进式按需挂载 + `Capability` 源码扩展 |
| **内置四台 WebUI** | `katbot/webui/` (`server.py`, `console_routes.py`, `prompt_routes.py`, `dashboard.html`) | 纯标准库 `asyncio`（默认 `127.0.0.1:3090`，内置 CSRF 防护）：**监控台**（节律/预算推演/用量/记忆检索与全量清空/用户画像/会话/轨迹）、**配置台**（参数热改/配置包/v3 状态包）、**提示词工坊**（五层文件树/DAG 引用透视/Tools & Skills/Subagents/全量场景模拟器与 Diff）、**调试台**（状态干预/睡眠整理/批量清空记忆与档案/Console Message/审计日志） |
| **仿真与自动化测试** | `katbot/cli_sim.py`, `tests/` | 离线 CLI 仿真器（`--sim` / `--real-llm`）；回归覆盖入站路由、视野与交付边界、节律预算、多步工具对话、供应商协议、昼夜记忆、状态恢复与 WebUI |

**测试部署**：`ubuntu@118.25.94.205` 的 `~/QQBot/katbot`，systemd 用户服务 `qqbot-katbot.service`。仓库版本不代表已部署版本；模型路由以该部署的私有配置为准。

---

## 4. 后续计划（Roadmap）

### P1（高价值、低改动）
1. **单源 HTTP 代理配置**：为 `LLMSourceConfig` 增加可选 `proxy` 字段，方便调试海外模型源。
2. **`katbot stats` 命令行统计**：基于 `token_usage` / `token_feeds` / `roi_stats` 表输出终端汇总报表。

### P2（感知与记忆进阶）
3. **按需识图与表情包能力**：在 `messages` 增加 `media_json` 元数据 + 哈希去重 `media_cache` + 按需 `look_at_image` 工具（绝不对刷屏未读全量识图）；可选接入表情包收集与发送 Capability。
4. **长期记忆高层定期反思与合并**：在周期性睡眠整理中进一步浓缩同一对象或群聊的零散情景记忆。

### P3（实验与可观测性）
5. **结构化 Trace 持久化与回放基准（Replay Harness）**：支持离线持久化完整 Session 轨迹，并用真实群聊样本横向评测不同 Prompt Pack 或模型表现。
6. **按兴趣接入实验性 Capability / Skill**：如轻量联网查梗、链接卡片速览、外部事件 Hook 唤醒等。

---

## 5. 给后续 Agent 的快速上手命令

```bash
# 运行全量离线测试（无需 QQ 或模型 API）
python -m unittest discover -s tests -v

# 启动离线 CLI 仿真器（--real-llm 可接真实 API）
python -m katbot.main --sim

# 热投喂 Token（提高本日额度、提升心情并在下次唤醒通知 Bot，无需停服）
python -m katbot.main feed 50000 -m "加个鸡腿" -c config.toml

# 导出 / 还原 v3 声明范围（默认仅活跃记忆；此处包含已作废记录，仍不含原始聊天，不替代整库备份）
python -m katbot.main state export -o katbot_state.json --include-inactive -c config.toml
python -m katbot.main state import katbot_state.json --replace -c config.toml

# 脱敏配置包管理（list / apply / export / import，零密钥可分享）
python -m katbot.main config list -c config.toml
python -m katbot.main config export -o my_pack.toml -c config.toml
python -m katbot.main config import my_pack.toml --save-pack MyPack --apply -c config.toml

# 开发者调试台热干预（发 Console Message / 调心情与月额度 / 查审计日志，无需停服）
python -m katbot.main console msg "今晚重点留意测试群反馈" -c config.toml
python -m katbot.main console log -c config.toml

# 查看/编辑中期记忆板、手动睡眠整理、清空记忆与人物档案（支持热执行，无需停服）
python -m katbot.main memory list -c config.toml
python -m katbot.main memory plans list -c config.toml
python -m katbot.main memory profiles -c config.toml
python -m katbot.main memory consolidate -c config.toml
python -m katbot.main memory clear --scope memory_all --yes -c config.toml
```

- 详细架构、事件契约与 SQLite Schema：见 `docs/ARCHITECTURE.md`
- 五层提示词包继承与引用规则：见 `prompts/README.md`
