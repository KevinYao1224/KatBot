# KatBot `v0.16.4`

一个独立、极简、拟人化、非工具向的实验性 QQ 机器人运行时（Python `asyncio` + 单文件 SQLite WAL）。

KatBot 不采用“收到一条消息就回一条”的传统被动客服管线，而是将底座 I/O 与认知决策解耦为**异步双平面架构**：
- **Plane 1（世界底座与能力层）**：常驻收发消息与进退群/戳一戳/贴表情状态、维护本地消息流与游标、Plane 1 拟人延时队列（`PacedOutbox`）、昼夜双轨长期记忆（FTS5 + Embedding 混合检索 + 艾宾浩斯衰减 + 夜间睡眠整理）、群成员个人印象档案（`user_profiles`）、五层提示词包体系与 Subagents、渐进式 Skill 系统与源码级 `Capability` 扩展，通过中间 `ToolBroker` 统一暴露为 Tool。
- **Plane 2（调度与认知会话层）**：由节律状态机（`ACTIVE` / `RESTING` / `SLEEPING`）、**第一性原理节律预算规划器（`RhythmPlanner` + `VariantCostEstimator`）**、**统一会话策略（`SessionPolicy`）**、**连续心情条 + 预期 ROI 系统**与个体 `@`/私聊概率门控驱动，每次唤醒启动一个有界生命周期的 **Agent Session**，并在单意识锁内运行。

- **项目意图、核心红线、当前模块基线与路线图（开发者与 AI Agent 优先阅读）**：[`AGENTS.md`](AGENTS.md)
- **完整架构设计与数据流说明**：[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **五层提示词包扩展说明**：[`prompts/README.md`](prompts/README.md)

---

## 核心特性

1. **第一性原理预算与滚动节律规划（`RhythmPlanner` + `VariantCostEstimator`）**：
   - 两层变体单耗估算：实时测算当前提示词与工具 Schema 静态底盘，并对 5 类标准会话变体（`rest_peek`、`rest_light`、`direct_call`、`active_turn`、`sleep_consolidate`）做在线 Winsorize EMA 自校准（支持随配置包导出/继承 `[calibration].variants_json` 免磨合冷启动）；
   - 星期/时段加权日预算（默认周末 `1.5x`、安静日结余 100% 滚入剩余月池）+ 严守本地自然月硬限额；
   - 会话后滚动节律规划：将 `ActiveBoutEnvelope` 活跃波次与单轮 `Turn` 解耦，支持 `ACTIVE_ARMED` 0-Token 蓄势点火、冷场假启动保护以及 `RESTING` 轻巡检提前兑换活跃波次；配合连续死区心情条、预期 ROI 排序、0-Token 泊松主动挑话题与 CLI/WebUI 热投喂。
2. **统一会话策略（`SessionPolicy`）、多群批唤醒与有界多步对话**：
   - 全部 8 种唤醒源 × 3 种节律由单一 `SessionPolicy` 统一管控视野、发言配额与软/硬退出边界；
   - 每次唤醒最多并行展开 3 个高优未读会话（总字数 1,600 硬预算，带 `[m1]..[mN]` 精确局部引用句柄、上次互动锚点、统一在场人物印象与并行混合 RAG 预浮现）；点进积压群聊遵循近景原文 → 中景 Skim → 远景“翻不到”三层视野分辨率；
   - 同一次唤醒内逐步追加模型的工具调用和完整结果；短会话无需总结，超过上下文阈值才压缩旧轮次。步数、时长、发言配额和单意识锁不变。跨唤醒只保留交接，不重放整段对话。
3. **一切皆 Tool + `PacedOutbox` 拟人延时队列 + 双向 QQ 小黄脸**：
   - 12 个常驻核心工具统一处理读群、关键词速查、发消息、贴表情/戳一戳、连聊等待、记忆/人物档案维护与按需加载 Skill；CoT 与思考内容绝不直发，0 发言直接退场是一等合法行为；
   - `send_message` 支持单条直发与跨群/跨支线批量包，提交至 Plane 1 `PacedOutbox` 同群错峰、跨群并发异步发出（真实送达才落盘与记锚点，绝不腰斩已开始的连发气泡），立刻释放单意识锁；
   - 双向支持 240+ QQ 系统小黄脸（入站 0 成本解析小黄脸/`mface`/引用/合并转发，出站 `[表情:名称]` 自动转 OneBot `face` 段，贴表情覆盖全量同义词）。
4. **昼夜双轨主观记忆体系 + 群成员档案与 `@`/私聊统一门控**：
   - **短期交接**（备忘 + 原文尾巴）+ **优先级衰减中期记忆池**（`notes`，8 条/320 字，支持 `notes.people` 白天 0 额外步数主观记写人物印象与好感微调，熟络度 `陌生→眼熟→熟络` 由程序 0-Token 自动演进）+ **长期记忆库**（FTS5 + Embedding RRF 混合召回、多人物 `memory_person_tags` 锚定 `user_id` 改名零滞后同步）+ **夜间睡眠全局整理**（进入 `SLEEPING` 后每天至多 1 次 `sleep_consolidate`）；
   - 按 `user_id` 持久化群友档案，首次见面 0-Token 优先按 QQ 昵称分配全局唯一称呼（撞名附初识群简称或“私聊”）；全身份层级「私聊 == 群内 `@`」对称，开发者与特殊私聊 100% 豁免，普通群友默认基础响应率 `0.70` 并按熟络度三档微调。
5. **五层正交提示词包 + 场景化思考档位（`[thinking]`）+ 多源模型路由**：
   - `prompts/Basic/` 拆分为 `persona/`、`harness/`、`tools/`、`state/`、`context/` 与 `subagents/`，扩展包（如 `prompts/SleepyCat/`）仅需覆写局部文件即可沿 `extends` 继承链自动回退并热重载；
   - `[thinking]` 按场景统一配置 `off/minimal/low/medium/high`（主对话默认 `low`，`active` / `multi_chat` / `sleep_consolidate` 自动升 `medium`，`skim` / `memory_consolidate` 默认 `off`），按模型族自动映射 `thinking_budget` 或 `reasoning_effort`；
   - `models.toml`（已入 `.gitignore`）独立管理各供应商密钥与定价，与行为配置和配置包彻底隔离。
   - DeepSeek Flash 直连用 `deepseek-flash`，OpenCode Zen 普通付费版用 `deepseek-v4.1-flash`。按实际扣款渠道配置单价；WebUI 金额是估算，不是供应商账单。月度硬限额的单位仍是等效 Token。
6. **内置四台 WebUI（监控台 + 配置台 + 提示词工坊 + 调试台，`katbot/webui/`）**：
   - 纯 Python 标准库 `asyncio` 实现（零新增依赖），默认监听 `127.0.0.1:3090`（内置 CSRF 与路径越界防护，推荐 SSH 端口转发访问：`ssh -L 3090:127.0.0.1:3090 ubuntu@<host>`）：
     - **监控台**：实时查看节律、日/月预算与活跃波次推演、24h 用量与思考档位成本拆解、连续心情条、交互式「投喂 Token」、短期交接与中期笔记板、会话游标与群 ROI、长期记忆浏览与同源 RAG 搜索（支持单条作废/硬删、仅清理人物记忆、一键清空全部 RAG 长期记忆与人物印象）、用户画像与 `@` 门控拆解、实时 CoT/Tool 轨迹；
     - **配置台**：热改模型路由、思考档位、预算规划、节律与行为参数（持久化至 `<data_dir>/runtime_config.toml`，不改 `models.toml`），管理脱敏可分享配置包（`configs/`），以及导出/原子还原 v3 状态包；
     - **提示词工坊（Prompt Studio）**：五层文件树在线编辑、正反向引用 DAG 与变量透视、Tools/Skills 描述精校、Subagents 管理、严格只读全量场景模拟器（草稿实时预览、Token 占比拆解与双包 Diff）；
     - **调试台（Developer Debug Console）**：基于 `console_events` 审计表与待送达队列，支持手动调心情/月额度/节律/活跃波次、触发夜间全局睡眠整理、增改删长期记忆与人物档案、分项批量清空全部 RAG 长期记忆/人物档案/待整理睡眠队列、发送可立即唤醒或撤销的 `Console Message`。
7. **源码级轻量扩展**：无需插件打包规范，继承 `Capability`（见 `katbot/capabilities/fun_dice.py`）或新增 `skills/*.md` 即可按需挂载。

---

## 快速开始

### 1. 零配置离线 CLI 仿真体验
不需要 QQ 号、也不需要 API Key，直接运行内置终端仿真器体验完整节律、三层视野、速览与交接闭环：

```bash
python -m katbot.main --sim
```

接入真实模型测试拟人度：

```bash
copy config.example.toml config.toml
copy models.example.toml models.toml
# 在 models.toml（已被 .gitignore 忽略）中填入各模型供应商的真实 API Key
python -m katbot.main --sim --config config.toml --real-llm
```

### 2. 对接 LuckyLilliaBot（OneBot v11 反向 WebSocket）
1. 安装轻量依赖（仅 `httpx` 与 `websockets`）：
   ```bash
   pip install -e .
   ```
2. 复制并编辑 `config.toml`，建议先在 `allowed_groups` 中只填一个测试群，设置 `ws_port = 8090` 与 `access_token`。
3. 在 LuckyLilliaBot 的反向 WebSocket 配置中新增一条目标指向 `ws://127.0.0.1:8090/onebot/v11/ws`（可与现有 AstrBot / NoneBot2 并行运行，互不干扰）。
4. 启动 KatBot：
   ```bash
   python -m katbot.main -c config.toml
   ```

**部署边界：** WebUI 是单人管理台，不是带登录保护的公共服务。保持 WebUI 和 OneBot 回环监听，通过 SSH 隧道访问管理台，并为 OneBot 配置令牌。只应用信任的配置包与提示词包：模板及其引用展开后的内容会发往模型供应商，不要把密钥、私有配置、日志或备份放进提示词目录。

**从 v1.16.2 升级：** 保持 `[session].rolling_compact_enabled = true` 即可采用新的多步历史策略；`compact_context_max_chars` 默认 `24000`，是压缩触发阈值，不是模型上下文硬上限。自定义提示词包若曾写“下一步只能看到 memo”，应同步更新。私有 `models.toml` 不会被示例覆盖，请按实际渠道核对价格。

### 3. 常用 CLI 管理命令（投喂 / 状态包 / 配置包 / 调试台 / 记忆）

- `list`、`profiles`、`export`、`feed`、`console` 基于 SQLite WAL 并发读写，**服务运行中可直接执行，无需停服**；
- CLI `memory clear` 与 `state import --replace` **建议先停服**（或直接使用 WebUI 内置的原子清理与状态包导入接口）；
- v3 状态包用于恢复其声明范围内的记忆与运行状态，不含原始聊天消息，迁机或升级前请另做 SQLite 整库备份并妥善保管密钥；
- 月度硬额度按本地自然月已入账等效 Token 计算，触顶后管理员唤醒也不会发起新的付费请求；如需严格账单封顶，请在供应商侧另设限额。

```bash
# 热投喂 Token（提高本日额度、小幅提升心情，下次唤醒通知 Bot；无需停服）
python -m katbot.main feed 50000 -m "晚上加个鸡腿" -c config.toml

# 导出 / 还原 v3 状态包（与 WebUI 配置台同源；不含原始消息与密钥）
python -m katbot.main state export -o katbot_state.json --include-inactive -c config.toml
python -m katbot.main state import katbot_state.json --replace -c config.toml

# 脱敏配置包管理（list / apply / export / import，零密钥并附带单耗校准先验）
python -m katbot.main config list -c config.toml
python -m katbot.main config export -o my_pack.toml -c config.toml
python -m katbot.main config import my_pack.toml --save-pack MyPack --apply -c config.toml

# 开发者调试台热干预（发 Console Message / 调心情与月额度 / 查审计日志，无需停服）
python -m katbot.main console msg "今晚重点留意测试群的反馈" -c config.toml
python -m katbot.main console mood --score 70 --notify -c config.toml
python -m katbot.main console energy --refill -c config.toml
python -m katbot.main console log -c config.toml

# 记忆与人物档案管理
python -m katbot.main memory list -c config.toml
python -m katbot.main memory profiles -c config.toml
python -m katbot.main memory consolidate -c config.toml
python -m katbot.main memory export -c config.toml -o backup.md
python -m katbot.main memory clear -c config.toml --scope memory_all --yes
```

### 4. 运行自动化测试

```bash
python -m unittest discover -s tests -v
```

---

## 如何以源码方式扩展小功能

1. 在 `katbot/capabilities/` 下新建一个 `.py` 文件，继承 `Capability`：
   - 实现 `tools(app)` 返回 `ToolSpec` 列表（设为 `core=False` 可按需挂载，不占用常驻工具槽）；
   - 可选实现 `on_message`、`build_wake_blocks`、`on_rest_tick`。
2. 在 `skills/` 下写一个带 Frontmatter 的 `.md` 文件说明触发条件与绑定工具名（也可在 WebUI 提示词工坊在线编辑并热重载），并在 `KatBotApp` 注册该 `Capability` 即可生效。
