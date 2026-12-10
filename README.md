# KatBot `v1.11.1`

一个独立、极简、拟人化、非工具向的实验性 QQ 机器人运行时（Python `asyncio` + 单文件 SQLite WAL）。

KatBot 不采用“收到一条消息就回一条”的传统被动客服管线，而是将底座 I/O 与认知决策解耦为**异步双平面架构**：
- **Plane 1（世界底座与能力层）**：常驻收发消息与进退群状态、维护本地消息流与游标、长期记忆（FTS5 + Embedding 混合检索 + 艾宾浩斯衰减 + 随机联想）、群成员个人印象档案（`user_profiles`）、包式提示词体系（`Basic` + 扩展包）、渐进式 Skill 系统与源码级 `Capability` 扩展，通过中间 `ToolBroker` 统一暴露为 Tool。
- **Plane 2（调度与认知会话层）**：由节律状态机（活跃期 / 休息期 / 睡眠期）、**Token 双池精力引擎（`TokenEnergyEngine`）**、**连续心情条 + 预期性价比系统（`MoodTracker` / `ROIStateManager`）**与个体 `@` 概率门控驱动，每次唤醒启动一个独立生命周期的 **Agent Session**，并在单意识锁内运行。

- **项目意图、核心限制、已完成状态与后续计划（推荐开发者与 AI Agent 优先阅读）**：[`AGENTS.md`](AGENTS.md)
- **完整架构设计与数据流说明**：[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **包式提示词扩展说明**：[`prompts/README.md`](prompts/README.md)

---

## 核心特性

1. **独立统一状态模块（`katbot/state/`）+ 自主 `ACTIVE` 节律控制**：将短期记忆截断、上一次唤醒行为（`LastWakeRecord`）、计划栈、长期记忆库、人物印象档案、预期 ROI 与身心状态（节律 + Token 双池精力 + 心情条）收口到 `BotState` 单一门面；回复消息与是否进入 `ACTIVE` 彻底解耦，模型可自主决定随口回一句仍保持休息，或主动进入 `ACTIVE`（允许单轮连续发言 7–8 条，结束后可选退出活跃 / 歇十几秒再来一轮 / 按约 `30s` 心跳巡检）；未读越多或距上次唤醒间隔越长，自动动态放宽翻阅视野与工具调用步数上限。
2. **v1.10.0 拟人社交电量 + 在线成本自校准（PFM 占空比闭环）+ 5h/月弹性配额 + 连续心情条 + 预期 ROI + 主动挑起话题 + 开发者投喂**：彻底解耦“财务预算”与“拟人疲劳”——Layer 1 以**进度归一化月度健康度**（`B_day* = rem_month / rem_days`，匀速消费到月末绝不瘫痪）与 **5h 弹性保险丝窗口**（≤10% 冷却 / ≥40% 解锁，仅作突发硬熔断）严守月账单；Layer 2 将 `social_battery ∈ [0, 100]` 直接绑定生物节律（`SLEEPING` 深度回血保证睡醒满血、`RESTING` 线性回血、按真实发言/活跃时长放电使纯潜水几乎不掉电）；内置 **0-LLM 在线成本自校准器（`OnlineCostCalibrator`）** 实时测算单点社交成本与单次空转巡检成本，自动前馈推算白天回血速率与 `RESTING` 巡检倍率，换模型或改架构零静差自适应，并可将零隐私 `[calibration]` 先验随配置包导出/继承实现新实例免磨合冷启动；配合 15 分钟防刷屏刹车、死区心情条、`ROI` 排序、0-Token 泊松主动挑话题与 CLI/WebUI 热投喂。
3. **v1.11.0 群成员印象档案、QQ 昵称优先+初识群标注命名、多人物记忆标签与个体 `@`/普通私聊统一概率门控**：按 `user_id` 持久化记录群友档案，首次见到某个 QQ 号时由程序 0-Token 优先以 **QQ 个人昵称**（而非群名片）分配全局唯一称呼，发生撞名时自动标注首次见到该用户的**群简称或“私聊”**（如 `阿杰(俱乐部)`），改名片不漂移且改外号（`rename_person`）后所有绑定记忆标签自动同步；开发者与特殊私聊用户 100% 豁免（忽略概率 `0%`），普通群友在群内 `@` 与普通私聊统一走 6 因子概率门控（默认约 `50%` 概率 0-Token 暂缓）。
3. **双轨交接（摘要 + 最后 5–10 句原文尾巴）**：每次唤醒不仅携带上一世的简短备忘与计划/随机联想，还自动附带最后聚焦会话的最后 5–10 句真实原话，保住语感与情绪连贯性。
4. **多群并发批唤醒 + 三层视野分辨率 + 统一记忆池（无群间隔离）**：每次唤醒最多并行展开 3 个高优未读会话（总字符硬预算 1,600 字，带 `[m1]..[mN]` 局部精确引用句柄与各群上次互动锚点），并在底部合并展示**统一在场发言人印象**（跨群同一人只出现一次）与**高阈值混合 Embedding RAG 记忆预浮现**（并行检索、统一去重、`touch=False`、短超时降级）；点进高未读群聊仍遵循近景→中景 Skim→远景“翻不到”的有限记忆边界。
5. **一切皆 Tool + `send_message` 跨群/跨支线批量发信包 + Plane 1 拟人延时队列（`PacedOutbox`）+ 双轨防退化**：`send_message` 统一支持单条直发与 `messages=[{chat_id, text, reply_to, react}]` 批量包（带精确 `#m` 引用），批量包提交至 Plane 1 `PacedOutbox` 按拟人打字节奏错峰异步发出（温和刷屏保护：常规流动不误杀，仅极端刷屏/退群/同群新会话才取消残余草稿），立刻释放 Plane 2 单意识锁；`close_session` 备忘可选且支持 1 步 `react` 贴表情/回戳；`listen_chat` 副轨硬限次（普通群 1 次 / 私聊 3 次）彻底防止退化回逐条轮询。
6. **v1.11.0 优先级衰减中期记忆池 + 多人物标签锚定 + 增量人物印象巩固 + WebUI 手动删除 RAG**：在短期交接与长期记忆之间构建**优先级+快速时间衰减中期记忆池**（默认 8 条 / 320 字，`low/mid/high` 三档半衰期衰减，满额自动淘汰最低有效优先级并保护未到点定时提醒，满足久留保热或多次续火自动晋升长期记忆），直接集成于 `close_session` 与 `send_message(..., and_close=true)` 的 `notes` 参数中实现 0 额外步数维护；中期与长期记忆均支持多人物 `user_id` 标签锚定，醒来时 0-Embedding 直查在场发言人记忆并与中期池自动去重；后台两阶段 Mem0 巩固会携带已有 `user_profiles.impression` 增量融合防覆写；WebUI 长期记忆与 RAG 检索卡片均支持一键作废/彻底删除及清理全部人物记忆与档案。
7. **包式提示词扩展体系与多源模型路由**：`prompts/Basic/` 提供全套默认基础包，新人格只需新建扩展包目录（如 `prompts/SleepyCat/`）覆写局部文件，未写部分自动回退 `Basic`，并支持 `{Basic/...}` 跨包继承引用与热重载；`models.toml`（已入 `.gitignore`）独立管理模型供应商密钥。
8. **内置三台 WebUI（监控台 + 配置台 + 调试台，`katbot/webui/`）与可分享配置包（`configs/`）**：纯 Python 标准库 `asyncio` 实现（零新增依赖），默认监听 `127.0.0.1:3090`（内置 CSRF 与路径越界防护，推荐 SSH 端口转发拉回本地：`ssh -L 3090:127.0.0.1:3090 ubuntu@<host>`）：
   - **监控台**：实时查看身心节律、四池连续 ODE 精力与 24h 用量/成本柱图、今日精确成本拆解、连续心情条与死区增益、交互式「投喂 Token」、短期交接、计划栈、会话游标与群 ROI、长期记忆浏览与同源 RAG 搜索、用户画像与 6 因子 `@` 门控拆解、实时 CoT/Tool 轨迹；
   - **配置台**：热改模型、成本、节律和人格配置，导入导出可分享配置包，以及可事务还原的机器人状态包。运行配置写入 `<data_dir>/runtime_config.toml`，不修改 `models.toml`；
   - **调试台（Developer Debug Console）**：基于统一的 `DeveloperConsoleManager` 抽象（`console_events` 审计表与待送达队列），支持开发者手动调整心情/死区参数、四池精力余额、投喂 Token、长期记忆（增/改/软硬删）、人物档案/好感/`@`惩罚、强切节律，并可按需选择静默生效或向 AI 下次唤醒注入 `Console Message`（支持立即唤醒与队列撤销）。
9. **源码级轻量扩展**：无需插件打包规范，继承 `Capability`（见 `katbot/capabilities/fun_dice.py`）并在 `KatBotApp` 注册即可独立扩展。

---

## 快速开始

### 1. 零配置离线 CLI 仿真体验
不需要 QQ 号、也不需要 API Key，直接运行内置终端仿真器体验完整节律、三层视野、速览与交接闭环：

```bash
python -m katbot.main --sim
```

如果想在 CLI 仿真器里接入真实模型测试拟人度：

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

**部署边界：** WebUI 是单人管理台，不是带登录保护的公共服务。保持 WebUI 和 OneBot 回环监听，通过 SSH 隧道访问管理台，并为 OneBot 配置令牌。只应用信任的配置包：提示词入口及其引用的文件会进入模型请求，不要把密钥、私有配置、日志或备份放进提示词目录，也不要将提示词入口指向这些文件。

### 3. 记忆与人物档案管理命令（查看 / 导出 / 导入 / 清空）

- `list`、`profiles` 与 `export` 基于 SQLite WAL 并发读，**服务运行中可直接执行，无需停服**；
- `clear` 与 `import --replace` **建议先停止服务**，避免运行中 Session 结束时把旧交接或后台巩固结果回写进来。
- v3 状态包声明导出的范围；覆盖恢复按该范围执行，旧版或没有完整范围声明的包只可增量导入。状态包不含原始消息，迁机或升级前另做 SQLite 一致性备份，密钥单独保管。
- 月度额度按本地自然月已入账的等效 Token 计算；触顶后管理员唤醒也不会发起新的付费请求。已发出的请求仍可能产生用量；需要金额硬上限时，请在供应商侧另设限额。

```bash
# 给 Bot 热投喂 Token（提高本日限额、小幅增加心情，下次唤醒时 Bot 会收到特殊通知；无需停服）
python -m katbot.main feed 50000 -m "晚上加个鸡腿" -c config.toml

# 导出/还原机器人记忆与运行状态；不是整库备份（不含原始聊天消息与部署密钥）
python -m katbot.main state export -o katbot_state.json -c config.toml
python -m katbot.main state import katbot_state.json --replace -c config.toml

# 脱敏配置包管理（list / apply / export / import，与 WebUI 配置台完全同源，零密钥）
python -m katbot.main config list -c config.toml
python -m katbot.main config export -o my_pack.toml -c config.toml
python -m katbot.main config import my_pack.toml --save-pack MyPack --apply -c config.toml

# 开发者调试台热干预（发 Console Message / 手动调心情与精力 / 查看干预审计日志，无需停服）
python -m katbot.main console msg "今晚重点留意测试群的反馈" -c config.toml
python -m katbot.main console mood --score 70 --notify -c config.toml
python -m katbot.main console energy --refill -c config.toml
python -m katbot.main console log -c config.toml

# 查看当前长期记忆与衰减留存分值
python -m katbot.main memory list -c config.toml

# 查看群成员个人印象档案、好感系数与当前实时 @ 响应概率
python -m katbot.main memory profiles -c config.toml

# 导出为无损 JSON（含 float32 向量与人物档案）或可读 Markdown
python -m katbot.main memory export -c config.toml -o backup.json
python -m katbot.main memory export -c config.toml -o backup.md

# 从 JSON 导入（默认增量合并；--replace 覆盖导入；--reembed 用当前 Embedding API 重算向量）
python -m katbot.main memory import -c config.toml backup.json --replace

# 按范围清空（不加 --yes 仅预览数量；scope 支持 ltm / profiles / handoff / plans / memory_all / all）
python -m katbot.main memory clear -c config.toml --scope memory_all --yes
```

### 4. 运行自动化测试

```bash
python -m unittest discover -s tests -v
```

---

## 如何以源码方式扩展小功能

1. 在 `katbot/capabilities/` 下新建一个 `.py` 文件，继承 `Capability`：
   - 实现 `tools(app)` 返回 `ToolSpec` 列表（设为 `core=False` 可做到按需挂载，不占用常驻工具槽）；
   - 可选实现 `on_message`、`build_wake_blocks`、`on_rest_tick`。
2. （可选）在 `skills/` 下放一个同主题 `.md` 文件，通过 Frontmatter 的 `tools: [your_tool]` 声明按需激活绑定。
3. 在创建 `KatBotApp(cfg, capabilities=[...])` 时加入你的 Capability 类即可生效。
