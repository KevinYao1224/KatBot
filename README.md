# KatBot `v1.0.0`

一个独立、极简、拟人化、非工具向的实验性 QQ 机器人运行时（Python `asyncio` + 单文件 SQLite WAL）。

KatBot 不采用“收到一条消息就回一条”的传统被动客服管线，而是将底座 I/O 与认知决策解耦为**异步双平面架构**：
- **Plane 1（世界底座与能力层）**：常驻收发消息与进退群状态、维护本地消息流与游标、长期记忆（FTS5 + Embedding 混合检索 + 艾宾浩斯衰减 + 随机联想）、包式提示词体系（`Basic` + 扩展包）、渐进式 Skill 系统与源码级 `Capability` 扩展，通过中间 `ToolBroker` 统一暴露为 Tool。
- **Plane 2（调度与认知会话层）**：由节律状态机（活跃期 / 休息期 / 睡眠期）与异步事件触发器驱动，每次唤醒启动一个独立生命周期的 **Agent Session**，并在单意识锁内运行。

- **项目意图、核心限制、已完成状态与后续计划（推荐开发者与 AI Agent 优先阅读）**：[`AGENTS.md`](AGENTS.md)
- **完整架构设计与数据流说明**：[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **包式提示词扩展说明**：[`prompts/README.md`](prompts/README.md)

---

## 核心特性

1. **节律驱动 + 异步蓄水池**：普通消息静默入池，仅 `@Bot` / 管理员 / 特殊私聊 / 计划到点直接唤醒；大幅削减无效调用，把预算集中在少量高质量思考回合。
2. **双轨交接（摘要 + 最后 5–10 句原文尾巴）**：每次唤醒不仅携带上一世的简短备忘与计划/随机联想，还自动附带最后聚焦会话的最后 5–10 句真实原话，保住语感与情绪连贯性。
3. **三层视野分辨率（近景原文 → 中景 Skim Subagent 速览 → 远景“翻不到”）**：点进高未读群聊默认只看底部最新 8 条；通过相对视口翻屏（`scroll_up`）和独立轻量模型速览（`skim_chat`）控制注意力负载，远古消息直接硬截断模拟真实遗忘。
4. **一切皆 Tool + `listen_chat` 连续专注对话**：普通思考文本仅作为内部 CoT 日志，不会直接发到 QQ；发消息（`send_message`）、潜水（不发直接 `close_session`）、以及停在同群连续收发（`listen_chat`）统一在单一 Agent Loop 内完成。
5. **所见即所记 + 混合召回**：后台异步长期记忆巩固仅处理机器人本轮实际阅读或速览过的消息区间；检索支持 **SQLite FTS5 + 可选远程 Embedding（内存余弦相似度 RRF 融合）**，未配置或接口超时自动静默降级为纯 FTS5。
6. **包式提示词扩展体系与多源模型路由**：`prompts/Basic/` 提供全套默认基础包，新人格只需新建扩展包目录（如 `prompts/SleepyCat/`）覆写局部文件，未写部分自动回退 `Basic`，并支持 `{Basic/...}` 跨包继承引用与热重载；`models.toml`（已入 `.gitignore`）独立管理模型供应商密钥。
7. **源码级轻量扩展**：无需插件打包规范，继承 `Capability`（见 `katbot/capabilities/fun_dice.py`）并在 `KatBotApp` 注册即可独立扩展。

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

### 3. 记忆管理命令（查看 / 导出 / 导入 / 清空）

- `list` 与 `export` 基于 SQLite WAL 并发读，**服务运行中可直接执行，无需停服**；
- `clear` 与 `import --replace` **建议先停止服务**，避免运行中 Session 结束时把旧交接或后台巩固结果回写进来。

```bash
# 查看当前长期记忆与衰减留存分值
python -m katbot.main memory list -c config.toml

# 导出为无损 JSON（含 float32 向量）或可读 Markdown
python -m katbot.main memory export -c config.toml -o backup.json
python -m katbot.main memory export -c config.toml -o backup.md

# 从 JSON 导入（默认增量合并；--replace 覆盖导入；--reembed 用当前 Embedding API 重算向量）
python -m katbot.main memory import -c config.toml backup.json --replace

# 按范围清空（不加 --yes 仅预览数量；scope 支持 ltm / handoff / plans / memory_all / all）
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
