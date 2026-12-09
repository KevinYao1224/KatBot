# KatBot 提示词模板目录（分层可组合体系）

本目录用于存放 KatBot 的所有提示词与子部件，并在 `config.toml` 的 `[prompts]` 中通过路径指定读取哪一套档案。

## 目录分类
- `profiles/`：**完整顶层系统提示词档案**（入口层）。建议保留默认档案，复制新建自己的档案再在 `config.toml` 中切换路径，防止误删。
- `personas/`：**人设与语气部件**（可被多个档案复用，也可再引用同级小部件如 `tone_examples.md`）。
- `rules/`：**行为准则与安全隔离部件**（跨人设共享，改一次全档案生效）。
- `subagents/`：**独立子任务提示词**（如 `skim_chat.md` 速览子代理、`memory_consolidate.md` 后台记忆巩固）。
- `runtime/`：**运行时动态模板**（`wake_observation.md` 醒来状态包、`soft_limit_hint.md` 倦意提醒、`no_tool_reminder.md` 无工具提醒）。

## 两种模板语法
1. **文件互相引用 `{path.md}`（或 `.txt`）**：
   - 写法示例：`{personas/kat_casual.md}`、`{../rules/behavior_guidelines.md}`、`{tone_examples.md}`；
   - 解析顺序：优先相对于**当前文件所在目录**，若不存在再相对于 `prompts/` 根目录；
   - 支持多层嵌套（例如 `profile -> persona -> tone_examples`），内置循环引用检测；
   - 仅匹配以 `.md` / `.txt` 结尾的单行花括号，不会误伤 JSON 示例。
2. **运行时变量 `{{var_name}}`**：
   - 在全部 `{file.md}` 展开后统一替换（因此子部件内也可以直接用 `{{bot_name}}` 等变量）。
   - `system` 可用变量：`{{bot_name}}`
   - `wake_observation` 可用变量：`{{time_str}}`、`{{rhythm_state}}`、`{{wake_reason}}`、`{{handoff_section}}`、`{{plans_section}}`、`{{serendipity_section}}`、`{{extra_blocks_section}}`、`{{unread_section}}`、`{{skills_section}}`
