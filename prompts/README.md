# KatBot 提示词包体系（Prompt Packs）

本目录以**“包（Pack）”**的形式组织所有提示词，让不同人格和实验配置可以像主题一样自由扩展，同时防止误删基础模板。

**隐私边界：** 模板及引用展开后的内容会发送给所配置的模型供应商。请只在包内放可以发送给模型的文本；不要放入或引用 `models.toml`、`config.toml`、API Key、私钥、聊天日志或状态备份。应用分享包前，检查提示词入口和继承配置是否指向预期的包内模板；“可分享”不代表可以安全应用陌生来源的配置。

## 目录结构
```text
prompts/
├── Basic/                    # 基础包（包含全套默认模块，作为所有扩展包的默认回退与公共零件库）
│   ├── pack.toml
│   ├── system.md             # 顶层主 System Prompt（引用 personas/persona.md 与 rules/*）
│   ├── personas/
│   │   ├── persona.md        # 基础普通群友人设
│   │   └── tone_examples.md  # 口语手感示例子部件
│   ├── rules/
│   │   ├── behavior_guidelines.md
│   │   └── security_isolation.md
│   ├── subagents/
│   │   ├── skim_chat.md      # 速览子代理提示词
│   │   └── memory_consolidate.md
│   └── runtime/
│       ├── wake_observation.md
│       ├── soft_limit_hint.md
│       └── no_tool_reminder.md
└── SleepyCat/                # 示例人格扩展包：仅覆写 personas/persona.md，其余全部自动回退到 Basic！
    ├── pack.toml
    └── personas/
        └── persona.md
```

## 如何使用与新建人格扩展包
1. **新建扩展包只需写你想改的文件**：
   - 在 `prompts/` 下新建目录（例如 `prompts/MyPersona/`）；
   - 如果只想换人设，只需放一个 `personas/persona.md`，甚至不用复制 `system.md`、`rules/`、`subagents/`、`runtime/`——未写的所有文件都会**自动回退到 `Basic` 包**！
   - 在 `config.toml` 的 `[prompts]` 中改一行 `pack = "MyPersona"` 即可切换（配合 `hot_reload = true` 无需重启）。
2. **可选 `pack.toml` 支持多级继承**：
   - 扩展包内可放 `pack.toml` 声明 `extends = "SleepyCat"`（形成 `MyPersona -> SleepyCat -> Basic` 继承链）；不写 `pack.toml` 时默认继承 `Basic`。
3. **两种引用语法**：
   - **包内覆盖引用（不带包名前缀）**：如 `{personas/persona.md}`、`{tone_examples.md}` —— 按当前激活包的继承链 `[ActivePack, ..., Basic]` 查找，因此 `Basic/system.md` 会自动拉起扩展包覆写的 `personas/persona.md`；
   - **显式跨包引用（带包名前缀）**：如 `{Basic/rules/behavior_guidelines.md}` 或 `{@Basic/personas/persona.md}` —— 直接拉取指定包里的文件，支持在扩展包同名文件中**“继承 `Basic` 原文再追加几条新规则”**（`super()` 模式）且不会触发循环引用。
4. **模板变量 `{{var}}`**：
   - 在所有 `{...}` 文件引用展开后替换，子部件同样可用（如 `{{bot_name}}`、`{{time_str}}`、`{{handoff_section}}` 等）。
