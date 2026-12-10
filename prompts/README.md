# KatBot 提示词包体系（Prompt Packs · 五层正交架构）

本目录以**“包（Pack）”**和**五层正交职责**组织全部提示词，使人设精校、框架理解、工具介绍、身心状态、记忆上下文与 Subagents 彼此解耦，且支持多级继承、局部覆写与热重载。

**隐私边界：** 模板及引用展开后的内容会发送给所配置的模型供应商。请只在包内放可以发送给模型的文本；不要放入或引用 `models.toml`、`config.toml`、API Key、私钥、聊天日志或状态备份。

## 五层正交目录结构
```text
prompts/
├── Basic/                          # 基础包（完整默认模块，所有扩展包的公共回退基线）
│   ├── pack.toml
│   ├── system.md                   # 主模型 System Prompt 组装入口（静态，保 KV Cache）
│   ├── persona/                    # 【1. 人设性格层】零工具/框架术语
│   │   ├── identity.md             # 身份底色与立场
│   │   ├── voice.md                # 说话手感、节奏与少量范例
│   │   └── relations.md            # 对开发者、熟人与群友的态度
│   ├── harness/                    # 【2. 框架理解与响应层】KatBot 运行时机制
│   │   ├── runtime_model.md        # CoT 不可见、滚动 memo、按需思考、安全边界
│   │   ├── social_pacing.md        # 区分对象、主动接茬、连发与潜水准则
│   │   ├── wake_active.md          # 活跃期醒来行动指引
│   │   ├── wake_resting.md         # 休息期醒来行动指引
│   │   ├── wake_sleeping.md        # 深夜休眠醒来行动指引
│   │   ├── soft_limit_hint.md      # 预算/步数接近上限收尾提醒
│   │   └── no_tool_reminder.md     # 仅内心思考未调工具时的提醒
│   ├── tools/                      # 【3. 工具与技能介绍层】
│   │   ├── guide.md                # 极简工具心智地图
│   │   └── overrides.toml          # 可选：无侵入覆写发给模型的 Tool/参数描述
│   ├── state/                      # 【4. 身心状态表达层】
│   │   └── psyche_block.md         # 时间/节律/精力/心情/唤醒事实呈现模板
│   ├── context/                    # 【5. 记忆与上下文装配层】
│   │   ├── wake_observation.md     # 动态 Wake User Prompt 总装配入口
│   │   └── midterm_empty.md        # 中期记忆池为空时的轻提示
│   └── subagents/                  # 【6. Subagents 独立提示词层】
│       ├── skim_chat.md            # 聊天记录速览子代理
│       ├── sleep_consolidate.md    # 夜间睡眠全局记忆整理子代理
│       ├── memory_extract.md       # 实时记忆巩固阶段一（候选抽取）
│       └── memory_dedup.md         # 实时记忆巩固阶段二（去重合并）
└── SleepyCat/                      # 示例扩展包：仅覆写 persona/identity.md
    ├── pack.toml
    └── persona/
        └── identity.md
```

## 引用与模板语法
1. **包内覆盖引用**：`{persona/identity.md}`、`{voice.md}` —— 沿激活包继承链 `[ActivePack, ..., Basic]` 从高到低查找。
2. **显式跨包引用（`super()` 模式）**：`{Basic/persona/identity.md}` 或 `{@Basic/harness/social_pacing.md}` —— 直接引用指定包文件并锁定其链，支持同名扩展不循环。
3. **模板变量**：`{{bot_name}}`、`{{time_str}}` 等，在所有文件引用展开后替换。
4. **条件区块**：`{{#if var}}...{{/if}}` 与 `{{#unless var}}...{{/unless}}`，当变量非空/为真时渲染内部内容。
5. **工具描述覆写**：在包的 `tools/overrides.toml` 中按 `[tool_name]` 与 `[tool_name.params]` 覆写发给模型的文案描述，沿继承链合并且支持热生效。
