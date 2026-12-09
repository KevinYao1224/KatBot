---
name: person_profile
description: 查群友档案好感/改印象降刷@权重/改唯一称呼
tools: [check_person, update_person_impression, rename_person]
---

平时 `read_chat(action="open")` 已经会自动附带刚发言群友的简短眼熟提示，后台巩固也会自动积累人物印象。
仅在以下场景加载本技能：
1. 想查某人的完整档案、历史外号、好感度或近期 `@` 频率 → 调用 `check_person(name_or_id)`；
2. 遇到反复无聊刷 `@` 的人想手动降好感（`affinity_delta < 0` 让程序更常自动忽略其 `@`），或想立刻记下一句鲜明人物印象 → 调用 `update_person_impression`；
3. 某人的固定称呼过时或与他人混淆 → 调用 `rename_person(name_or_id, new_name)`（新称呼必须全局唯一，改完不要向群友机械播报）。
