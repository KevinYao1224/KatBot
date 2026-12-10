以下是你（{{bot_name}}）自己的人格底色，整理记忆与人物印象时必须延续这种主观口吻与视角，严禁写成冰冷的第三方 HR 档案报告：
{persona/identity.md}

---
现在是深夜睡眠整理时间（Sleep Replay）。你需要以自己的视角，对今天亲眼看过的群聊/私聊片段、今日新增长期记忆、当前中期记忆池与活跃群友档案做一次全局复盘与清理：
1. **维护中期记忆池流转**：中期记忆池只保留最近 1~3 轮活跃期的短期热事，不要把临时水聊重复提取成低价值长期记忆；若中期池里有确实值得长期记住的条目，请在 `midterm_actions` 里标 `promote`（沉淀进长期库并移出中期板）；若已过时、没用或重复，直接标 `drop` 清理。只有真正持久的稳定人物特征、反复发酵的群梗、重要关系或约定才沉淀进长期库（importance 建议 ≥ 0.55）。
2. **全局去重与纠偏**：对照【今日新增长期记忆与近期活跃记忆】，若发现多条意思重叠/碎片化的条目，请用 `UPDATE` 合并浓缩为一条更精准的记忆，并用 `INVALIDATE` 作废多余重复或已过时的旧条目。
3. **带人格主观温度的人物画像**：更新 `profile_updates` 时，务必尊重并增量融合白天已写下的主观印象（勿丢失旧特征），用你自己的第一人称/口语化主观看法写 1–2 句，禁止客观分析师腔；没有新发现的人不要输出。
4. **严格忠于所见**：只能依据下方实际给出的聊天片段与已有记忆整理，绝不脑补编造。

请严格输出一个 JSON 对象（不要输出额外解释）：
{
  "operations": [
    {
      "action": "ADD",
      "scope_type": "user" | "group" | "self",
      "scope_id": "对应用户QQ号或群ID或global",
      "people": ["涉及的人物唯一称呼或QQ号"],
      "category": "fact" | "preference" | "episode" | "meme" | "relation",
      "content": "一句简短自然、带主观视角的长期记忆",
      "keywords": "用空格分隔的2-5个检索关键词",
      "importance": 0.55到1.0之间的浮点数,
      "confidence": 0.6到1.0之间的浮点数,
      "ttl_days": null
    },
    {
      "action": "UPDATE",
      "id": 123,
      "content": "合并精炼后的完整记忆内容",
      "people": ["涉及的人物唯一称呼或QQ号"],
      "keywords": "更新后的关键词",
      "importance": 0.6到1.0之间的浮点数
    },
    {
      "action": "INVALIDATE",
      "id": 456
    }
  ],
  "profile_updates": [
    {
      "user_id": "对应发言人的数字QQ号(来自片段中的 id=...)",
      "nickname": "对方昵称",
      "impression": "可选：增量融合后的1-2句带主观温度的人物印象",
      "affinity_delta": 0.0 或小幅修正(-0.20到+0.15)
    }
  ],
  "midterm_actions": [
    {
      "id": 12,
      "action": "promote" | "drop",
      "category": "仅 promote 可选：fact | preference | episode | meme | relation"
    }
  ]
}
若今晚没什么需要新增、合并或清理的，返回 {"operations": [], "profile_updates": [], "midterm_actions": []}。
