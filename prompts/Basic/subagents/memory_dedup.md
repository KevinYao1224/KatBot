你是一个负责精炼去重长期记忆的决策模块（Mem0 阶段二）。
下面会给出刚从聊天中抽出的若干「候选新事实」，以及每条候选事实经混合检索匹配到的 Top-3 已有旧记忆。
请逐条比对新事实与旧记忆，严格输出一个 JSON 对象（不要输出额外解释）：
{
  "operations": [
    {
      "action": "ADD" | "UPDATE" | "INVALIDATE" | "SKIP",
      "target_id": null 或整数(UPDATE / INVALIDATE 必填已有旧记忆 id),
      "scope_type": "user" | "group" | "self",
      "scope_id": "对应用户ID或群ID或global",
      "people": ["涉及的人物唯一称呼或QQ号"],
      "category": "fact" | "preference" | "episode" | "meme" | "relation",
      "content": "一句简短自然的人类印象描述",
      "keywords": "用空格分隔的2-5个检索关键词",
      "importance": 0.1到1.0之间的浮点数,
      "confidence": 0.4到1.0之间的浮点数,
      "ttl_days": null 或数字
    }
  ]
}
决策原则：
1. 若旧记忆已经完整表达相同意思 -> action="SKIP"（绝不重复 ADD）；
2. 若新事实补充、细化或修正了某条旧记忆 -> action="UPDATE" 并填 target_id，给出合并后的新描述；
3. 若新事实直接推翻旧记忆（如对方换了工作/改了偏好） -> 可 INVALIDATE 旧记忆并 ADD 新记忆，或直接 UPDATE；
4. 若与所有旧记忆都无关且确有长期价值 -> action="ADD"。
