"""KatBot 记忆系统管理器。

职责覆盖四大块：
1. 短期交接（Handoff）：保存/加载宏观交接备忘 + 自动提取最后聚焦会话的 5-10 句原文尾巴；
2. 长期记忆检索（Recall）：SQLite FTS5 检索 + 艾宾浩斯衰减评分 + 访问强化；
3. 随机联想（Serendipity）：纯代码加权随机抽样沉睡记忆，零额外 LLM 成本制造活人感；
4. 后台异步巩固（Consolidation）：严格遵循“所见即所记”原则，仅从本轮 Session 实际观察过的
   消息区间提取长期事实，并执行 ADD / UPDATE / INVALIDATE 合并与周期衰减归档。
"""

from __future__ import annotations

import json
import logging
import math
import random
import re
import time
from typing import TYPE_CHECKING, Any

from ..config import BotIdentityConfig, HorizonConfig, MemoryConfig
from ..llm.base import BaseLLMClient
from ..store.db import KatBotDB, unpack_embedding
from ..store.models import HandoffState, MemoryItem, ObservedSpan, SessionClosedEvent
from ..utils import format_relative_time

if TYPE_CHECKING:
    from ..prompts.manager import PromptManager
    from .profiles import UserProfileManager

logger = logging.getLogger(__name__)

_CONSOLIDATION_SYSTEM_PROMPT = """你是一个负责帮拟人聊天机器人整理长期记忆的后台整理模块。
请阅读机器人刚才亲眼看过的一段聊天片段，以及与之相关的少量旧记忆。
仅提取真正有长期保留价值的信息（人物性格/偏好、称呼习惯、群梗、重要事件、明确约定）。
寒暄、一次性废话、毫无意义的表情刷屏请直接忽略，不要强行提取。

请严格输出一个 JSON 对象，格式如下（不要输出任何额外解释）：
{
  "operations": [
    {
      "action": "ADD" | "UPDATE" | "INVALIDATE",
      "target_id": null 或整数(仅 UPDATE / INVALIDATE 时必填),
      "scope_type": "user" | "group" | "self",
      "scope_id": "对应用户ID或群ID或global",
      "category": "fact" | "preference" | "episode" | "meme" | "relation",
      "content": "一句简短自然的人类印象描述",
      "keywords": "用空格分隔的2-5个检索关键词",
      "importance": 0.1到1.0之间的浮点数,
      "confidence": 0.4到1.0之间的浮点数,
      "ttl_days": null 或数字(若是临时事件如生病/出差可填3-7天)
    }
  ]
}
如果没有任何值得长期记住的内容，返回 {"operations": []}。
"""

_JSON_BLOCK_RE = re.compile(r"\{[\s\S]*\}")


def _cosine_similarity(vec_a: list[float], vec_b: Any) -> float:
    """纯 Python 余弦相似度计算（零 numpy 依赖）。"""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    return (dot / denom) if denom > 1e-12 else 0.0


class MemoryManager:
    """记忆系统核心管理器（隶属 Plane 1）。"""

    def __init__(
        self,
        db: KatBotDB,
        llm: BaseLLMClient,
        mem_cfg: MemoryConfig,
        horizon_cfg: HorizonConfig,
        prompts: PromptManager | None = None,
        bot_cfg: BotIdentityConfig | None = None,
        profiles: UserProfileManager | None = None,
    ) -> None:
        self._db = db
        self._llm = llm
        self._cfg = mem_cfg
        self._horizon = horizon_cfg
        self._prompts = prompts
        self._bot_cfg = bot_cfg
        self._profiles = profiles

    # ------------------------------------------------------------------
    # 1. 短期交接（Handoff Memo + 最后 5-10 句直接原文引用）
    # ------------------------------------------------------------------

    def load_handoff(self) -> HandoffState:
        return self._db.load_handoff()

    def build_and_save_handoff(
        self,
        *,
        short_term_memo: str,
        mood: str,
        last_focus_chat_id: str | None,
    ) -> HandoffState:
        """Session 关闭时同步构建交接包：自动附带最后聚焦会话的 5-10 句原话。"""
        tail_records: list[dict[str, Any]] = []
        focus_name = ""

        if last_focus_chat_id:
            chat_info = self._db.get_chat(last_focus_chat_id)
            focus_name = chat_info.name if chat_info else last_focus_chat_id
            latest_msgs = self._db.get_latest_messages(
                last_focus_chat_id, self._horizon.handoff_tail_count
            )
            for m in latest_msgs:
                if m.is_self:
                    sender = "你"
                elif self._profiles is not None:
                    sender = self._profiles.format_speaker_label(m.sender_id, m.sender_name)
                elif self._bot_cfg is not None:
                    sender = self._bot_cfg.format_sender_label(m.sender_id, m.sender_name)
                else:
                    sender = m.sender_name
                tail_records.append(
                    {
                        "sender": sender,
                        "is_self": m.is_self,
                        "content": m.content,
                        "created_at": m.created_at,
                    }
                )

        handoff = HandoffState(
            short_term_memo=short_term_memo.strip(),
            mood=mood.strip() or "平静",
            last_focus_chat_id=last_focus_chat_id,
            last_focus_chat_name=focus_name,
            verbatim_tail=tail_records,
            updated_at=time.time(),
        )
        self._db.save_handoff(handoff)
        return handoff

    # ------------------------------------------------------------------
    # 2. 长期记忆检索（FTS5 + 内存余弦相似度 RRF 融合 + 衰减评分 + 访问强化）
    # ------------------------------------------------------------------

    async def _safe_embed_one(self, text: str) -> list[float] | None:
        cleaned = (text or "").strip()
        if not cleaned:
            return None
        try:
            vecs = await self._llm.embed([cleaned])
            if vecs and len(vecs) == 1 and vecs[0]:
                return vecs[0]
        except Exception as exc:
            logger.warning("单条文本向量化异常，已静默降级: %s", exc)
        return None

    def compute_retention(self, item: MemoryItem, now: float | None = None) -> float:
        """计算单条记忆当前的有效留存强度（艾宾浩斯半衰期 + 访问强化）。"""
        current = now if now is not None else time.time()
        age_days = max(0.0, (current - item.last_accessed_at) / 86400.0)
        # 偏好/关系/群梗半衰期更长，临时情景衰减更快
        type_mult = {
            "relation": 2.5,
            "preference": 2.0,
            "meme": 1.6,
            "fact": 1.4,
            "episode": 0.8,
        }.get(item.category, 1.0)
        tau = max(1.0, self._cfg.default_half_life_days * type_mult)
        reinforcement = 1.0 + 0.5 * math.log1p(max(0, item.access_count))
        decay = math.exp(-age_days / (tau * reinforcement))
        return item.importance * decay

    async def recall(
        self,
        query: str,
        *,
        top_k: int | None = None,
    ) -> list[MemoryItem]:
        """混合检索长期记忆：FTS5 + 内存余弦向量 RRF 融合 + 艾宾浩斯衰减。

        未配置 Embedding API 或接口超时出错时，自动静默降级为纯 FTS5 + 衰减排序。
        """
        limit = top_k if top_k is not None else self._cfg.recall_default_top_k
        pool_k = max(limit * 4, 24)
        fts_hits = self._db.search_memories_fts(query, limit=pool_k)

        # 尝试走远程 Embedding 做语义召回（失败或未配时返回 None）
        vec_hits: list[tuple[MemoryItem, float]] = []
        q_vec = await self._safe_embed_one(query)
        if q_vec is not None:
            raw_embs = self._db.list_active_memory_embeddings(limit=2000)
            scored_vecs: list[tuple[float, MemoryItem]] = []
            for item, blob in raw_embs:
                sim = _cosine_similarity(q_vec, unpack_embedding(blob))
                if sim > 0.15:
                    scored_vecs.append((sim, item))
            scored_vecs.sort(key=lambda pair: pair[0], reverse=True)
            vec_hits = [(item, sim) for sim, item in scored_vecs[:pool_k]]

        if not fts_hits and not vec_hits:
            return []

        now = time.time()
        scored: list[tuple[float, MemoryItem]] = []

        if vec_hits:
            # RRF 融合：兼顾字面精准命中与同义语义泛化
            rrf_k = 60.0
            by_id: dict[int, MemoryItem] = {}
            rrf_scores: dict[int, float] = {}
            for rank, (item, _) in enumerate(fts_hits, start=1):
                by_id[item.id] = item
                rrf_scores[item.id] = rrf_scores.get(item.id, 0.0) + 1.0 / (rrf_k + rank)
            for rank, (item, _) in enumerate(vec_hits, start=1):
                by_id[item.id] = item
                rrf_scores[item.id] = rrf_scores.get(item.id, 0.0) + 1.2 / (rrf_k + rank)

            max_rrf = max(rrf_scores.values()) or 1.0
            for mid, raw_rrf in rrf_scores.items():
                item = by_id[mid]
                norm_rel = raw_rrf / max_rrf
                retention = self.compute_retention(item, now)
                scored.append((0.68 * norm_rel + 0.32 * retention, item))
        else:
            # 纯 FTS5 降级路径
            for item, rel in fts_hits:
                retention = self.compute_retention(item, now)
                scored.append((0.65 * rel + 0.35 * retention, item))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        picked = [item for _, item in scored[:limit]]
        self._db.touch_memories([m.id for m in picked])
        return picked

    def format_memories_as_impressions(
        self, items: list[MemoryItem], now: float | None = None
    ) -> str:
        """将结构化记忆翻译为去数据库味的人类模糊印象（带相对时间与确定度）。"""
        if not items:
            return "脑子里搜了一圈，暂时没想起相关的事。"
        current = now if now is not None else time.time()
        lines: list[str] = []
        for m in items:
            rel_time = format_relative_time(m.created_at, current)
            certainty = "印象很深" if m.confidence >= 0.75 else "隐约记得"
            scope_label = {
                "private": "私聊",
                "group": "群聊",
                "user": "人物印象",
                "self": "自己",
            }.get(m.scope_type, m.scope_type)
            lines.append(f"- ({rel_time}·{scope_label}·{certainty}) {m.content}")
        return "\n".join(lines)

    def note_impression(
        self,
        *,
        content: str,
        scope_type: str = "self",
        scope_id: str = "global",
        category: str = "fact",
        keywords: str = "",
        importance: float = 0.6,
        confidence: float = 0.85,
        ttl_days: float | None = None,
        embedding: list[float] | None = None,
    ) -> MemoryItem:
        """同步写入一条长期记忆（可选携带已计算好的 embedding 向量）。"""
        now = time.time()
        expires_at = (now + ttl_days * 86400.0) if ttl_days and ttl_days > 0 else None
        item = MemoryItem(
            scope_type=scope_type,
            scope_id=scope_id,
            category=category,
            content=content.strip(),
            keywords=keywords.strip(),
            importance=max(0.1, min(1.0, importance)),
            confidence=max(0.2, min(1.0, confidence)),
            created_at=now,
            last_accessed_at=now,
            expires_at=expires_at,
            status="active",
        )
        return self._db.add_memory(item, embedding=embedding)

    async def anote_impression(
        self,
        *,
        content: str,
        scope_type: str = "self",
        scope_id: str = "global",
        category: str = "fact",
        keywords: str = "",
        importance: float = 0.6,
        confidence: float = 0.85,
        ttl_days: float | None = None,
    ) -> MemoryItem:
        """异步写入长期记忆：若已配置 Embedding API 则顺手计算并持久化 float32 向量。"""
        embed_text = f"{content.strip()} {keywords.strip()}".strip()
        vec = await self._safe_embed_one(embed_text)
        return self.note_impression(
            content=content,
            scope_type=scope_type,
            scope_id=scope_id,
            category=category,
            keywords=keywords,
            importance=importance,
            confidence=confidence,
            ttl_days=ttl_days,
            embedding=vec,
        )

    # ------------------------------------------------------------------
    # 3. 随机联想（Serendipity Spark，0 Token 成本）
    # ------------------------------------------------------------------

    def sample_serendipity(self, *, count: int | None = None) -> list[MemoryItem]:
        """纯代码按权重随机抽样沉睡记忆，为非紧急心跳醒来提供自然联想火花。"""
        n = count if count is not None else self._cfg.serendipity_count
        if n <= 0:
            return []
        pool = self._db.list_active_memories(limit=120)
        if not pool:
            return []

        now = time.time()
        weights: list[float] = []
        for item in pool:
            # 略偏向有意思/较重要且没被刚刚刷屏提过的条目
            age_hours = max(0.5, (now - item.last_accessed_at) / 3600.0)
            freshness_bonus = 1.2 if 6.0 <= age_hours <= 168.0 else 0.7
            w = max(0.05, item.importance * freshness_bonus)
            weights.append(w)

        chosen: list[MemoryItem] = []
        remaining = list(zip(pool, weights))
        for _ in range(min(n, len(remaining))):
            total = sum(w for _, w in remaining)
            r = random.uniform(0, total)
            upto = 0.0
            for idx, (item, w) in enumerate(remaining):
                upto += w
                if upto >= r:
                    chosen.append(item)
                    remaining.pop(idx)
                    break
        return chosen

    # ------------------------------------------------------------------
    # 4. 后台异步巩固（仅处理本 Session 实际观察到的区间）与休息期衰减
    # ------------------------------------------------------------------

    async def handle_session_closed(self, event: SessionClosedEvent) -> None:
        """订阅 SessionClosedEvent：仅对本轮实际看过/速览过的片段做异步长期记忆沉淀。"""
        if not self._cfg.enable_background_consolidation:
            return
        if not event.observed_spans:
            return

        # 合并同会话的重叠观察区间，收集实际看过的聊天片段
        merged_spans = self._merge_spans(event.observed_spans)
        transcript_blocks: list[str] = []
        query_seed_parts: list[str] = []

        for span in merged_spans:
            msgs = self._db.get_messages_range(span.chat_id, span.start_seq, span.end_seq, limit=60)
            if not msgs:
                continue
            chat_info = self._db.get_chat(span.chat_id)
            chat_label = chat_info.name if chat_info else span.chat_id
            lines = [f"=== 会话: {chat_label} ({span.chat_id}, 类型={span.chat_type}) ==="]
            for m in msgs:
                if m.is_self:
                    speaker = f"我({self._bot_cfg.name if self._bot_cfg else 'Kat'})"
                elif self._profiles is not None:
                    label = self._profiles.format_speaker_label(m.sender_id, m.sender_name)
                    speaker = f"{label}(id={m.sender_id})"
                elif self._bot_cfg is not None:
                    label = self._bot_cfg.format_sender_label(m.sender_id, m.sender_name)
                    speaker = f"{label}(id={m.sender_id})"
                else:
                    speaker = f"{m.sender_name}(id={m.sender_id})"
                lines.append(f"[{speaker}]: {m.content}")
                query_seed_parts.append(m.content[:30])
            transcript_blocks.append("\n".join(lines))

        if not transcript_blocks:
            return

        # 查出相关旧记忆供冲突消解（UPDATE / INVALIDATE）
        seed_query = " ".join(query_seed_parts)[:200]
        existing = self._db.search_memories_fts(seed_query, limit=10)
        existing_block = (
            "\n".join(
                f"- id={m.id} [{m.scope_type}:{m.scope_id}/{m.category}] {m.content}"
                for m, _ in existing
            )
            if existing
            else "(暂无相关旧记忆)"
        )

        user_prompt = (
            f"【本轮交接备忘】\n{event.short_term_memo or '(无)'}\n\n"
            f"【相关已有记忆】\n{existing_block}\n\n"
            f"【本轮亲眼看过的聊天片段】\n" + "\n\n".join(transcript_blocks)
        )

        system_prompt = (
            self._prompts.render("memory_consolidate")
            if self._prompts is not None
            else _CONSOLIDATION_SYSTEM_PROMPT
        )
        try:
            resp = await self._llm.chat(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                role="memory",
                temperature=0.2,
                max_tokens=800,
            )
            await self._apply_consolidation_ops(resp.content)
        except Exception:
            logger.exception("后台记忆巩固调用失败（已忽略，不影响主运行）")

    def _merge_spans(self, spans: list[ObservedSpan]) -> list[ObservedSpan]:
        by_chat: dict[str, list[ObservedSpan]] = {}
        for sp in spans:
            by_chat.setdefault(sp.chat_id, []).append(sp)
        merged: list[ObservedSpan] = []
        for chat_id, group in by_chat.items():
            group.sort(key=lambda s: s.start_seq)
            cur = ObservedSpan(
                chat_id=chat_id,
                chat_type=group[0].chat_type,
                start_seq=group[0].start_seq,
                end_seq=group[0].end_seq,
                mode=group[0].mode,
            )
            for nxt in group[1:]:
                if nxt.start_seq <= cur.end_seq + 1:
                    cur.end_seq = max(cur.end_seq, nxt.end_seq)
                else:
                    merged.append(cur)
                    cur = ObservedSpan(
                        chat_id=chat_id,
                        chat_type=nxt.chat_type,
                        start_seq=nxt.start_seq,
                        end_seq=nxt.end_seq,
                        mode=nxt.mode,
                    )
            merged.append(cur)
        return merged

    async def _apply_consolidation_ops(self, raw_text: str) -> int:
        match = _JSON_BLOCK_RE.search(raw_text or "")
        if not match:
            return 0
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return 0

        ops = data.get("operations") or []
        applied = 0
        for op in ops:
            if not isinstance(op, dict):
                continue
            action = str(op.get("action") or "").upper()
            if action == "ADD":
                content = str(op.get("content") or "").strip()
                if not content:
                    continue
                await self.anote_impression(
                    content=content,
                    scope_type=str(op.get("scope_type") or "self"),
                    scope_id=str(op.get("scope_id") or "global"),
                    category=str(op.get("category") or "fact"),
                    keywords=str(op.get("keywords") or ""),
                    importance=float(op.get("importance") or 0.55),
                    confidence=float(op.get("confidence") or 0.75),
                    ttl_days=float(op["ttl_days"]) if op.get("ttl_days") else None,
                )
                applied += 1
            elif action == "UPDATE" and op.get("target_id"):
                new_content = str(op.get("content") or "").strip() or None
                new_keywords = str(op.get("keywords") or "") or None
                new_vec = None
                if new_content or new_keywords:
                    new_vec = await self._safe_embed_one(
                        f"{new_content or ''} {new_keywords or ''}".strip()
                    )
                self._db.update_memory(
                    int(op["target_id"]),
                    content=new_content,
                    keywords=new_keywords,
                    importance=float(op["importance"]) if op.get("importance") is not None else None,
                    confidence=float(op["confidence"]) if op.get("confidence") is not None else None,
                    embedding=new_vec,
                )
                applied += 1
            elif action == "INVALIDATE" and op.get("target_id"):
                self._db.update_memory(int(op["target_id"]), status="invalidated")
                applied += 1

        if applied:
            logger.info("后台记忆巩固完成，已应用 %d 条记忆更新", applied)

        # 顺手应用本轮可选的群成员人物印象更新（0 额外 LLM 调用）
        prof_updates = data.get("profile_updates") or []
        prof_applied = 0
        if self._profiles is not None and isinstance(prof_updates, list):
            for pu in prof_updates:
                if not isinstance(pu, dict):
                    continue
                uid = str(pu.get("user_id") or "").strip()
                if not uid:
                    continue
                updated = self._profiles.update_impression(
                    uid,
                    impression=str(pu["impression"]).strip() if pu.get("impression") else None,
                    familiarity=str(pu["familiarity"]).strip() if pu.get("familiarity") else None,
                    affinity_delta=(
                        float(pu["affinity_delta"]) if pu.get("affinity_delta") is not None else None
                    ),
                    fallback_nickname=str(pu.get("nickname") or uid),
                )
                if updated is not None:
                    prof_applied += 1
        if prof_applied:
            logger.info("后台巩固顺带更新了 %d 位群成员印象档案", prof_applied)
        return applied + prof_applied

    def run_decay_maintenance(self) -> int:
        """休息期周期维护：将衰减到阈值以下或已过期的低价值记忆转入软归档。"""
        now = time.time()
        archived = 0
        for item in self._db.list_active_memories(limit=500):
            score = self.compute_retention(item, now)
            if score < self._cfg.archive_score_threshold:
                self._db.update_memory(item.id, status="archived")
                archived += 1
        if archived:
            logger.info("休息期记忆维护：已软归档 %d 条淡忘记忆", archived)
        return archived
