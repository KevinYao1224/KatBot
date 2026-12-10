"""[状态域 4] 长期记忆库管理器（LongTermMemoryState / MemoryManager）。

职责覆盖：
1. 混合长期记忆检索（Recall）：SQLite FTS5 + 远程 Embedding 内存余弦 RRF 融合 + 艾宾浩斯衰减评分 + 访问强化；
2. 写入与向量持久化（note_impression / anote_impression）；
3. 随机联想（Serendipity）：纯代码按权重随机抽样沉睡记忆（0 Token 成本）；
4. 后台异步巩固（Consolidation）：严格遵循“所见即所记”原则，仅从本轮 Session 实际观察过的
   消息区间提取长期事实并执行 ADD / UPDATE / INVALIDATE（顺带更新人物印象档案）与周期衰减归档。
"""

from __future__ import annotations

import asyncio
import datetime
import json
import logging
import math
import random
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..config import BotIdentityConfig, HorizonConfig, MemoryConfig, ThinkingConfig
from ..llm.base import BaseLLMClient
from ..llm.thinking import resolve_subtask_thinking
from ..store.db import KatBotDB, tokenize_for_fts, unpack_embedding
from ..store.models import HandoffState, MemoryItem, ObservedSpan, PlanItem, SessionClosedEvent
from ..utils import format_relative_time
from .short_term import ShortTermStateManager

if TYPE_CHECKING:
    from ..prompts.manager import PromptManager
    from .people import PeopleStateManager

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

_CONSOLIDATION_STAGE2_PROMPT = """你是一个负责精炼去重长期记忆的决策模块（Mem0 阶段二）。
下面会给出刚从聊天中抽出的若干「候选新事实」，以及每条候选事实经混合检索匹配到的 Top-3 已有旧记忆。
请逐条比对新事实与旧记忆，严格输出一个 JSON 对象（不要输出额外解释）：
{
  "operations": [
    {
      "action": "ADD" | "UPDATE" | "INVALIDATE" | "SKIP",
      "target_id": null 或整数(UPDATE / INVALIDATE 必填已有旧记忆 id),
      "scope_type": "user" | "group" | "self",
      "scope_id": "对应用户ID或群ID或global",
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
"""

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def _extract_json(raw_text: str) -> dict[str, Any] | None:
    """健壮提取 LLM 输出中的 JSON 对象（优先解析 fenced 代码块，再以 raw_decode 扫描首个合法字典）。"""
    text = (raw_text or "").strip()
    if not text:
        return None
    decoder = json.JSONDecoder()

    def _scan_text(src: str) -> dict[str, Any] | None:
        first_dict: dict[str, Any] | None = None
        pos = 0
        while True:
            idx = src.find("{", pos)
            if idx < 0:
                break
            try:
                obj, end = decoder.raw_decode(src, idx)
                if isinstance(obj, dict):
                    if "candidates" in obj or "operations" in obj or "profile_updates" in obj:
                        return obj
                    if first_dict is None:
                        first_dict = obj
                pos = max(idx + 1, end)
            except json.JSONDecodeError:
                pos = idx + 1
        return first_dict

    for m in _FENCED_JSON_RE.finditer(text):
        parsed = _scan_text(m.group(1))
        if parsed is not None:
            return parsed
    return _scan_text(text)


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


@dataclass(slots=True)
class RecallHit:
    """单条长期记忆检索命中详情（与模型 recall 完全同源，供 WebUI RAG 观测）。"""

    item: MemoryItem
    final_score: float
    relevance_score: float
    retention_score: float
    fts_rank: int | None = None
    fts_rel: float | None = None
    vec_rank: int | None = None
    vec_sim: float | None = None
    has_embedding: bool = False


@dataclass(slots=True)
class RecallResult:
    """完整长期记忆检索结果（包含检索模式与逐条打分拆解）。"""

    query: str
    mode: str  # "hybrid_rrf" | "fts_only" | "empty"
    embedding_used: bool
    hits: list[RecallHit] = field(default_factory=list)


class LongTermMemoryState:
    """长期记忆库状态管理器（隶属 katbot.state）。"""

    _SLEEP_QUEUE_KEY = "sleep_consolidation_queue"
    _SLEEP_STATE_KEY = "sleep_consolidation_state"

    def __init__(
        self,
        db: KatBotDB,
        llm: BaseLLMClient,
        mem_cfg: MemoryConfig,
        horizon_cfg: HorizonConfig,
        prompts: PromptManager | None = None,
        bot_cfg: BotIdentityConfig | None = None,
        people: PeopleStateManager | None = None,
        short_term: ShortTermStateManager | None = None,
        *,
        profiles: PeopleStateManager | None = None,  # 向后兼容旧构造参数名
        thinking_cfg: ThinkingConfig | None = None,
    ) -> None:
        self._db = db
        self._llm = llm
        self._cfg = mem_cfg
        self._horizon = horizon_cfg
        self._prompts = prompts
        self._bot_cfg = bot_cfg
        self._thinking_cfg = thinking_cfg
        self._people = people if people is not None else profiles
        self._short_term = short_term or ShortTermStateManager(
            db, horizon_cfg, bot_cfg=bot_cfg, people=self._people
        )
        # 精力处于 normal/tired 蓄水延迟模式时暂存的待巩固观察区间
        self._deferred_spans: list[ObservedSpan] = []
        self._deferred_memos: list[str] = []
        self._consolidate_lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # 向后兼容委托：短期交接（实际归属 ShortTermStateManager）
    # ------------------------------------------------------------------

    def load_handoff(self) -> HandoffState:
        return self._short_term.load_handoff()

    def build_and_save_handoff(
        self,
        *,
        short_term_memo: str,
        mood: str,
        last_focus_chat_id: str | None,
    ) -> HandoffState:
        return self._short_term.build_and_save_handoff(
            short_term_memo=short_term_memo,
            mood=mood,
            last_focus_chat_id=last_focus_chat_id,
        )

    # ------------------------------------------------------------------
    # 1. 长期记忆检索（FTS5 + 内存余弦相似度 RRF 融合 + 衰减评分 + 访问强化）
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

    def list_active(self, *, limit: int = 200) -> list[MemoryItem]:
        return self._db.list_active_memories(limit=limit)

    async def recall_detailed(
        self,
        query: str,
        *,
        top_k: int | None = None,
        touch: bool = True,
        use_embedding: bool = True,
    ) -> RecallResult:
        """混合检索长期记忆（返回完整打分拆解）：FTS5 + 内存余弦向量 RRF 融合 + 艾宾浩斯衰减。

        模型的 `recall_memory` 与 WebUI 的手动 RAG 搜索共享此唯一实现，确保排序与召回结果 100% 一致；
        WebUI 调用时传 `touch=False` 可避免人工查阅干扰艾宾浩斯访问强化计数；
        用户详情自动刷新等高频只读视图可传 `use_embedding=False` 避免重复请求远程向量接口。
        """
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return RecallResult(query="", mode="empty", embedding_used=False, hits=[])

        limit = top_k if top_k is not None else self._cfg.recall_default_top_k
        pool_k = max(limit * 4, 24)
        fts_hits = self._db.search_memories_fts(cleaned_query, limit=pool_k)

        vec_hits: list[tuple[MemoryItem, float]] = []
        q_vec = await self._safe_embed_one(cleaned_query) if use_embedding else None
        embedding_used = q_vec is not None
        emb_ids: set[int] = set()
        all_vec_sims: dict[int, float] = {}
        if q_vec is not None:
            raw_embs = self._db.list_active_memory_embeddings(limit=2000)
            scored_vecs: list[tuple[float, MemoryItem]] = []
            for item, blob in raw_embs:
                emb_ids.add(item.id)
                sim = _cosine_similarity(q_vec, unpack_embedding(blob))
                all_vec_sims[item.id] = sim
                if sim > 0.15:
                    scored_vecs.append((sim, item))
            scored_vecs.sort(key=lambda pair: pair[0], reverse=True)
            vec_hits = [(item, sim) for sim, item in scored_vecs[:pool_k]]

        if not fts_hits and not vec_hits:
            return RecallResult(
                query=cleaned_query,
                mode="hybrid_rrf" if embedding_used else "fts_only",
                embedding_used=embedding_used,
                hits=[],
            )

        now = time.time()
        detailed_hits: list[RecallHit] = []

        if vec_hits:
            rrf_k = 60.0
            by_id: dict[int, MemoryItem] = {}
            rrf_scores: dict[int, float] = {}
            fts_meta: dict[int, tuple[int, float]] = {}
            vec_meta: dict[int, tuple[int, float]] = {}

            for rank, (item, rel) in enumerate(fts_hits, start=1):
                by_id[item.id] = item
                fts_meta[item.id] = (rank, rel)
                rrf_scores[item.id] = rrf_scores.get(item.id, 0.0) + 1.0 / (rrf_k + rank)
            for rank, (item, sim) in enumerate(vec_hits, start=1):
                by_id[item.id] = item
                vec_meta[item.id] = (rank, sim)
                rrf_scores[item.id] = rrf_scores.get(item.id, 0.0) + 1.2 / (rrf_k + rank)

            max_rrf = max(rrf_scores.values()) or 1.0
            for mid, raw_rrf in rrf_scores.items():
                item = by_id[mid]
                norm_rel = raw_rrf / max_rrf
                retention = self.compute_retention(item, now)
                final_score = 0.68 * norm_rel + 0.32 * retention
                f_rank, f_rel = fts_meta.get(mid, (None, None))
                v_rank, v_sim = vec_meta.get(mid, (None, None))
                if v_sim is None and mid in all_vec_sims:
                    v_sim = all_vec_sims[mid]
                detailed_hits.append(
                    RecallHit(
                        item=item,
                        final_score=round(final_score, 4),
                        relevance_score=round(norm_rel, 4),
                        retention_score=round(retention, 4),
                        fts_rank=f_rank,
                        fts_rel=round(f_rel, 4) if f_rel is not None else None,
                        vec_rank=v_rank,
                        vec_sim=round(v_sim, 4) if v_sim is not None else None,
                        has_embedding=(mid in emb_ids),
                    )
                )
            mode = "hybrid_rrf"
        else:
            for rank, (item, rel) in enumerate(fts_hits, start=1):
                retention = self.compute_retention(item, now)
                final_score = 0.65 * rel + 0.35 * retention
                v_sim = all_vec_sims.get(item.id)
                detailed_hits.append(
                    RecallHit(
                        item=item,
                        final_score=round(final_score, 4),
                        relevance_score=round(rel, 4),
                        retention_score=round(retention, 4),
                        fts_rank=rank,
                        fts_rel=round(rel, 4),
                        vec_rank=None,
                        vec_sim=round(v_sim, 4) if v_sim is not None else None,
                        has_embedding=(item.id in emb_ids),
                    )
                )
            mode = "fts_only"

        detailed_hits.sort(key=lambda h: h.final_score, reverse=True)
        picked = detailed_hits[:limit]
        if touch and picked:
            self._db.touch_memories([h.item.id for h in picked])
        return RecallResult(
            query=cleaned_query,
            mode=mode,
            embedding_used=embedding_used,
            hits=picked,
        )

    async def recall(
        self,
        query: str,
        *,
        top_k: int | None = None,
    ) -> list[MemoryItem]:
        """混合检索长期记忆：FTS5 + 内存余弦向量 RRF 融合 + 艾宾浩斯衰减。"""
        res = await self.recall_detailed(query, top_k=top_k, touch=True)
        return [h.item for h in res.hits]

    async def recall_for_wake_preload(
        self,
        query: str,
        *,
        now: float | None = None,
    ) -> list[MemoryItem]:
        """v1.8.2 醒来混合 Embedding RAG 高阈值预检索（touch=False、短超时降级 FTS5、宁缺毋滥）。"""
        _ = now
        if not self._cfg.wake_rag_enabled:
            return []
        cleaned = (query or "").strip()
        top_k = max(0, int(self._cfg.wake_rag_top_k or 0))
        if not cleaned or top_k <= 0:
            return []

        timeout = max(0.2, float(self._cfg.wake_rag_timeout_sec or 1.5))
        min_vec = float(self._cfg.wake_rag_min_vec_sim)
        min_fts = float(self._cfg.wake_rag_min_fts_rel)

        try:
            res = await asyncio.wait_for(
                self.recall_detailed(cleaned, top_k=top_k + 3, touch=False, use_embedding=True),
                timeout=timeout,
            )
        except (asyncio.TimeoutError, Exception) as exc:
            logger.debug("醒来混合 RAG 预检索超时或异常，降级为纯 FTS5: %s", exc)
            try:
                res = await self.recall_detailed(
                    cleaned, top_k=top_k + 2, touch=False, use_embedding=False
                )
            except Exception:
                return []

        accepted: list[MemoryItem] = []
        for h in res.hits:
            if h.vec_sim is not None:
                strong_vec = h.vec_sim >= min_vec
                hybrid_pass = (
                    (h.fts_rel or 0.0) >= min_fts
                    and h.vec_sim >= max(0.35, min_vec - 0.12)
                )
                if not (strong_vec or hybrid_pass):
                    continue
            else:
                if (h.fts_rel or 0.0) < min_fts:
                    continue
            accepted.append(h.item)
            if len(accepted) >= top_k:
                break
        return accepted

    async def recall_for_wake_preload_batch(
        self,
        queries: list[str],
        *,
        now: float | None = None,
    ) -> list[MemoryItem]:
        """v1.9.0 多群并发高阈值混合 RAG 预检索：单次批量 embed + 单次内存余弦扫描，轮询合并去重。"""
        if not self._cfg.wake_rag_enabled:
            return []
        cleaned = [q.strip() for q in queries if q and q.strip()]
        top_k = max(0, int(self._cfg.wake_rag_top_k or 0))
        if not cleaned or top_k <= 0:
            return []
        if len(cleaned) == 1:
            return await self.recall_for_wake_preload(cleaned[0], now=now)

        timeout = max(0.2, float(self._cfg.wake_rag_timeout_sec or 1.5))
        min_vec = float(self._cfg.wake_rag_min_vec_sim)
        min_fts = float(self._cfg.wake_rag_min_fts_rel)
        current = now if now is not None else time.time()

        q_vecs: list[list[float]] | None = None
        try:
            vecs = await asyncio.wait_for(self._llm.embed(cleaned), timeout=timeout)
            if vecs and len(vecs) == len(cleaned) and all(bool(v) for v in vecs):
                q_vecs = vecs
        except (asyncio.TimeoutError, Exception) as exc:
            logger.debug("多群批量 RAG embed 超时或异常，降级为纯 FTS5: %s", exc)

        raw_embs = (
            self._db.list_active_memory_embeddings(limit=2000)
            if q_vecs is not None
            else []
        )
        unpacked_embs = [(item, unpack_embedding(blob)) for item, blob in raw_embs]

        per_buckets: list[list[MemoryItem]] = []
        pool_k = max((top_k + 2) * 3, 16)
        for idx, q in enumerate(cleaned):
            fts_hits = self._db.search_memories_fts(q, limit=pool_k)
            fts_map = {it.id: (rank, rel, it) for rank, (it, rel) in enumerate(fts_hits, start=1)}

            all_sims: dict[int, float] = {}
            scored_vecs: list[tuple[float, MemoryItem]] = []
            if q_vecs is not None and unpacked_embs:
                qv = q_vecs[idx]
                for item, vec in unpacked_embs:
                    sim = _cosine_similarity(qv, vec)
                    all_sims[item.id] = sim
                    if sim > 0.15:
                        scored_vecs.append((sim, item))
                scored_vecs.sort(key=lambda pair: pair[0], reverse=True)

            cand_scores: list[tuple[float, MemoryItem]] = []
            cand_ids: set[int] = set(fts_map.keys()) | {it.id for _, it in scored_vecs[:pool_k]}
            vec_rank_map = {it.id: (rk, sim, it) for rk, (sim, it) in enumerate(scored_vecs[:pool_k], start=1)}
            for mid in cand_ids:
                f_info = fts_map.get(mid)
                v_info = vec_rank_map.get(mid)
                item = f_info[2] if f_info is not None else v_info[2]
                f_rel = f_info[1] if f_info is not None else 0.0
                v_sim = all_sims.get(mid)
                if v_sim is not None:
                    strong_vec = v_sim >= min_vec
                    hybrid_pass = f_rel >= min_fts and v_sim >= max(0.35, min_vec - 0.12)
                    if not (strong_vec or hybrid_pass):
                        continue
                    rel_score = max(v_sim, 0.5 * v_sim + 0.5 * f_rel)
                else:
                    if f_rel < min_fts:
                        continue
                    rel_score = f_rel
                score = 0.72 * rel_score + 0.28 * self.compute_retention(item, current)
                cand_scores.append((score, item))
            cand_scores.sort(key=lambda pair: pair[0], reverse=True)
            if cand_scores:
                per_buckets.append([it for _, it in cand_scores[: top_k + 1]])

        # 轮询交替合并，避免首群独占全部预注入配额
        merged: list[MemoryItem] = []
        seen_ids: set[int] = set()
        depth = 0
        while len(merged) < top_k and per_buckets:
            progressed = False
            for b in per_buckets:
                if depth < len(b):
                    progressed = True
                    it = b[depth]
                    if it.id not in seen_ids:
                        seen_ids.add(it.id)
                        merged.append(it)
                        if len(merged) >= top_k:
                            break
            if not progressed:
                break
            depth += 1
        return merged

    def record_outbox_span(self, span: ObservedSpan) -> None:
        """v1.9.0 PacedOutbox 真实送达后补记观察区间，确保后台 Mem0 巩固能看到机器人批量说出的内容。"""
        if span.start_seq <= 0 or span.end_seq < span.start_seq:
            return
        self._deferred_spans.append(span)
        if len(self._deferred_spans) > 96:
            self._deferred_spans = self._deferred_spans[-64:]

    def _format_person_tag_prefix(self, person_ids: list[str]) -> str:
        """将记忆关联的底层 user_id 标签渲染为最新全局唯一称呼前缀（改名自动同步）。"""
        if not person_ids:
            return ""
        names: list[str] = []
        for uid in person_ids[:4]:
            if self._people is not None:
                cname = self._people.get_canonical_name(uid, uid)
            else:
                prof = self._db.get_user_profile(uid)
                cname = (prof.canonical_name or prof.last_nickname or uid) if prof else uid
            if cname and cname not in names:
                names.append(cname)
        return ("[" + " ".join(f"@{n}" for n in names) + "] ") if names else ""

    @staticmethod
    def _text_jaccard(a: str, b: str) -> float:
        ta = set(tokenize_for_fts(a).split())
        tb = set(tokenize_for_fts(b).split())
        if not ta or not tb:
            return 0.0
        union = len(ta | tb)
        return (len(ta & tb) / union) if union > 0 else 0.0

    def recall_by_persons(
        self,
        user_ids: list[str],
        *,
        limit_per_person: int = 2,
        total_limit: int = 3,
    ) -> list[MemoryItem]:
        """v1.11.0 0-Embedding 人物标签直查：按在场发言人 user_id 直接捞出绑定长期记忆。"""
        return self._db.list_memories_by_persons(
            user_ids,
            limit_per_person=limit_per_person,
            total_limit=total_limit,
        )

    async def promote_midterm_item(
        self,
        item: PlanItem,
        *,
        now: float | None = None,
    ) -> MemoryItem | None:
        """将达标的中期记忆池条目自动晋升进长期记忆库（保留全部人物标签 + 混合检索查重合并）。"""
        text = " ".join((item.content or "").strip().split())
        if not text:
            return None
        pids = list(dict.fromkeys(str(u).strip() for u in (item.person_ids or []) if str(u).strip()))
        names = (
            self._people.resolve_ids_to_canonical_names(pids)
            if self._people is not None and pids
            else []
        )
        kw = " ".join(names)

        # 混合检索查重：若长期库已有极近义条目，合并人物标签与强化权重而非重复插入
        recall_res = await self.recall_detailed(f"{text} {kw}".strip(), top_k=2, touch=False)
        for hit in recall_res.hits:
            sim = hit.vec_sim or 0.0
            jacc = self._text_jaccard(hit.item.content, text)
            if sim >= 0.86 or jacc >= 0.72:
                merged_pids = list(dict.fromkeys([*hit.item.person_ids, *pids]))
                new_imp = min(0.95, max(hit.item.importance, 0.65) + 0.05)
                self._db.update_memory(
                    hit.item.id,
                    importance=new_imp,
                    person_ids=merged_pids,
                )
                self._db.touch_memories([hit.item.id])
                return self._db.get_memory(hit.item.id)

        if len(pids) == 1:
            scope_type, scope_id = "user", pids[0]
        elif item.chat_id and item.chat_id.startswith("group:"):
            scope_type, scope_id = "group", item.chat_id.split(":", 1)[-1]
        elif item.chat_id and item.chat_id.startswith("private:"):
            scope_type, scope_id = "user", item.chat_id.split(":", 1)[-1]
            if scope_id not in pids:
                pids.append(scope_id)
        else:
            scope_type, scope_id = "self", "global"

        imp = min(
            0.88,
            max(0.62, 0.56 + 0.07 * max(0, item.boost_count) + 0.16 * float(item.base_priority)),
        )
        mem = await self.anote_impression(
            content=text,
            scope_type=scope_type,
            scope_id=scope_id,
            category="episode",
            keywords=kw,
            importance=round(imp, 3),
            confidence=0.85,
            person_ids=pids,
        )
        logger.info("中期记忆池条目 #%d 自动晋升至长期记忆 #%d (people=%s)", item.id, mem.id, pids)
        return mem

    def format_wake_impressions_section(
        self,
        rag_items: list[MemoryItem],
        serendipity_items: list[MemoryItem],
        now: float | None = None,
        *,
        midterm_texts: list[str] | None = None,
    ) -> str:
        """v1.11.0 将在场人物标签记忆、高阈值预检索记忆与随机联想去重合并为自然印象区块（自动去重中期池已有内容）。"""
        current = now if now is not None else time.time()
        mt_list = [t for t in (midterm_texts or []) if t]
        merged: list[MemoryItem] = []
        seen_ids: set[int] = set()
        for item in (*rag_items, *serendipity_items):
            if item.id in seen_ids:
                continue
            if mt_list and any(self._text_jaccard(item.content, mt) >= 0.65 for mt in mt_list):
                continue
            seen_ids.add(item.id)
            merged.append(item)
        if not merged:
            return ""

        max_chars = max(80, int(self._cfg.wake_rag_max_chars or 200))
        lines: list[str] = []
        used_chars = 0
        for item in merged:
            rel = format_relative_time(item.created_at, current)
            prefix = "隐约记得" if item.confidence < 0.65 else "记得"
            text = " ".join((item.content or "").strip().split())
            if not text:
                continue
            tag_prefix = self._format_person_tag_prefix(item.person_ids)
            remain = max_chars - used_chars
            if lines and remain < 20:
                break
            if len(text) > remain:
                text = text[: max(16, remain - 1)].rstrip() + "…"
            lines.append(f"- {tag_prefix}{prefix}{text}（约 {rel}）")
            used_chars += len(text)
        if not lines:
            return ""
        if serendipity_items and not rag_items:
            return self.format_serendipity_section(serendipity_items, current)
        if serendipity_items:
            header = (
                "【脑海里顺带浮现的相关印象（含随机飘过的零星联想，仅供参考，"
                "相关才顺口带过，不相关直接忽略）】"
            )
        else:
            header = "【脑海里顺带浮现的相关印象（仅供参考，相关才顺口带过，不相关直接忽略）】"
        return f"{header}\n" + "\n".join(lines)

    def format_memories_as_impressions(
        self, items: list[MemoryItem], now: float | None = None
    ) -> str:
        """将结构化记忆翻译为去数据库味的人类模糊印象（带相对时间、人物标签与确定度）。"""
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
            tag_prefix = self._format_person_tag_prefix(m.person_ids)
            lines.append(f"- ({rel_time}·{scope_label}·{certainty}) {tag_prefix}{m.content}")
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
        person_ids: list[str] | None = None,
    ) -> MemoryItem:
        """同步写入一条长期记忆（可选携带已计算好的 embedding 向量与多人物 user_id 标签）。"""
        now = time.time()
        expires_at = (now + ttl_days * 86400.0) if ttl_days and ttl_days > 0 else None
        pids = list(dict.fromkeys(str(u).strip() for u in (person_ids or []) if str(u).strip()))
        if scope_type == "user" and scope_id and scope_id != "global" and scope_id not in pids:
            pids.insert(0, str(scope_id))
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
            person_ids=pids,
        )
        return self._db.add_memory(item, embedding=embedding, person_ids=pids)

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
        person_ids: list[str] | None = None,
    ) -> MemoryItem:
        """异步写入长期记忆：若已配置 Embedding API 则顺手计算并持久化 float32 向量与人物标签。"""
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
            person_ids=person_ids,
        )

    # ------------------------------------------------------------------
    # 2. 随机联想（Serendipity Spark，0 Token 成本）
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

    def format_serendipity_section(
        self, sparks: list[MemoryItem], now: float | None = None
    ) -> str:
        if not sparks:
            return ""
        current = now if now is not None else time.time()
        spark_lines = [
            f"- ({format_relative_time(s.created_at, current)}) {s.content}" for s in sparks
        ]
        return (
            "【脑海里随机飘过的零星联想（纯属走神念头，不必强行使用）】\n"
            + "\n".join(spark_lines)
        )

    # ------------------------------------------------------------------
    # 3. 后台异步巩固（v1.14.0 昼夜双轨：白天持久化观察区间，夜晚睡眠期单次全局巩固）
    # ------------------------------------------------------------------

    @staticmethod
    def _local_day_key(ts: float) -> str:
        return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d")

    def _load_sleep_queue(self) -> tuple[list[ObservedSpan], list[str]]:
        raw = self._db.get_state(self._SLEEP_QUEUE_KEY)
        if not isinstance(raw, dict):
            return [], []
        spans: list[ObservedSpan] = []
        for item in raw.get("spans") or []:
            if not isinstance(item, dict):
                continue
            cid = str(item.get("chat_id") or "").strip()
            if not cid:
                continue
            try:
                spans.append(
                    ObservedSpan(
                        chat_id=cid,
                        chat_type=str(item.get("chat_type") or "group"),
                        start_seq=int(item.get("start_seq") or 0),
                        end_seq=int(item.get("end_seq") or 0),
                        mode=str(item.get("mode") or "verbatim"),
                    )
                )
            except (TypeError, ValueError):
                continue
        memos = [str(m).strip() for m in (raw.get("memos") or []) if str(m or "").strip()]
        return spans, memos

    def _save_sleep_queue(
        self, spans: list[ObservedSpan], memos: list[str], now: float
    ) -> None:
        merged = self._merge_spans(spans)[-80:]
        payload = {
            "spans": [
                {
                    "chat_id": sp.chat_id,
                    "chat_type": sp.chat_type,
                    "start_seq": sp.start_seq,
                    "end_seq": sp.end_seq,
                    "mode": sp.mode,
                }
                for sp in merged
            ],
            "memos": [m[:160] for m in memos if m][-20:],
            "updated_at": float(now),
        }
        self._db.set_state(self._SLEEP_QUEUE_KEY, payload)

    def _load_sleep_state(self) -> dict[str, Any]:
        raw = self._db.get_state(self._SLEEP_STATE_KEY)
        if not isinstance(raw, dict):
            return {"last_run_at": 0.0, "last_run_day": "", "last_stats": {}}
        return {
            "last_run_at": float(raw.get("last_run_at") or 0.0),
            "last_run_day": str(raw.get("last_run_day") or ""),
            "last_stats": raw.get("last_stats") if isinstance(raw.get("last_stats"), dict) else {},
        }

    def _save_sleep_state(self, *, run_at: float, day_key: str, stats: dict[str, Any]) -> None:
        self._db.set_state(
            self._SLEEP_STATE_KEY,
            {
                "last_run_at": float(run_at),
                "last_run_day": str(day_key),
                "last_stats": dict(stats),
            },
        )

    def enqueue_sleep_observations(
        self,
        spans: list[ObservedSpan],
        memo: str = "",
        *,
        now: float | None = None,
    ) -> int:
        """白天 Session 结束时 0-Token 持久化待整理观察区间（重启不丢，严守所见即所记），并顺手演进在场人熟络度。"""
        ts = now if now is not None else time.time()
        prev_spans, prev_memos = self._load_sleep_queue()
        combined_spans = [*prev_spans, *(spans or [])]
        combined_memos = list(prev_memos)
        clean_memo = (memo or "").strip()
        if clean_memo and (not combined_memos or combined_memos[-1] != clean_memo):
            combined_memos.append(clean_memo)
        self._save_sleep_queue(combined_spans, combined_memos, ts)

        # 顺手为本轮亲眼看过的发言人执行 0-Token 熟络度自动演进（最多 12 人防长会话放大查询）
        if self._people is not None and spans:
            seen_uids: set[str] = set()
            for sp in spans:
                for m in self._db.get_messages_range(sp.chat_id, sp.start_seq, sp.end_seq, limit=40):
                    if m.is_self or not m.sender_id or m.sender_id == "system":
                        continue
                    if m.sender_id in seen_uids:
                        continue
                    seen_uids.add(m.sender_id)
                    self._people.maybe_auto_promote_familiarity(m.sender_id, now=ts)
                    if len(seen_uids) >= 12:
                        break
                if len(seen_uids) >= 12:
                    break
        return len(self._merge_spans(combined_spans))

    def get_sleep_consolidation_status(self, now: float | None = None) -> dict[str, Any]:
        ts = now if now is not None else time.time()
        spans, memos = self._load_sleep_queue()
        st = self._load_sleep_state()
        min_iv = max(1.0, float(getattr(self._cfg, "sleep_consolidation_min_interval_hours", 18.0))) * 3600.0
        elapsed = ts - st["last_run_at"] if st["last_run_at"] > 0 else min_iv
        return {
            "enabled": bool(self._cfg.enable_background_consolidation),
            "schedule": str(getattr(self._cfg, "consolidation_schedule", "sleep_nightly") or "sleep_nightly"),
            "pending_spans": len(spans),
            "pending_memos": len(memos),
            "last_run_at": st["last_run_at"],
            "last_run_day": st["last_run_day"],
            "last_stats": st["last_stats"],
            "next_eligible_in_sec": round(max(0.0, min_iv - elapsed), 1),
        }

    def should_run_sleep_consolidation(self, now: float | None = None) -> tuple[bool, str]:
        ts = now if now is not None else time.time()
        if not self._cfg.enable_background_consolidation:
            return False, "disabled"
        schedule = str(getattr(self._cfg, "consolidation_schedule", "sleep_nightly") or "sleep_nightly").strip().lower()
        if schedule != "sleep_nightly":
            return False, f"schedule={schedule}"
        st = self._load_sleep_state()
        today_key = self._local_day_key(ts)
        if st["last_run_day"] == today_key:
            return False, "already_ran_today"
        min_iv = max(1.0, float(getattr(self._cfg, "sleep_consolidation_min_interval_hours", 18.0))) * 3600.0
        if st["last_run_at"] > 0 and (ts - st["last_run_at"]) < min_iv:
            return False, "cooldown"
        spans, _memos = self._load_sleep_queue()
        since_ts = st["last_run_at"] if st["last_run_at"] > 0 else (ts - 86400.0)
        new_mems = self._db.list_memories_created_since(since_ts, limit=1)
        if not spans and not new_mems:
            return False, "nothing_new"
        return True, "due"

    def build_sleep_consolidation_payload(
        self,
        *,
        plans_text: str = "",
        now: float | None = None,
    ) -> dict[str, Any]:
        """纯只读组装夜晚睡眠全局整理所需的全部输入与 User Prompt（供运行时与 Prompt Studio 场景预览 100% 同源复用）。"""
        ts = now if now is not None else time.time()
        st = self._load_sleep_state()
        since_ts = st["last_run_at"] if st["last_run_at"] > 0 else (ts - 86400.0)
        queued_spans, queued_memos = self._load_sleep_queue()
        merged_spans = self._merge_spans(queued_spans)

        max_mems = max(4, int(getattr(self._cfg, "sleep_consolidation_max_recent_memories", 24)))
        max_chars = max(600, int(getattr(self._cfg, "sleep_consolidation_max_transcript_chars", 3600)))
        max_profs = max(2, int(getattr(self._cfg, "sleep_consolidation_max_profiles", 12)))

        # 1. 收集今日观察片段精选（严格遵循所见即所记，跨群均匀分配字符预算）
        transcript_blocks: list[str] = []
        seen_speaker_ids: list[str] = []
        query_seed_parts: list[str] = []
        used_chars = 0
        per_span_budget = max(320, max_chars // max(1, min(len(merged_spans), 6)))

        for span in merged_spans:
            msgs = self._db.get_messages_range(span.chat_id, span.start_seq, span.end_seq, limit=60)
            if not msgs:
                continue
            chat_info = self._db.get_chat(span.chat_id)
            chat_label = chat_info.name if chat_info else span.chat_id
            header = f"=== 会话: {chat_label} ({span.chat_id}, 类型={span.chat_type}) ==="
            lines = [header]
            span_chars = len(header)
            for m in msgs:
                if m.is_self:
                    speaker = f"我({self._bot_cfg.name if self._bot_cfg else 'Kat'})"
                else:
                    if m.sender_id and m.sender_id != "system" and m.sender_id not in seen_speaker_ids:
                        seen_speaker_ids.append(m.sender_id)
                    if self._people is not None:
                        label = self._people.format_speaker_label(m.sender_id, m.sender_name)
                        speaker = f"{label}(id={m.sender_id})"
                    elif self._bot_cfg is not None:
                        label = self._bot_cfg.format_sender_label(m.sender_id, m.sender_name)
                        speaker = f"{label}(id={m.sender_id})"
                    else:
                        speaker = f"{m.sender_name}(id={m.sender_id})"
                line = f"[{speaker}]: {m.content[:140]}"
                if span_chars + len(line) + 1 > per_span_budget and len(lines) > 1:
                    lines.append("...（同段较长已截断）")
                    break
                lines.append(line)
                span_chars += len(line) + 1
                query_seed_parts.append(m.content[:30])
            block = "\n".join(lines)
            if used_chars + len(block) > max_chars and transcript_blocks:
                break
            transcript_blocks.append(block)
            used_chars += len(block)

        # 2. 收集今日新增长期记忆 + 关联旧记忆
        new_mems = self._db.list_memories_created_since(since_ts, limit=max_mems)
        new_mem_ids = {m.id for m in new_mems}
        selected_mems: list[MemoryItem] = list(new_mems)
        selected_ids = set(new_mem_ids)

        if len(selected_mems) < max_mems:
            for uid in seen_speaker_ids[:8]:
                for m in self._db.list_memories_by_person(uid, status="active", limit=3):
                    if m.id not in selected_ids:
                        selected_mems.append(m)
                        selected_ids.add(m.id)
                        if len(selected_mems) >= max_mems:
                            break
                if len(selected_mems) >= max_mems:
                    break
        if len(selected_mems) < max_mems:
            fts_seed = " ".join(
                [*(m.content[:40] for m in new_mems[:8]), *query_seed_parts[:16]]
            )[:450]
            if fts_seed.strip():
                for m, _score in self._db.search_memories_fts(fts_seed, limit=max_mems):
                    if m.id not in selected_ids:
                        selected_mems.append(m)
                        selected_ids.add(m.id)
                        if len(selected_mems) >= max_mems:
                            break
        if len(selected_mems) < max_mems:
            for m in self._db.list_active_memories(limit=max_mems):
                if m.id not in selected_ids:
                    selected_mems.append(m)
                    selected_ids.add(m.id)
                    if len(selected_mems) >= max_mems:
                        break

        mem_lines: list[str] = []
        for m in selected_mems:
            tag = "[今日新增]" if m.id in new_mem_ids else "[已有旧记忆]"
            p_tag = ""
            if m.person_ids and self._people is not None:
                names = self._people.resolve_ids_to_canonical_names(m.person_ids)
                if names:
                    p_tag = f" @{','.join(names)}"
            mem_lines.append(
                f"- id={m.id} {tag} [{m.scope_type}:{m.scope_id}/{m.category} imp={m.importance:.2f}]{p_tag} {m.content}"
            )
        memories_block = (
            "【今日新增长期记忆与相关旧记忆（请检查重叠合并 UPDATE 或作废过时 INVALIDATE）】\n"
            + ("\n".join(mem_lines) if mem_lines else "(暂无长期记忆)")
        )

        # 3. 收集今日活跃人物档案
        profile_lines: list[str] = []
        if self._people is not None:
            ordered_uids: list[str] = list(seen_speaker_ids)
            for p in self._db.list_user_profiles(limit=max_profs * 2):
                if p.user_id not in ordered_uids and (p.updated_at >= since_ts or p.impression):
                    ordered_uids.append(p.user_id)
            for uid in ordered_uids[:max_profs]:
                prof = self._people.get(uid)
                if prof is None:
                    continue
                cname = prof.canonical_name or prof.last_nickname or uid
                imp_txt = prof.impression or "(暂无主观印象)"
                profile_lines.append(
                    f"- {cname}(id={uid}) [{prof.familiarity} | 好感 {prof.affinity:+.2f}]: {imp_txt}"
                )
        profiles_block = (
            "【今日活跃群友档案（请延续我自己的主观口吻增量融合，尊重白天已写的印象）】\n"
            + ("\n".join(profile_lines) if profile_lines else "(暂无活跃群友档案)")
        )

        midterm_block = (
            f"{plans_text.strip()}\n（说明：以上中期记忆池里的 1–3 天短期热事已在自动衰减，请勿重复提取为低质长期记忆）"
            if (plans_text or "").strip()
            else "【中期记忆池】\n(空)"
        )
        memos_line = " | ".join(queued_memos[-10:]) if queued_memos else "(无)"
        transcript_section = (
            "【今日亲眼看过的聊天片段精选】\n" + "\n\n".join(transcript_blocks)
            if transcript_blocks
            else "【今日亲眼看过的聊天片段精选】\n(今日无新增待整理观察片段，请重点对上方新旧记忆做去重合并与清理)"
        )

        user_prompt = (
            f"【今日交接备忘汇总】\n{memos_line}\n\n"
            f"{midterm_block}\n\n"
            f"{memories_block}\n\n"
            f"{profiles_block}\n\n"
            f"{transcript_section}"
        )
        return {
            "user_prompt": user_prompt,
            "merged_spans": merged_spans,
            "transcript_blocks": transcript_blocks,
            "new_mems": new_mems,
            "selected_mems": selected_mems,
            "has_new": bool(transcript_blocks or new_mems),
        }

    async def run_sleep_consolidation(
        self,
        *,
        plans_text: str = "",
        force: bool = False,
        now: float | None = None,
    ) -> dict[str, Any]:
        """v1.14.0 夜晚睡眠全局单次记忆巩固（Sleep Replay）：
        一次性注入：人格底色 + 当前中期记忆池 + 今日新增与相关旧记忆 + 活跃群友档案 + 今日已观察片段精选。
        """
        ts = now if now is not None else time.time()
        async with self._consolidate_lock:
            if not force:
                due, reason = self.should_run_sleep_consolidation(ts)
                if not due:
                    return {"ran": False, "skipped_reason": reason, "applied": 0}
            elif not self._cfg.enable_background_consolidation:
                return {"ran": False, "skipped_reason": "disabled", "applied": 0}

            payload = self.build_sleep_consolidation_payload(plans_text=plans_text, now=ts)
            merged_spans = payload["merged_spans"]
            new_mems = payload["new_mems"]
            selected_mems = payload["selected_mems"]
            if not force and not payload["has_new"]:
                return {"ran": False, "skipped_reason": "nothing_new", "applied": 0}

            user_prompt = payload["user_prompt"]
            bot_name = self._bot_cfg.name if self._bot_cfg is not None else "Kat"
            admins_list = self._bot_cfg.format_admins_list() if self._bot_cfg is not None else ""
            admins_sec = self._bot_cfg.format_admins_section() if self._bot_cfg is not None else ""
            if self._prompts is not None:
                system_prompt = self._prompts.render(
                    "sleep_consolidate",
                    {
                        "bot_name": bot_name,
                        "admins_list": admins_list,
                        "admins_section": admins_sec,
                    },
                )
            else:
                system_prompt = _CONSOLIDATION_SYSTEM_PROMPT

            day_key = self._local_day_key(ts)
            sleep_level, sleep_scene = resolve_subtask_thinking(
                self._thinking_cfg, "sleep_consolidate"
            )
            try:
                resp = await self._llm.chat_safe(
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    role="memory",
                    temperature=0.25,
                    max_tokens=1200,
                    thinking_level=sleep_level,
                    usage_meta={
                        "session_id": f"sleep_{day_key}",
                        "thinking_level": sleep_level,
                        "thinking_scene": sleep_scene,
                        "thinking_enabled": sleep_level != "off",
                    },
                )
            except Exception as exc:
                logger.exception("夜晚睡眠全局记忆整理调用失败（已保留待整理队列供下次重试）")
                return {
                    "ran": False,
                    "skipped_reason": f"llm_error: {exc}",
                    "applied": 0,
                }

            # LLM 成功后立即清空待整理队列并应用结果
            self._save_sleep_queue([], [], ts)
            try:
                data = _extract_json(resp.content)
                if isinstance(data, dict) and "candidates" in data and "operations" not in data:
                    res = await self._process_consolidation_response(
                        resp.content, two_stage=False, session_id=f"sleep_{day_key}"
                    )
                elif isinstance(data, dict):
                    res = await self._apply_consolidation_data(data)
                else:
                    res = {"applied": 0, "interesting_memories": 0, "profiles_updated": 0}
            except Exception as exc:
                logger.exception("夜晚睡眠全局记忆整理结果应用异常（已忽略）")
                res = {"applied": 0, "interesting_memories": 0, "profiles_updated": 0, "error": str(exc)}

            stats = {
                "ran": True,
                "day_key": day_key,
                "applied": int(res.get("applied") or 0),
                "profiles_updated": int(res.get("profiles_updated") or 0),
                "interesting_memories": int(res.get("interesting_memories") or 0),
                "spans_consumed": len(merged_spans),
                "new_memories_reviewed": len(new_mems),
                "total_memories_reviewed": len(selected_mems),
            }
            self._save_sleep_state(run_at=ts, day_key=day_key, stats=stats)
            logger.info(
                "夜晚睡眠全局记忆整理完成: day=%s, applied=%d, profiles=%d, spans=%d, new_mems=%d",
                day_key,
                stats["applied"],
                stats["profiles_updated"],
                stats["spans_consumed"],
                stats["new_memories_reviewed"],
            )
            return stats

    async def handle_session_closed(
        self,
        event: SessionClosedEvent,
        *,
        consolidation_mode: str = "normal",
        batch_min_msgs: int = 10,
    ) -> dict[str, int]:
        """订阅 SessionClosedEvent：
        - sleep_nightly（v1.14.0 默认）：白天 0-LLM 持久化观察区间，留待夜晚睡眠期单次全局巩固；
        - realtime（兼容模式）：按当前精力模式立即/蓄水/暂缓执行两阶段 Mem0 巩固；
        - off：完全跳过。
        """
        if not self._cfg.enable_background_consolidation:
            return {"applied": 0, "interesting_memories": 0}

        schedule = str(getattr(self._cfg, "consolidation_schedule", "sleep_nightly") or "sleep_nightly").strip().lower()
        if schedule == "off":
            return {"applied": 0, "interesting_memories": 0}

        if schedule == "sleep_nightly":
            async with self._consolidate_lock:
                if not event.observed_spans:
                    return {"applied": 0, "interesting_memories": 0}
                buffered = self.enqueue_sleep_observations(
                    event.observed_spans,
                    memo=event.short_term_memo or "",
                    now=event.ended_at or time.time(),
                )
                return {"applied": 0, "interesting_memories": 0, "buffered_for_sleep": buffered}

        async with self._consolidate_lock:
            if not event.observed_spans and not self._deferred_spans:
                return {"applied": 0, "interesting_memories": 0}

            if consolidation_mode == "paused":
                return {"applied": 0, "interesting_memories": 0}

            if consolidation_mode == "deferred":
                if event.observed_spans:
                    self._deferred_spans.extend(event.observed_spans)
                    if event.short_term_memo:
                        self._deferred_memos.append(event.short_term_memo)
                    self._deferred_spans = self._deferred_spans[-50:]
                    self._deferred_memos = self._deferred_memos[-12:]
                return {"applied": 0, "interesting_memories": 0}

            combined_spans = [*self._deferred_spans, *event.observed_spans]
            if not combined_spans:
                return {"applied": 0, "interesting_memories": 0}

            if consolidation_mode == "batched":
                est_msgs = sum(max(1, sp.end_seq - sp.start_seq + 1) for sp in combined_spans)
                if est_msgs < max(1, batch_min_msgs):
                    self._deferred_spans = combined_spans[-50:]
                    if event.short_term_memo:
                        self._deferred_memos.append(event.short_term_memo)
                        self._deferred_memos = self._deferred_memos[-12:]
                    return {"applied": 0, "interesting_memories": 0}

            merged_memos = [
                *self._deferred_memos,
                *([event.short_term_memo] if event.short_term_memo else []),
            ]
            merged_spans = self._merge_spans(combined_spans)
            transcript_blocks: list[str] = []
            query_seed_parts: list[str] = []
            seen_speaker_ids: list[str] = []

            for span in merged_spans:
                msgs = self._db.get_messages_range(
                    span.chat_id, span.start_seq, span.end_seq, limit=60
                )
                if not msgs:
                    continue
                chat_info = self._db.get_chat(span.chat_id)
                chat_label = chat_info.name if chat_info else span.chat_id
                lines = [f"=== 会话: {chat_label} ({span.chat_id}, 类型={span.chat_type}) ==="]
                for m in msgs:
                    if m.is_self:
                        speaker = f"我({self._bot_cfg.name if self._bot_cfg else 'Kat'})"
                    else:
                        if m.sender_id and m.sender_id != "system" and m.sender_id not in seen_speaker_ids:
                            seen_speaker_ids.append(m.sender_id)
                        if self._people is not None:
                            label = self._people.format_speaker_label(m.sender_id, m.sender_name)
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
                self._deferred_spans = []
                self._deferred_memos = []
                return {"applied": 0, "interesting_memories": 0}

            # v1.11.0 传入本轮发言人的已有印象档案 + 绑定人物标签记忆，修复旧版盲目覆写丢失历史特征的问题
            profile_context_lines: list[str] = []
            if self._people is not None and seen_speaker_ids:
                for uid in seen_speaker_ids[:10]:
                    prof = self._people.get(uid)
                    if prof is None:
                        continue
                    cname = prof.canonical_name or prof.last_nickname or uid
                    imp_txt = prof.impression or "(暂无印象)"
                    tagged = self._db.list_memories_by_person(uid, status="active", limit=2)
                    mem_hint = (
                        " | 已锚定记忆: " + "；".join(m.content[:36] for m in tagged)
                        if tagged
                        else ""
                    )
                    profile_context_lines.append(
                        f"- {cname}(id={uid}) [{prof.familiarity} | 好感 {prof.affinity:+.2f}]: {imp_txt}{mem_hint}"
                    )
            profiles_block = (
                "【本轮发言人已有印象档案（如更新 profile_updates.impression 请在原有印象上增量融合，勿丢失重要旧特征）】\n"
                + "\n".join(profile_context_lines)
                + "\n\n"
                if profile_context_lines
                else ""
            )

            memo_text = " | ".join(m for m in merged_memos if m) or "(无)"
            two_stage = bool(self._cfg.consolidation_two_stage)
            if two_stage:
                user_prompt = (
                    f"【本轮交接备忘】\n{memo_text}\n\n"
                    f"{profiles_block}"
                    f"【本轮亲眼看过的聊天片段】\n" + "\n\n".join(transcript_blocks)
                )
            else:
                seed_query = " ".join(query_seed_parts)[:400]
                existing = self._db.search_memories_fts(seed_query, limit=12)
                existing_block = (
                    "\n".join(
                        f"- id={m.id} [{m.scope_type}:{m.scope_id}/{m.category}] {m.content}"
                        for m, _ in existing
                    )
                    if existing
                    else "(暂无相关旧记忆)"
                )
                user_prompt = (
                    f"【本轮交接备忘】\n{memo_text}\n\n"
                    f"{profiles_block}"
                    f"【相关已有记忆】\n{existing_block}\n\n"
                    f"【本轮亲眼看过的聊天片段】\n" + "\n\n".join(transcript_blocks)
                )

            bot_name = self._bot_cfg.name if self._bot_cfg is not None else "Kat"
            system_prompt = (
                self._prompts.render("memory_consolidate", {"bot_name": bot_name})
                if self._prompts is not None
                else _CONSOLIDATION_SYSTEM_PROMPT
            )
            mem_level, mem_scene = resolve_subtask_thinking(
                self._thinking_cfg, "memory_consolidate"
            )
            try:
                resp = await self._llm.chat_safe(
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    role="memory",
                    temperature=0.2,
                    max_tokens=800,
                    thinking_level=mem_level,
                    usage_meta={
                        "session_id": event.session_id,
                        "thinking_level": mem_level,
                        "thinking_scene": mem_scene,
                        "thinking_enabled": mem_level != "off",
                    },
                )
            except Exception:
                # 仅在 llm.chat 成功后清空蓄水池；失败时保留待巩固区间（上限 50 段）供下次重试
                self._deferred_spans = combined_spans[-50:]
                self._deferred_memos = merged_memos[-12:]
                logger.exception("后台记忆巩固调用失败（已保留待巩固区间，不影响主运行）")
                return {"applied": 0, "interesting_memories": 0}

            self._deferred_spans = []
            self._deferred_memos = []
            try:
                return await self._process_consolidation_response(
                    resp.content, two_stage=two_stage, session_id=event.session_id
                )
            except Exception:
                logger.exception("后台记忆巩固应用结果异常（已忽略，不影响主运行）")
                return {"applied": 0, "interesting_memories": 0}

    async def _process_consolidation_response(
        self, raw_text: str, *, two_stage: bool = True, session_id: str = ""
    ) -> dict[str, int]:
        """解析阶段一输出：支持新版两阶段 Mem0 (`candidates`) 及旧版单阶段 (`operations`) 兼容格式。"""
        data = _extract_json(raw_text)
        if not isinstance(data, dict):
            return {"applied": 0, "interesting_memories": 0}

        # 若返回的是传统单阶段 operations（兼容自定义旧 Prompt 包与已有 Mock），直接执行
        if "operations" in data and "candidates" not in data:
            return await self._apply_consolidation_data(data)

        # 两阶段 Mem0：先落盘人物档案更新，再对每条候选原子事实逐条混合检索 Top-3 旧记忆
        prof_applied = self._apply_profile_updates(data.get("profile_updates"))
        raw_cands = data.get("candidates") or []
        if not isinstance(raw_cands, list):
            raw_cands = []
        candidates = [c for c in raw_cands if isinstance(c, dict) and str(c.get("content") or "").strip()]
        if not candidates:
            return {"applied": prof_applied, "interesting_memories": 0}

        # 逐条混合检索（FTS5 + Embedding RRF，不污染访问计数）
        matched_pairs: list[tuple[dict[str, Any], list[MemoryItem]]] = []
        any_existing_hit = False
        for cand in candidates[:12]:
            q = f"{str(cand.get('content') or '').strip()} {str(cand.get('keywords') or '').strip()}".strip()
            recall_res = await self.recall_detailed(q, top_k=3, touch=False)
            hits = [h.item for h in recall_res.hits]
            if hits:
                any_existing_hit = True
            matched_pairs.append((cand, hits))

        # 零碰撞快速路径：所有候选事实在记忆库里都无旧记忆碰撞 -> 直接转 ADD，省掉阶段二 LLM 调用
        if not two_stage or not any_existing_hit:
            direct_ops = [{"action": "ADD", **cand} for cand, _ in matched_pairs]
            res = await self._apply_consolidation_data({"operations": direct_ops})
            return {
                "applied": res["applied"] + prof_applied,
                "interesting_memories": res["interesting_memories"],
            }

        # 存在旧记忆碰撞：执行阶段二精确比对（ADD / UPDATE / INVALIDATE / SKIP）
        stage2_blocks: list[str] = []
        for idx, (cand, hits) in enumerate(matched_pairs, 1):
            cand_line = json.dumps(cand, ensure_ascii=False)
            if hits:
                old_lines = "\n".join(
                    f"  - id={m.id} [{m.scope_type}:{m.scope_id}/{m.category}] {m.content} (kw={m.keywords})"
                    for m in hits
                )
            else:
                old_lines = "  - (无相关旧记忆，可直接 ADD)"
            stage2_blocks.append(f"候选 #{idx}: {cand_line}\n匹配到的旧记忆：\n{old_lines}")

        stage2_user = "\n\n".join(stage2_blocks)
        bot_name = self._bot_cfg.name if self._bot_cfg is not None else "Kat"
        stage2_system = (
            self._prompts.render("memory_dedup", {"bot_name": bot_name})
            if self._prompts is not None
            else _CONSOLIDATION_STAGE2_PROMPT
        )
        mem_level2, mem_scene2 = resolve_subtask_thinking(
            self._thinking_cfg, "memory_consolidate"
        )
        resp2 = await self._llm.chat_safe(
            [
                {"role": "system", "content": stage2_system},
                {"role": "user", "content": stage2_user},
            ],
            role="memory",
            temperature=0.1,
            max_tokens=800,
            thinking_level=mem_level2,
            usage_meta={
                "session_id": session_id,
                "thinking_level": mem_level2,
                "thinking_scene": mem_scene2,
                "thinking_enabled": mem_level2 != "off",
            },
        )
        data2 = _extract_json(resp2.content)
        if not isinstance(data2, dict):
            return {"applied": prof_applied, "interesting_memories": 0}
        res2 = await self._apply_consolidation_data(data2)
        return {
            "applied": res2["applied"] + prof_applied,
            "interesting_memories": res2["interesting_memories"],
        }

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

    async def _apply_consolidation_ops(self, raw_text: str) -> dict[str, int]:
        data = _extract_json(raw_text)
        if not isinstance(data, dict):
            return {"applied": 0, "interesting_memories": 0}
        return await self._apply_consolidation_data(data)

    def _apply_profile_updates(self, prof_updates: Any) -> int:
        prof_applied = 0
        if self._people is not None and isinstance(prof_updates, list):
            for pu in prof_updates:
                if not isinstance(pu, dict):
                    continue
                try:
                    uid = str(pu.get("user_id") or "").strip()
                    if not uid:
                        continue
                    updated = self._people.update_impression(
                        uid,
                        impression=str(pu["impression"]).strip() if pu.get("impression") else None,
                        familiarity=str(pu["familiarity"]).strip() if pu.get("familiarity") else None,
                        affinity_delta=(
                            float(pu["affinity_delta"])
                            if pu.get("affinity_delta") is not None
                            else None
                        ),
                        fallback_nickname=str(pu.get("nickname") or uid),
                    )
                    if updated is not None:
                        prof_applied += 1
                    last_inter = str(pu.get("last_interaction") or "").strip()
                    if last_inter:
                        self._db.update_user_last_interaction(uid, last_inter)
                except Exception as exc:
                    logger.warning("跳过格式异常的人物档案更新 %r: %s", pu, exc)
        if prof_applied:
            logger.info("后台巩固顺带更新了 %d 位群成员印象档案", prof_applied)
        return prof_applied

    async def _apply_consolidation_data(self, data: dict[str, Any]) -> dict[str, int]:
        ops = data.get("operations") or []
        if not isinstance(ops, list):
            ops = []
        applied = 0
        interesting = 0
        for op in ops:
            if not isinstance(op, dict):
                continue
            try:
                action = str(op.get("action") or "").upper()
                if action == "SKIP":
                    continue
                if action == "ADD":
                    content = str(op.get("content") or "").strip()
                    if not content:
                        continue
                    cat = str(op.get("category") or "fact")
                    imp = float(op.get("importance") or 0.55)
                    raw_people = op.get("people") if op.get("people") is not None else op.get("person_ids")
                    pids = (
                        self._people.resolve_person_names_to_ids(raw_people)
                        if self._people is not None and raw_people
                        else (
                            [str(x).strip() for x in raw_people if str(x).strip()]
                            if isinstance(raw_people, list)
                            else []
                        )
                    )
                    await self.anote_impression(
                        content=content,
                        scope_type=str(op.get("scope_type") or "self"),
                        scope_id=str(op.get("scope_id") or "global"),
                        category=cat,
                        keywords=str(op.get("keywords") or ""),
                        importance=imp,
                        confidence=float(op.get("confidence") or 0.75),
                        ttl_days=float(op["ttl_days"]) if op.get("ttl_days") else None,
                        person_ids=pids,
                    )
                    applied += 1
                    if imp >= 0.7 or cat in ("meme", "preference", "relation"):
                        interesting += 1
                elif action == "UPDATE" and (op.get("target_id") is not None or op.get("id") is not None):
                    target_id = int(op["target_id"] if op.get("target_id") is not None else op["id"])
                    new_content = str(op.get("content") or "").strip() or None
                    new_keywords = str(op.get("keywords") or "") or None
                    new_vec = None
                    if new_content or new_keywords:
                        new_vec = await self._safe_embed_one(
                            f"{new_content or ''} {new_keywords or ''}".strip()
                        )
                    raw_people = op.get("people") if op.get("people") is not None else op.get("person_ids")
                    merged_pids: list[str] | None = None
                    if raw_people:
                        new_pids = (
                            self._people.resolve_person_names_to_ids(raw_people)
                            if self._people is not None
                            else ([str(x).strip() for x in raw_people if str(x).strip()] if isinstance(raw_people, list) else [])
                        )
                        existing_mem = self._db.get_memory(target_id)
                        prev_pids = existing_mem.person_ids if existing_mem else []
                        merged_pids = list(dict.fromkeys([*prev_pids, *new_pids]))
                    self._db.update_memory(
                        target_id,
                        content=new_content,
                        keywords=new_keywords,
                        importance=float(op["importance"]) if op.get("importance") is not None else None,
                        confidence=float(op["confidence"]) if op.get("confidence") is not None else None,
                        embedding=new_vec,
                        person_ids=merged_pids,
                    )
                    applied += 1
                elif action == "INVALIDATE" and (op.get("target_id") is not None or op.get("id") is not None):
                    inv_id = int(op["target_id"] if op.get("target_id") is not None else op["id"])
                    self._db.update_memory(inv_id, status="invalidated")
                    applied += 1
            except Exception as exc:
                logger.warning("跳过格式异常的后台记忆操作 %r: %s", op, exc)

        if applied:
            logger.info("后台记忆巩固完成，已应用 %d 条记忆更新", applied)

        prof_applied = self._apply_profile_updates(data.get("profile_updates"))
        return {
            "applied": applied + prof_applied,
            "interesting_memories": interesting,
            "profiles_updated": prof_applied,
        }

    def run_decay_maintenance(self) -> int:
        """休息期周期维护：批量归档 TTL 过期记忆，并按最久未访问正序将衰减到阈值以下的记忆转入软归档。"""
        now = time.time()
        archived = self._db.archive_expired_memories(now)
        for item in self._db.list_oldest_active_memories(limit=500):
            score = self.compute_retention(item, now)
            if score < self._cfg.archive_score_threshold:
                self._db.update_memory(item.id, status="archived")
                archived += 1
        if archived:
            logger.info("休息期记忆维护：已软归档 %d 条淡忘/过期记忆", archived)
        return archived


# 向后兼容别名
MemoryManager = LongTermMemoryState
