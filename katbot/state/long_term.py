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
from bisect import bisect_right
from dataclasses import dataclass, field
from operator import itemgetter
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from ..config import BotIdentityConfig, HorizonConfig, MemoryConfig, ThinkingConfig
from ..llm.base import BaseLLMClient
from ..llm.thinking import resolve_subtask_thinking, thinking_budget_for_level
from ..store.db import KatBotDB, tokenize_for_fts, unpack_embedding
from ..store.models import HandoffState, MemoryItem, ObservedSpan, PlanItem, SessionClosedEvent
from ..utils import format_relative_time
from .planner import sleep_consolidation_calendar_status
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


def _extract_json(raw_text: str, *, strict: bool = False) -> dict[str, Any] | None:
    """提取纯 JSON 或 fenced JSON；实时兼容旧提示词时才从混合文本中扫描。"""
    text = (raw_text or "").strip()
    if not text:
        return None
    if strict:
        fence = _FENCED_JSON_RE.fullmatch(text)
        try:
            parsed = json.loads(fence.group(1) if fence else text)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None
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

@dataclass(slots=True)
class _PreparedConsolidation:
    operations: list[tuple[int | None, dict[str, Any]]] = field(default_factory=list)
    profiles: list[tuple[str, dict[str, Any], str]] = field(default_factory=list)



class LongTermMemoryState:
    """长期记忆库状态管理器（隶属 katbot.state）。"""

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
        self._deferred_generation: int | None = None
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
        if not self._cfg.enable_background_consolidation:
            return
        schedule = self._cfg.consolidation_schedule.strip().lower()
        if schedule == "sleep_nightly":
            self.enqueue_sleep_observations([span])
            return
        if schedule == "off":
            return
        self._update_deferred_generation(self._db.memory_work_generation())
        self._deferred_spans.append(span)
        if len(self._deferred_spans) > 96:
            self._deferred_spans = self._deferred_spans[-64:]

    def _format_person_tag_prefix(self, person_ids: list[str]) -> str:
        """将记忆关联的底层 user_id 标签渲染为最新全局唯一称呼前缀（改名自动同步）。"""
        if not person_ids:
            return ""
        if self._people is not None:
            names = self._people.resolve_ids_to_canonical_names(person_ids[:4])
        else:
            names = list(dict.fromkeys(
                (prof.canonical_name or prof.last_nickname or uid) if (prof := self._db.get_user_profile(uid)) else uid
                for uid in person_ids[:4]
            ))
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
        category: str = "",
        extra_person_ids: list[str] | None = None,
        now: float | None = None,
        expected_generation: int | None = None,
    ) -> MemoryItem | None:
        """将达标或模型显式指定的中期记忆池条目晋升进长期记忆库（保留全部人物标签 + 混合检索查重合并）。"""
        generation = self._db.memory_work_generation()
        if expected_generation is not None and generation != expected_generation:
            return None

        def still_current() -> bool:
            return (
                self._db.memory_work_generation() == generation
                and self._db.get_plan(item.id) == item
            )

        text = " ".join((item.content or "").strip().split())
        if not text:
            return None
        pids = list(
            dict.fromkeys(
                str(u).strip()
                for u in (*(item.person_ids or []), *(extra_person_ids or []))
                if str(u).strip()
            )
        )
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
                with self._db.atomic(immediate=True):
                    if not still_current():
                        return None
                    current = self._db.get_memory(hit.item.id)
                    if current is None:
                        return None
                    merged_pids = list(dict.fromkeys([*current.person_ids, *pids]))
                    new_imp = min(0.95, max(current.importance, 0.65) + 0.05)
                    self._db.update_memory(current.id, importance=new_imp, person_ids=merged_pids)
                    self._db.touch_memories([current.id])
                    return self._db.get_memory(current.id)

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

        hits = max(0, int(item.use_count), int(item.boost_count))
        imp = min(
            0.88,
            max(0.62, 0.56 + 0.07 * hits + 0.16 * float(item.base_priority)),
        )
        resolved_cat = (
            category.strip().lower()
            if (category or "").strip().lower() in ("fact", "preference", "episode", "meme", "relation")
            else "episode"
        )
        embedding = await self._safe_embed_one(f"{text} {kw}".strip())
        with self._db.atomic(immediate=True):
            if not still_current():
                return None
            mem = self.note_impression(
                content=text,
                scope_type=scope_type,
                scope_id=scope_id,
                category=resolved_cat,
                keywords=kw,
                importance=round(imp, 3),
                confidence=0.85,
                embedding=embedding,
                person_ids=pids,
            )
        logger.info("中期记忆池条目 #%d 晋升至长期记忆 #%d (cat=%s, people=%s)", item.id, mem.id, resolved_cat, pids)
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
            header = "【脑海里顺带浮现的相关印象（含零星联想）】"
        else:
            header = "【脑海里顺带浮现的相关印象】"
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
        return "【脑海里随机飘过的零星联想】\n" + "\n".join(spark_lines)

    # ------------------------------------------------------------------
    # 3. 后台异步巩固（v1.14.0 昼夜双轨：白天持久化观察区间，夜晚睡眠期单次全局巩固）
    # ------------------------------------------------------------------

    @staticmethod
    def _local_day_key(ts: float) -> str:
        return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d")

    def _load_sleep_queue(self) -> tuple[dict[str, ObservedSpan], dict[str, str]]:
        raw = self._db.get_state(KatBotDB.SLEEP_QUEUE_KEY) or {}
        spans: dict[str, ObservedSpan] = {}
        for idx, item in enumerate(raw.get("spans") or []):
            if not isinstance(item, dict):
                continue
            cid = str(item.get("chat_id") or "").strip()
            try:
                start = int(item.get("start_seq") or 0)
                end = int(item.get("end_seq") or 0)
            except (TypeError, ValueError):
                continue
            if cid and 0 < start <= end:
                spans[item.get("id") or f"legacy:{idx}"] = ObservedSpan(
                    chat_id=cid, chat_type=str(item.get("chat_type") or "group"),
                    start_seq=start, end_seq=end, mode=str(item.get("mode") or "verbatim"),
                )
        memos: dict[str, str] = {}
        for idx, item in enumerate(raw.get("memos") or []):
            if isinstance(item, dict):
                memos[item["id"]] = item["text"]
            elif isinstance(item, str) and item.strip():
                memos[f"legacy:{idx}"] = item.strip()
        return spans, memos

    def _save_sleep_queue(
        self, spans: dict[str, ObservedSpan], memos: dict[str, str], now: float,
    ) -> None:
        if not spans and not memos:
            self._db.delete_state(KatBotDB.SLEEP_QUEUE_KEY)
            return
        self._db.set_state(KatBotDB.SLEEP_QUEUE_KEY, {
            "spans": [
                {
                    "id": key, "chat_id": sp.chat_id, "chat_type": sp.chat_type,
                    "start_seq": sp.start_seq, "end_seq": sp.end_seq, "mode": sp.mode,
                }
                for key, sp in spans.items()
            ],
            "memos": [{"id": key, "text": memo} for key, memo in memos.items()],
            "updated_at": float(now),
        })

    def _ack_sleep_queue(
        self, span_ids: set[str], memo_ids: set[str],
        consumed_ranges: dict[str, list[tuple[int, int]]], now: float,
    ) -> None:
        if not span_ids and not memo_ids:
            return
        spans, memos = self._load_sleep_queue()
        for key in span_ids:
            span = spans.get(key)
            if span is None:
                continue
            # Merged spans are disjoint and ordered within each chat. A later
            # rendered span cannot acknowledge the truncated tail of an earlier one.
            ranges = consumed_ranges.get(span.chat_id, ())
            pos = bisect_right(ranges, span.start_seq, key=itemgetter(0))
            if not pos:
                continue
            through = ranges[pos - 1][1]
            if through >= span.end_seq:
                del spans[key]
            elif through >= span.start_seq:
                span.start_seq = through + 1
        for key in memo_ids:
            memos.pop(key, None)
        self._save_sleep_queue(spans, memos, now)

    def _load_sleep_state(self) -> dict[str, Any]:
        raw = self._db.get_state(self._SLEEP_STATE_KEY)
        if not isinstance(raw, dict):
            return {
                "last_run_at": 0.0,
                "last_run_day": "",
                "last_run_id": "",
                "last_stats": {},
                "fail_day": "",
                "fail_count": 0,
                "last_fail_at": 0.0,
                "last_fail_reason": "",
            }
        return {
            "last_run_at": float(raw.get("last_run_at") or 0.0),
            "last_run_day": str(raw.get("last_run_day") or ""),
            "last_run_id": str(raw.get("last_run_id") or ""),
            "last_stats": raw.get("last_stats") if isinstance(raw.get("last_stats"), dict) else {},
            "fail_day": str(raw.get("fail_day") or ""),
            "fail_count": max(0, int(raw.get("fail_count") or 0)),
            "last_fail_at": float(raw.get("last_fail_at") or 0.0),
            "last_fail_reason": str(raw.get("last_fail_reason") or ""),
        }

    def _save_sleep_state(self, *, run_at: float, day_key: str, run_id: str, stats: dict[str, Any]) -> None:
        self._db.set_state(
            self._SLEEP_STATE_KEY,
            {
                "last_run_at": float(run_at),
                "last_run_day": str(day_key),
                "last_run_id": run_id,
                "last_stats": dict(stats),
                "fail_day": "",
                "fail_count": 0,
                "last_fail_at": 0.0,
                "last_fail_reason": "",
            },
        )

    def _record_sleep_failure(self, *, ts: float, day_key: str, reason: str) -> int:
        """记录当晚失败次数与时间，防止截断/异常导致整夜死循环重试烧 Token。"""
        st = self._load_sleep_state()
        new_count = (st["fail_count"] + 1) if st["fail_day"] == day_key else 1
        try:
            self._db.set_state(
                self._SLEEP_STATE_KEY,
                {
                    "last_run_at": st["last_run_at"],
                    "last_run_day": st["last_run_day"],
                    "last_run_id": st["last_run_id"],
                    "last_stats": st["last_stats"],
                    "fail_day": str(day_key),
                    "fail_count": new_count,
                    "last_fail_at": float(ts),
                    "last_fail_reason": str(reason or "")[:200],
                },
            )
        except Exception:
            logger.debug("记录睡眠整理失败计数时写入 runtime_state 失败（已忽略）", exc_info=True)
        return new_count

    def enqueue_sleep_observations(
        self,
        spans: list[ObservedSpan],
        memo: str = "",
        *,
        now: float | None = None,
        expected_generation: int | None = None,
    ) -> int:
        """白天 Session 结束时 0-Token 持久化待整理观察区间（重启不丢，严守所见即所记），并顺手演进在场人熟络度。"""
        ts = now if now is not None else time.time()
        with self._db.atomic(immediate=True):
            if expected_generation is not None and self._db.memory_work_generation() != expected_generation:
                return 0
            pending_spans, pending_memos = self._load_sleep_queue()
            # Independent IDs distinguish fresh enqueues even when they repeat captured evidence.
            pending_spans.update((uuid4().hex, span) for span in spans if 0 < span.start_seq <= span.end_seq)
            clean_memo = (memo or "").strip()[:160]
            if clean_memo:
                pending_memos[uuid4().hex] = clean_memo
            self._save_sleep_queue(pending_spans, pending_memos, ts)

            # 顺手推进本轮发言人熟络度，最多处理 12 位。
            if self._people is not None and spans:
                seen_uids: set[str] = set()
                for sp in spans:
                    for m in self._db.get_messages_range(sp.chat_id, sp.start_seq, sp.end_seq, limit=40):
                        if m.is_self or not m.sender_id or m.sender_id == "system" or m.sender_id in seen_uids:
                            continue
                        seen_uids.add(m.sender_id)
                        self._people.maybe_auto_promote_familiarity(m.sender_id, now=ts)
                        if len(seen_uids) >= 12:
                            return len(pending_spans)
        return len(pending_spans)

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
            "fail_day": st["fail_day"],
            "fail_count": st["fail_count"],
            "last_fail_at": st["last_fail_at"],
            "last_fail_reason": st["last_fail_reason"],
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
        reason = sleep_consolidation_calendar_status(
            ts, last_run_at=st["last_run_at"], last_run_day=st["last_run_day"],
            min_interval_hours=self._cfg.sleep_consolidation_min_interval_hours,
        )
        if reason != "due":
            return False, reason
        day_key = self._local_day_key(ts)
        max_fail = max(1, int(getattr(self._cfg, "sleep_consolidation_max_retries_per_night", 2) or 2))
        backoff_sec = max(0.0, float(getattr(self._cfg, "sleep_consolidation_retry_backoff_sec", 1800.0) or 0.0))
        if st["fail_day"] == day_key:
            if st["fail_count"] >= max_fail:
                return False, f"retry_limit_reached({st['fail_count']}/{max_fail})"
            if backoff_sec > 0.0 and st["last_fail_at"] > 0.0 and (ts - st["last_fail_at"]) < backoff_sec:
                return False, "retry_backoff"
        spans, memos = self._load_sleep_queue()
        since_ts = st["last_run_at"] if st["last_run_at"] > 0 else (ts - 86400.0)
        new_mems = self._db.list_memories_created_since(since_ts, limit=1)
        if not spans and not memos and not new_mems:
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
        merged_spans = self._merge_spans(list(queued_spans.values()))
        consumed_ranges: dict[str, list[tuple[int, int]]] = {}
        spans_consumed = 0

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
                consumed_ranges.setdefault(span.chat_id, []).append((span.start_seq, span.end_seq))
                continue
            chat_info = self._db.get_chat(span.chat_id)
            chat_label = chat_info.name if chat_info else span.chat_id
            header = f"=== 会话: {chat_label} ({span.chat_id}, 类型={span.chat_type}) ==="
            lines = [header]
            span_chars = len(header)
            last_seq = 0
            block_speakers: list[str] = []
            block_seeds: list[str] = []
            for m in msgs:
                if m.is_self:
                    speaker = f"我({self._bot_cfg.name if self._bot_cfg else 'Kat'})"
                else:
                    if self._people is not None:
                        label = self._people.format_speaker_label(m.sender_id, m.sender_name, create_profile=False)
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
                if not m.is_self and m.sender_id and m.sender_id != "system":
                    block_speakers.append(m.sender_id)
                span_chars += len(line) + 1
                last_seq = m.seq
                block_seeds.append(m.content[:30])
            block = "\n".join(lines)
            if used_chars + len(block) > max_chars and transcript_blocks:
                break
            transcript_blocks.append(block)
            used_chars += len(block)
            seen_speaker_ids.extend(uid for uid in block_speakers if uid not in seen_speaker_ids)
            query_seed_parts.extend(block_seeds)
            through = span.end_seq if len(msgs) < 60 and last_seq == msgs[-1].seq else last_seq
            consumed_ranges.setdefault(span.chat_id, []).append((span.start_seq, through))
            spans_consumed += 1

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
        profile_ids = set(seen_speaker_ids)
        if self._people is not None:
            ordered_uids: list[str] = list(seen_speaker_ids)
            for p in self._db.list_user_profiles(limit=max_profs * 2):
                if p.user_id not in ordered_uids and (p.updated_at >= since_ts or p.impression):
                    ordered_uids.append(p.user_id)
            for uid in ordered_uids[:max_profs]:
                prof = self._people.get(uid)
                if prof is None:
                    continue
                profile_ids.add(uid)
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
            f"{plans_text.strip()}\n（说明：中期记忆池仅保留 1~3 轮活跃期的短期热事；可在 midterm_actions 中将确实值得长期记住的条目 promote 进长期库，或把已过时/无用的条目 drop 清理）"
            if (plans_text or "").strip()
            else "【中期记忆池】\n(空)"
        )
        selected_memos = dict(list(queued_memos.items())[:10])
        memos_line = " | ".join(selected_memos.values()) or "(无)"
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
            "spans_consumed": spans_consumed,
            "span_ids": set(queued_spans),
            "memo_ids": set(selected_memos),
            "consumed_ranges": consumed_ranges,
            "profile_ids": profile_ids,
            "transcript_blocks": transcript_blocks,
            "new_mems": new_mems,
            "selected_mems": selected_mems,
            "has_new": bool(transcript_blocks or new_mems or selected_memos),
        }

    async def run_sleep_consolidation(
        self,
        *,
        plans_text: str = "",
        force: bool = False,
        now: float | None = None,
        expected_generation: int | None = None,
    ) -> dict[str, Any]:
        """v1.14.0 夜晚睡眠全局单次记忆巩固（Sleep Replay）：
        一次性注入：人格底色 + 当前中期记忆池 + 今日新增与相关旧记忆 + 活跃群友档案 + 今日已观察片段精选。
        """
        ts = now if now is not None else time.time()
        async with self._consolidate_lock:
            # Read evidence and its generation from one WAL snapshot. Never hold it across an await.
            with self._db.atomic():
                generation = self._db.memory_work_generation()
                if expected_generation is not None and generation != expected_generation:
                    return {"ran": False, "skipped_reason": "memory_reset", "applied": 0}
                if not force:
                    due, reason = self.should_run_sleep_consolidation(ts)
                    if not due:
                        return {"ran": False, "skipped_reason": reason, "applied": 0}
                elif not self._cfg.enable_background_consolidation:
                    return {"ran": False, "skipped_reason": "disabled", "applied": 0}
                last_run_id = self._load_sleep_state().get("last_run_id", "")
                payload = self.build_sleep_consolidation_payload(plans_text=plans_text, now=ts)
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
            run_id = f"sleep_{day_key}_{uuid4().hex}"
            sleep_level, sleep_scene = resolve_subtask_thinking(
                self._thinking_cfg, "sleep_consolidate"
            )
            # 推理模型的 max_tokens 包含 reasoning + JSON 正文，必须为思考预算留足余量防截断死循环
            think_budget = thinking_budget_for_level(self._thinking_cfg, sleep_level)
            sleep_max_tokens = max(1400, min(8192, think_budget + 1400))
            try:
                resp = await self._llm.chat_safe(
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    role="memory",
                    temperature=0.25,
                    max_tokens=sleep_max_tokens,
                    thinking_level=sleep_level,
                    usage_meta={
                        "session_id": run_id,
                        "thinking_level": sleep_level,
                        "thinking_scene": sleep_scene,
                        "thinking_enabled": sleep_level != "off",
                    },
                )
            except Exception as exc:
                fail_cnt = self._record_sleep_failure(ts=ts, day_key=day_key, reason=f"llm_error: {exc}")
                logger.exception(
                    "夜晚睡眠全局记忆整理调用失败（今夜第 %d 次，已保留待整理队列）",
                    fail_cnt,
                )
                return {
                    "ran": False,
                    "skipped_reason": f"llm_error: {exc}",
                    "applied": 0,
                    "fail_count": fail_cnt,
                }

            try:
                if self._db.memory_work_generation() != generation:
                    return {"ran": False, "skipped_reason": "memory_reset", "applied": 0}
                data = _extract_json(resp.content, strict=True)
                if resp.finish_reason != "stop" or data is None:
                    raise ValueError(
                        f"incomplete consolidation response (finish_reason={resp.finish_reason!r})"
                    )
                prepared = await self._prepare_consolidation(
                    data,
                    targets={m.id: m for m in payload["selected_mems"]},
                    profile_ids=payload["profile_ids"],
                )
                raw_midterm_actions = data.get("midterm_actions")
                parsed_midterm_actions: list[dict[str, Any]] = []
                if isinstance(raw_midterm_actions, list):
                    for row in raw_midterm_actions[:16]:
                        if not isinstance(row, dict):
                            continue
                        act = str(row.get("action") or "").strip().lower()
                        if act not in ("promote", "drop"):
                            continue
                        raw_pid = row.get("id") if row.get("id") is not None else row.get("note_id")
                        try:
                            pid = int(str(raw_pid).lstrip("#").strip())
                        except (TypeError, ValueError):
                            continue
                        if pid > 0:
                            parsed_midterm_actions.append(
                                {
                                    "id": pid,
                                    "action": act,
                                    "category": str(row.get("category") or "").strip().lower(),
                                }
                            )
                usage = resp.usage or {}
                with self._db.atomic(immediate=True):
                    if self._db.memory_work_generation() != generation:
                        return {"ran": False, "skipped_reason": "memory_reset", "applied": 0}
                    if self._load_sleep_state().get("last_run_id", "") != last_run_id:
                        return {"ran": False, "skipped_reason": "superseded", "applied": 0}
                    res = self._commit_consolidation(prepared)
                    self._ack_sleep_queue(
                        payload["span_ids"], payload["memo_ids"], payload["consumed_ranges"], ts,
                    )
                    stats = {
                        "ran": True,
                        "day_key": day_key,
                        **res,
                        "spans_consumed": payload["spans_consumed"],
                        "new_memories_reviewed": len(payload["new_mems"]),
                        "total_memories_reviewed": len(payload["selected_mems"]),
                        "midterm_actions": parsed_midterm_actions,
                        "effective_tokens": self._db.sum_session_effective_tokens(run_id, role="memory"),
                        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                        "cached_tokens": int(usage.get("cached_tokens") or 0),
                        "completion_tokens": int(usage.get("completion_tokens") or 0),
                    }
                    self._save_sleep_state(run_at=ts, day_key=day_key, run_id=run_id, stats=stats)
            except ValueError as exc:
                fail_cnt = self._record_sleep_failure(ts=ts, day_key=day_key, reason=f"invalid_response: {exc}")
                logger.warning("夜晚睡眠整理结果无效（今夜第 %d 次，已保留待整理队列）: %s", fail_cnt, exc)
                return {"ran": False, "skipped_reason": "invalid_response", "applied": 0, "fail_count": fail_cnt}
            except Exception as exc:
                fail_cnt = self._record_sleep_failure(ts=ts, day_key=day_key, reason=f"apply_error: {exc}")
                logger.exception("夜晚睡眠整理应用失败（今夜第 %d 次，已保留待整理队列）", fail_cnt)
                return {"ran": False, "skipped_reason": "apply_error", "applied": 0, "fail_count": fail_cnt}
            logger.info(
                "夜晚睡眠全局记忆整理完成: day=%s, applied=%d, profiles=%d, spans=%d, new_mems=%d",
                day_key,
                stats["applied"],
                stats["profiles_updated"],
                stats["spans_consumed"],
                stats["new_memories_reviewed"],
            )
            return stats

    def _update_deferred_generation(self, generation: int) -> None:
        if self._deferred_generation != generation:
            self._deferred_spans.clear()
            self._deferred_memos.clear()
            self._deferred_generation = generation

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
            if not event.observed_spans:
                return {"applied": 0, "interesting_memories": 0}
            buffered = self.enqueue_sleep_observations(
                event.observed_spans,
                memo=event.short_term_memo or "",
                now=event.ended_at or time.time(),
                expected_generation=event.memory_generation,
            )
            return {"applied": 0, "interesting_memories": 0, "buffered_for_sleep": buffered}

        async with self._consolidate_lock:
            generation = self._db.memory_work_generation()
            self._update_deferred_generation(generation)
            if event.memory_generation is not None and event.memory_generation != generation:
                return {"applied": 0, "interesting_memories": 0}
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
                            label = self._people.format_speaker_label(m.sender_id, m.sender_name, create_profile=False)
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
            targets: dict[int, MemoryItem] = {}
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
                targets = {m.id: m for m, _ in existing}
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
            self._deferred_spans = []
            self._deferred_memos = []
            succeeded = False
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
                if resp.finish_reason != "stop":
                    raise ValueError("incomplete consolidation response")
                result = await self._process_consolidation_response(
                    resp.content, two_stage=two_stage, session_id=event.session_id,
                    generation=generation, targets=targets, profile_ids=set(seen_speaker_ids),
                )
                succeeded = True
                return result
            except Exception:
                logger.exception("后台记忆巩固失败（已保留待巩固区间）")
                return {"applied": 0, "interesting_memories": 0}
            finally:
                current_generation = self._db.memory_work_generation()
                self._update_deferred_generation(current_generation)
                if not succeeded and current_generation == generation:
                    self._deferred_spans = [*combined_spans, *self._deferred_spans][-50:]
                    self._deferred_memos = [*merged_memos, *self._deferred_memos][-12:]

    async def _process_consolidation_response(
        self, raw_text: str, *, two_stage: bool = True, session_id: str = "",
        generation: int | None = None, targets: dict[int, MemoryItem] | None = None,
        profile_ids: set[str] | None = None,
    ) -> dict[str, int]:
        """运行实时 Mem0；等所有模型与向量化完成后再写入。"""
        current_generation = self._db.memory_work_generation()
        if generation is None:
            generation = current_generation
        if generation != current_generation:
            return {"applied": 0, "interesting_memories": 0}
        data = _extract_json(raw_text)
        if data is None:
            raise ValueError("invalid consolidation response")
        if "operations" in data or not two_stage or ("candidates" not in data and "profile_updates" in data):
            return await self._apply_consolidation_data(data, generation, targets or {}, profile_ids)

        candidates = data.get("candidates")
        if not isinstance(candidates, list):
            raise ValueError("invalid candidates")
        candidates = candidates[:12]
        usable_candidates = [
            row for row in candidates
            if isinstance(row, dict) and isinstance(row.get("content"), str) and row["content"].strip()
        ]
        if not usable_candidates:
            return await self._apply_consolidation_data(dict(data, candidates=candidates), generation, {}, profile_ids)

        matched_pairs: list[tuple[dict[str, Any], list[MemoryItem]]] = []
        selected: dict[int, MemoryItem] = {}
        for cand in usable_candidates:
            q = f"{str(cand.get('content') or '').strip()} {str(cand.get('keywords') or '').strip()}".strip()
            recall_res = await self.recall_detailed(q, top_k=3, touch=False)
            hits = [h.item for h in recall_res.hits]
            selected.update((m.id, m) for m in hits)
            matched_pairs.append((cand, hits))

        if not selected:
            return await self._apply_consolidation_data(dict(data, candidates=candidates), generation, {}, profile_ids)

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
        if resp2.finish_reason != "stop" or data2 is None or "operations" not in data2:
            raise ValueError("invalid dedup response")
        data2["profile_updates"] = data.get("profile_updates", [])
        return await self._apply_consolidation_data(data2, generation, selected, profile_ids)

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

    async def _apply_consolidation_data(
        self, data: dict[str, Any], generation: int, targets: dict[int, MemoryItem],
        profile_ids: set[str] | None,
    ) -> dict[str, int]:
        prepared = await self._prepare_consolidation(data, targets=targets, profile_ids=profile_ids, strict=False)
        with self._db.atomic(immediate=True):
            if self._db.memory_work_generation() != generation:
                return {"applied": 0, "interesting_memories": 0}
            return self._commit_consolidation(prepared)

    async def _prepare_consolidation(
        self, data: dict[str, Any], *, targets: dict[int, MemoryItem], profile_ids: set[str] | None,
        strict: bool = True,
    ) -> _PreparedConsolidation:
        def text(row: dict[str, Any], key: str) -> str | None:
            value = row.get(key)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{key} must be a string")
            return value.strip() if value is not None else None

        def number(row: dict[str, Any], key: str, default: float | None = None) -> float | None:
            value = row.get(key)
            if value is None:
                return default
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number")
            return float(value)

        invalid = False

        def reject(exc: ValueError | OverflowError) -> None:
            nonlocal invalid
            if strict:
                raise exc
            invalid = True
            logger.warning("跳过格式异常的实时记忆巩固输出: %s", exc)

        ops = data.get("operations")
        if "operations" not in data:
            candidates = data.get("candidates", [])
            if isinstance(candidates, list):
                ops = [{**row, "action": "ADD"} if isinstance(row, dict) else row for row in candidates]
            if "candidates" not in data and (strict or "profile_updates" not in data):
                raise ValueError("operations must be a list")
        if not isinstance(ops, list):
            reject(ValueError("operations must be a list"))
            ops = []
        profiles = data.get("profile_updates", [])
        if not isinstance(profiles, list):
            reject(ValueError("profile_updates must be a list"))
            profiles = []

        prepared = _PreparedConsolidation()
        embed_texts: list[str] = []
        embed_operations: list[dict[str, Any]] = []
        staged_text: dict[int, tuple[str, str]] = {}
        accepted_skip = False

        def prepare_operation(op: Any) -> None:
            nonlocal accepted_skip
            if not isinstance(op, dict):
                raise ValueError("operation must be an object")
            action = (text(op, "action") or "").upper()
            if action == "SKIP":
                accepted_skip = True
                return
            target_id = None
            if action in ("UPDATE", "INVALIDATE"):
                target_id = op.get("target_id")
                if target_id is None:
                    target_id = op.get("id")
                if type(target_id) is not int or target_id not in targets:
                    raise ValueError("operation targets a memory not supplied for review")
                if action == "INVALIDATE":
                    prepared.operations.append((target_id, {"status": "invalidated"}))
                    return
            elif action != "ADD":
                raise ValueError(f"unknown memory operation: {action}")
            content = text(op, "content")
            if content == "" or (action == "ADD" and content is None):
                raise ValueError("memory content must not be empty")
            keywords = text(op, "keywords")
            raw_people = op.get("people")
            if raw_people is None:
                raw_people = op.get("person_ids")
            if raw_people is not None and not (
                isinstance(raw_people, str)
                or isinstance(raw_people, list) and all(isinstance(uid, str) for uid in raw_people)
            ):
                raise ValueError("people must contain names or IDs")
            pids = (
                self._people.resolve_person_names_to_ids(raw_people)
                if self._people is not None
                else [uid.strip() for uid in raw_people if uid.strip()] if isinstance(raw_people, list) else []
            )
            if target_id is None:
                scope_type = text(op, "scope_type") or "self"
                scope_id = text(op, "scope_id") or ("global" if scope_type == "self" else "")
                if scope_type not in ("user", "group", "self") or not scope_id:
                    raise ValueError("invalid memory scope")
                fields = {
                    "content": content, "keywords": keywords or "", "scope_type": scope_type,
                    "scope_id": scope_id, "category": text(op, "category") or "fact",
                    "importance": number(op, "importance", 0.55), "confidence": number(op, "confidence", 0.75),
                    "ttl_days": number(op, "ttl_days"), "person_ids": pids,
                }
                embedding_text = f"{content} {keywords or ''}".strip()
            else:
                fields = {
                    "content": content, "keywords": keywords,
                    "importance": number(op, "importance"), "confidence": number(op, "confidence"),
                    "person_ids": pids or None,
                }
                embedding_text = ""
                if content is not None or keywords is not None:
                    item = targets[target_id]
                    prev_content, prev_keywords = staged_text.get(target_id, (item.content, item.keywords))
                    final_content = content if content is not None else prev_content
                    final_keywords = keywords if keywords is not None else prev_keywords
                    staged_text[target_id] = final_content, final_keywords
                    embedding_text = f"{final_content} {final_keywords}".strip()
            prepared.operations.append((target_id, fields))
            if embedding_text:
                embed_texts.append(embedding_text)
                embed_operations.append(fields)

        def prepare_profile(row: Any) -> None:
            if not isinstance(row, dict):
                raise ValueError("profile update must be an object")
            uid = text(row, "user_id")
            if not uid or (profile_ids is not None and uid not in profile_ids):
                raise ValueError("profile update targets a person not supplied for review")
            fields = {
                "impression": text(row, "impression"), "familiarity": text(row, "familiarity"),
                "affinity_delta": number(row, "affinity_delta"), "fallback_nickname": text(row, "nickname") or uid,
            }
            prepared.profiles.append((uid, fields, text(row, "last_interaction") or ""))

        for op in ops:
            try:
                prepare_operation(op)
            except (ValueError, OverflowError) as exc:
                reject(exc)
        for row in profiles:
            try:
                prepare_profile(row)
            except (ValueError, OverflowError) as exc:
                reject(exc)
        if invalid and not (prepared.operations or prepared.profiles or accepted_skip):
            raise ValueError("no valid operations or profile updates")

        if embed_texts:
            vectors = await self._llm.embed(embed_texts)
            if vectors is not None and (
                len(vectors) != len(embed_texts)
                or any(not v or len(v) != len(vectors[0]) or not all(math.isfinite(x) for x in v) for v in vectors)
            ):
                raise ValueError("incomplete or invalid memory embeddings")
            for idx, fields in enumerate(embed_operations):
                # An optional missed embedding must not leave a vector for the old text.
                fields["embedding"] = vectors[idx] if vectors is not None else []
        return prepared

    def _commit_consolidation(self, prepared: _PreparedConsolidation) -> dict[str, int]:
        applied = interesting = profiles_updated = 0
        for target_id, fields in prepared.operations:
            if target_id is None:
                self.note_impression(**fields)
                if fields["importance"] >= 0.7 or fields["category"] in ("meme", "preference", "relation"):
                    interesting += 1
            else:
                current = self._db.get_memory(target_id)
                if current is None:
                    raise ValueError("reviewed memory disappeared before consolidation committed")
                if pids := fields.get("person_ids"):
                    fields["person_ids"] = list(dict.fromkeys([*current.person_ids, *pids]))
                self._db.update_memory(target_id, **fields)
            applied += 1
        if self._people is not None:
            for uid, fields, last_interaction in prepared.profiles:
                if self._people.update_impression(uid, exact_id=True, **fields) is not None:
                    profiles_updated += 1
                if last_interaction:
                    self._db.update_user_last_interaction(uid, last_interaction)
        return {
            "applied": applied + profiles_updated,
            "interesting_memories": interesting,
            "profiles_updated": profiles_updated,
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
