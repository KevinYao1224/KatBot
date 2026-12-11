"""单文件 SQLite (WAL) 存储实现：承载消息流、游标、长期记忆(FTS5)、速览缓存与状态。"""

from __future__ import annotations

import array
import json
import re
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .models import (
    ChatInfo,
    HandoffState,
    LastWakeRecord,
    MemoryItem,
    Message,
    PlanItem,
    UnreadSummary,
    UserProfile,
)


def pack_embedding(vector: list[float] | None) -> bytes | None:
    """将浮点向量序列化为紧凑的 float32 字节串（4 字节/维，零外部依赖）。"""
    if not vector:
        return None
    return array.array("f", vector).tobytes()


def unpack_embedding(blob: bytes | None) -> array.array:
    """将 SQLite BLOB 反序列化为 float32 数组。"""
    arr = array.array("f")
    if blob:
        arr.frombytes(blob)
    return arr

_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_ASCII_RE = re.compile(r"[a-zA-Z0-9_]+")


def tokenize_for_fts(text: str) -> str:
    """零依赖中英文混合分词器（供 SQLite FTS5 使用）。

    策略：
    - 英文/数字按词保留小写；
    - 连续中文生成 unigram + bigram，确保不装外部扩展也能准确命中中文词组与短语。
    """
    if not text:
        return ""
    tokens: list[str] = []
    for m in _ASCII_RE.findall(text.lower()):
        tokens.append(m)
    for seg in _CJK_RE.findall(text):
        if len(seg) == 1:
            tokens.append(seg)
        else:
            for i in range(len(seg)):
                tokens.append(seg[i])
                if i + 1 < len(seg):
                    tokens.append(seg[i : i + 2])
    return " ".join(tokens)


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS chats (
    chat_id TEXT PRIMARY KEY,
    chat_type TEXT NOT NULL,
    name TEXT NOT NULL,
    last_active_at REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    last_interaction_summary TEXT NOT NULL DEFAULT '',
    last_interaction_at REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS messages (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id TEXT NOT NULL,
    chat_type TEXT NOT NULL,
    platform_msg_id TEXT NOT NULL DEFAULT '',
    sender_id TEXT NOT NULL,
    sender_name TEXT NOT NULL,
    is_self INTEGER NOT NULL DEFAULT 0,
    content TEXT NOT NULL,
    reply_to_seq INTEGER,
    is_at_bot INTEGER NOT NULL DEFAULT 0,
    meta_json TEXT,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_chat_seq ON messages(chat_id, seq);
CREATE INDEX IF NOT EXISTS idx_messages_chat_time ON messages(chat_id, created_at);
CREATE INDEX IF NOT EXISTS idx_messages_sender_time ON messages(sender_id, created_at);
CREATE INDEX IF NOT EXISTS idx_messages_chat_pid ON messages(chat_id, platform_msg_id);

CREATE TABLE IF NOT EXISTS chat_cursors (
    chat_id TEXT PRIMARY KEY,
    last_read_seq INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_type TEXT NOT NULL,
    scope_id TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'fact',
    content TEXT NOT NULL,
    keywords TEXT NOT NULL DEFAULT '',
    search_tokens TEXT NOT NULL DEFAULT '',
    embedding BLOB,
    importance REAL NOT NULL DEFAULT 0.5,
    confidence REAL NOT NULL DEFAULT 0.8,
    access_count INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    last_accessed_at REAL NOT NULL,
    expires_at REAL,
    status TEXT NOT NULL DEFAULT 'active'
);

CREATE INDEX IF NOT EXISTS idx_memories_scope ON memories(status, scope_type, scope_id);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    search_tokens,
    content='memories',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, search_tokens) VALUES (new.id, new.search_tokens);
END;

CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, search_tokens)
    VALUES ('delete', old.id, old.search_tokens);
END;

CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE OF search_tokens ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, search_tokens)
    VALUES ('delete', old.id, old.search_tokens);
    INSERT INTO memories_fts(rowid, search_tokens) VALUES (new.id, new.search_tokens);
END;

CREATE TABLE IF NOT EXISTS memory_person_tags (
    memory_id INTEGER NOT NULL,
    user_id TEXT NOT NULL,
    PRIMARY KEY (memory_id, user_id)
);

CREATE INDEX IF NOT EXISTS idx_mpt_user ON memory_person_tags(user_id);

CREATE TABLE IF NOT EXISTS skim_cache (
    chat_id TEXT NOT NULL,
    start_seq INTEGER NOT NULL,
    end_seq INTEGER NOT NULL,
    impression TEXT NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (chat_id, start_seq, end_seq)
);

CREATE TABLE IF NOT EXISTS plans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content TEXT NOT NULL,
    due_at REAL,
    chat_id TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at REAL NOT NULL,
    base_priority REAL NOT NULL DEFAULT 0.72,
    priority_tier TEXT NOT NULL DEFAULT 'mid',
    last_boosted_at REAL NOT NULL DEFAULT 0.0,
    boost_count INTEGER NOT NULL DEFAULT 0,
    promoted_to_ltm INTEGER NOT NULL DEFAULT 0,
    person_ids_json TEXT NOT NULL DEFAULT '[]',
    use_count INTEGER NOT NULL DEFAULT 0,
    last_used_at REAL NOT NULL DEFAULT 0.0,
    idle_wakes INTEGER NOT NULL DEFAULT 0,
    last_idle_counted_at REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS runtime_state (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS user_profiles (
    user_id TEXT PRIMARY KEY,
    canonical_name TEXT NOT NULL DEFAULT '',
    last_nickname TEXT NOT NULL DEFAULT '',
    aliases_json TEXT NOT NULL DEFAULT '[]',
    impression TEXT NOT NULL DEFAULT '',
    familiarity TEXT NOT NULL DEFAULT '陌生',
    affinity REAL NOT NULL DEFAULT 0.0,
    at_attempt_ts_json TEXT NOT NULL DEFAULT '[]',
    at_success_ts_json TEXT NOT NULL DEFAULT '[]',
    last_interaction_summary TEXT NOT NULL DEFAULT '',
    last_interaction_at REAL NOT NULL DEFAULT 0.0,
    first_seen_chat_id TEXT NOT NULL DEFAULT '',
    first_seen_chat_name TEXT NOT NULL DEFAULT '',
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS token_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    day_key TEXT NOT NULL,
    role TEXT NOT NULL,
    model TEXT NOT NULL DEFAULT '',
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
    effective_tokens REAL NOT NULL DEFAULT 0.0
);

CREATE INDEX IF NOT EXISTS idx_token_usage_ts ON token_usage(ts);
CREATE INDEX IF NOT EXISTS idx_token_usage_day ON token_usage(day_key);

CREATE TABLE IF NOT EXISTS token_feeds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    day_key TEXT NOT NULL,
    amount INTEGER NOT NULL,
    mood_bonus REAL NOT NULL DEFAULT 0.0,
    note TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT 'cli',
    consumed_at REAL,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_token_feeds_day ON token_feeds(day_key);
CREATE INDEX IF NOT EXISTS idx_token_feeds_unconsumed ON token_feeds(consumed_at);

CREATE TABLE IF NOT EXISTS roi_stats (
    entity_key TEXT PRIMARY KEY,
    eff_n REAL NOT NULL DEFAULT 0.0,
    pos_weight REAL NOT NULL DEFAULT 0.0,
    neg_weight REAL NOT NULL DEFAULT 0.0,
    ema_mood_delta REAL NOT NULL DEFAULT 0.0,
    ema_cost REAL NOT NULL DEFAULT 0.0,
    last_seen_at REAL NOT NULL DEFAULT 0.0,
    updated_at REAL NOT NULL
);
"""


class KatBotDB:
    """轻量单文件 SQLite 数据访问层。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._tx_depth: int = 0
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.executescript(SCHEMA_SQL)
        self._ensure_migrations()
        self._conn.commit()

    def _maybe_commit(self) -> None:
        if self._tx_depth == 0:
            self._conn.commit()

    @contextmanager
    def atomic(self, *, immediate: bool = False) -> Iterator[None]:
        """包裹原子事务；读后写的调用者可提前取得 SQLite 写锁。"""
        if immediate and self._tx_depth == 0:
            self._conn.execute("BEGIN IMMEDIATE")
        sp_name = f"katbot_sp_{self._tx_depth}"
        self._conn.execute(f"SAVEPOINT {sp_name}")
        self._tx_depth += 1
        try:
            yield
            self._conn.execute(f"RELEASE SAVEPOINT {sp_name}")
            if self._tx_depth == 1:
                self._conn.commit()
        except BaseException:
            try:
                self._conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
                self._conn.execute(f"RELEASE SAVEPOINT {sp_name}")
            except sqlite3.Error:
                pass
            if self._tx_depth == 1:
                try:
                    self._conn.rollback()
                except sqlite3.Error:
                    pass
            raise
        finally:
            self._tx_depth -= 1

    def _ensure_migrations(self) -> None:
        """轻量向前迁移：为旧版数据库自动补齐新增列（如 memories.embedding、chats.status）。"""
        mem_cols = {
            str(r["name"])
            for r in self._conn.execute("PRAGMA table_info(memories)").fetchall()
        }
        if "embedding" not in mem_cols:
            self._conn.execute("ALTER TABLE memories ADD COLUMN embedding BLOB")

        chat_cols = {
            str(r["name"])
            for r in self._conn.execute("PRAGMA table_info(chats)").fetchall()
        }
        if "status" not in chat_cols:
            self._conn.execute("ALTER TABLE chats ADD COLUMN status TEXT NOT NULL DEFAULT 'active'")
        if "last_interaction_summary" not in chat_cols:
            self._conn.execute(
                "ALTER TABLE chats ADD COLUMN last_interaction_summary TEXT NOT NULL DEFAULT ''"
            )
        if "last_interaction_at" not in chat_cols:
            self._conn.execute(
                "ALTER TABLE chats ADD COLUMN last_interaction_at REAL NOT NULL DEFAULT 0.0"
            )

        prof_cols = {
            str(r["name"])
            for r in self._conn.execute("PRAGMA table_info(user_profiles)").fetchall()
        }
        if "canonical_name" not in prof_cols:
            self._conn.execute(
                "ALTER TABLE user_profiles ADD COLUMN canonical_name TEXT NOT NULL DEFAULT ''"
            )
        if "last_interaction_summary" not in prof_cols:
            self._conn.execute(
                "ALTER TABLE user_profiles ADD COLUMN last_interaction_summary TEXT NOT NULL DEFAULT ''"
            )
        if "last_interaction_at" not in prof_cols:
            self._conn.execute(
                "ALTER TABLE user_profiles ADD COLUMN last_interaction_at REAL NOT NULL DEFAULT 0.0"
            )
        if "first_seen_chat_id" not in prof_cols:
            self._conn.execute(
                "ALTER TABLE user_profiles ADD COLUMN first_seen_chat_id TEXT NOT NULL DEFAULT ''"
            )
        if "first_seen_chat_name" not in prof_cols:
            self._conn.execute(
                "ALTER TABLE user_profiles ADD COLUMN first_seen_chat_name TEXT NOT NULL DEFAULT ''"
            )

        # v1.11.0 兼容旧库：为 plans 自动补齐优先级衰减、晋升与多人物标签列
        plan_cols = {
            str(r["name"])
            for r in self._conn.execute("PRAGMA table_info(plans)").fetchall()
        }
        for col_name, col_def in (
            ("base_priority", "REAL NOT NULL DEFAULT 0.72"),
            ("priority_tier", "TEXT NOT NULL DEFAULT 'mid'"),
            ("last_boosted_at", "REAL NOT NULL DEFAULT 0.0"),
            ("boost_count", "INTEGER NOT NULL DEFAULT 0"),
            ("promoted_to_ltm", "INTEGER NOT NULL DEFAULT 0"),
            ("person_ids_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("use_count", "INTEGER NOT NULL DEFAULT 0"),
            ("last_used_at", "REAL NOT NULL DEFAULT 0.0"),
            ("idle_wakes", "INTEGER NOT NULL DEFAULT 0"),
            ("last_idle_counted_at", "REAL NOT NULL DEFAULT 0.0"),
        ):
            if col_name not in plan_cols:
                self._conn.execute(f"ALTER TABLE plans ADD COLUMN {col_name} {col_def}")
        self._conn.execute(
            "UPDATE plans SET last_boosted_at = created_at WHERE last_boosted_at <= 0"
        )

        # v1.11.0 兼容旧库：自动创建 memory_person_tags 并从已有 scope_type='user' 记忆回填人物标签
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_person_tags (
                memory_id INTEGER NOT NULL,
                user_id TEXT NOT NULL,
                PRIMARY KEY (memory_id, user_id)
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_mpt_user ON memory_person_tags(user_id)"
        )
        self._conn.execute(
            """
            INSERT OR IGNORE INTO memory_person_tags(memory_id, user_id)
            SELECT id, scope_id FROM memories
            WHERE scope_type = 'user' AND scope_id != '' AND scope_id != 'global'
            """
        )

        # 为历史尚未分配 canonical_name 的已有档案回填全局唯一称呼
        self._backfill_canonical_names()
        self._conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_user_profiles_canonical_name
            ON user_profiles(canonical_name COLLATE NOCASE)
            WHERE canonical_name != ''
            """
        )

        # 兼容旧库：自动补充 messages.meta_json 列与平台消息 ID 索引（用于引用关系与合并转发缓存）
        msg_cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(messages)").fetchall()
        }
        if "meta_json" not in msg_cols:
            self._conn.execute("ALTER TABLE messages ADD COLUMN meta_json TEXT")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_messages_chat_pid ON messages(chat_id, platform_msg_id)"
        )

        # 兼容旧库：自动补充 token_usage 细粒度归因与思考统计列（v1.8.0）
        tu_cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(token_usage)").fetchall()
        }
        for col_name, col_def in (
            ("session_id", "TEXT NOT NULL DEFAULT ''"),
            ("wake_reason", "TEXT NOT NULL DEFAULT ''"),
            ("step_index", "INTEGER NOT NULL DEFAULT 0"),
            ("thinking_enabled", "INTEGER NOT NULL DEFAULT 0"),
            ("thinking_requested", "INTEGER NOT NULL DEFAULT 0"),
            ("thinking_level", "TEXT NOT NULL DEFAULT ''"),
            ("thinking_scene", "TEXT NOT NULL DEFAULT ''"),
            ("compact_chars", "INTEGER NOT NULL DEFAULT 0"),
        ):
            if col_name not in tu_cols:
                self._conn.execute(f"ALTER TABLE token_usage ADD COLUMN {col_name} {col_def}")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_token_usage_session ON token_usage(session_id)"
        )

        # 升级旧版 memories_au 触发器，仅在 search_tokens 变更时维护 FTS5（避免 touch/归档写放大）
        trig_row = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'trigger' AND name = 'memories_au'"
        ).fetchone()
        if trig_row and "UPDATE OF search_tokens" not in str(trig_row["sql"] or ""):
            self._conn.execute("DROP TRIGGER IF EXISTS memories_au")
            self._conn.execute(
                """
                CREATE TRIGGER memories_au AFTER UPDATE OF search_tokens ON memories BEGIN
                    INSERT INTO memories_fts(memories_fts, rowid, search_tokens)
                    VALUES ('delete', old.id, old.search_tokens);
                    INSERT INTO memories_fts(rowid, search_tokens) VALUES (new.id, new.search_tokens);
                END
                """
            )

    def _backfill_canonical_names(self) -> None:
        """为旧库中 canonical_name 为空的档案确定性回填唯一称呼，保证唯一索引安全创建。"""
        missing = self._conn.execute(
            """
            SELECT user_id, last_nickname, aliases_json
            FROM user_profiles
            WHERE canonical_name = ''
            ORDER BY updated_at ASC, user_id ASC
            """
        ).fetchall()
        if not missing:
            return
        taken = {
            str(r["canonical_name"]).casefold()
            for r in self._conn.execute(
                "SELECT canonical_name FROM user_profiles WHERE canonical_name != ''"
            ).fetchall()
        }
        for row in missing:
            uid = str(row["user_id"])
            raw_candidates: list[str] = []
            if row["last_nickname"]:
                raw_candidates.append(str(row["last_nickname"]))
            try:
                for al in json.loads(row["aliases_json"] or "[]"):
                    if al:
                        raw_candidates.append(str(al))
            except Exception:
                pass
            chosen = self._pick_unique_from_taken(raw_candidates, uid, taken)
            taken.add(chosen.casefold())
            self._conn.execute(
                "UPDATE user_profiles SET canonical_name = ? WHERE user_id = ?",
                (chosen, uid),
            )

    @staticmethod
    def sanitize_canonical_name(raw: str, max_len: int = 20) -> str:
        """清洗候选称呼：去掉换行/方括号等破坏消息格式的控制字符并限长。"""
        cleaned = re.sub(r"[\r\n\t\[\]]+", " ", str(raw or ""))
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if len(cleaned) > max_len:
            cleaned = cleaned[:max_len].strip()
        return cleaned

    @staticmethod
    def sanitize_chat_short_name(
        chat_name: str, *, chat_type: str = "group", max_len: int = 6
    ) -> str:
        """提取适合标注在重名用户后面的简短初识来源标签（如群简称或“私聊”）。"""
        if chat_type == "private":
            return "私聊"
        raw = re.sub(r"[\r\n\t\[\]()（）【】{}<>《》|/\\]+", " ", str(chat_name or ""))
        raw = re.sub(r"\s+", "", raw).strip()
        if not raw or raw.startswith("group:"):
            return ""
        # 去掉常见泛化后缀（仅在剩余有效前缀 >= 2 字时剥离，保留辨识度）
        for suffix in ("官方交流群", "交流群", "聊天群", "讨论群", "测试群", "水群", "大群", "小群", "群"):
            if raw.endswith(suffix) and len(raw) - len(suffix) >= 2:
                raw = raw[: -len(suffix)]
                break
        if len(raw) > max_len:
            raw = raw[:max_len]
        return raw.strip()

    @classmethod
    def _pick_unique_from_taken(
        cls,
        candidates: list[str],
        user_id: str,
        taken_lower: set[str],
        *,
        first_seen_chat_name: str = "",
        first_seen_chat_type: str = "group",
    ) -> str:
        """确定性分配全局唯一称呼：
        1. 首选 candidates[0]（v1.11.0 优先 QQ 昵称）；
        2. 若首选已被占用且已知初识群/私聊，则优先拼 `首选(群简称)` / `首选(私聊)`；
        3. 若仍冲突（如同群同昵称），再尝试备用候选（如群名片）或 `首选(群简称2)` / `#2`。
        """
        cleaned_list: list[str] = []
        seen_c: set[str] = set()
        for raw in candidates:
            c = cls.sanitize_canonical_name(raw)
            if c and c.casefold() not in seen_c:
                cleaned_list.append(c)
                seen_c.add(c.casefold())

        primary = (
            cleaned_list[0]
            if cleaned_list
            else (f"群友{user_id[-4:]}" if len(user_id) >= 4 else f"群友{user_id}")
        )
        if primary.casefold() not in taken_lower:
            return primary

        chat_short = cls.sanitize_chat_short_name(
            first_seen_chat_name, chat_type=first_seen_chat_type
        )
        if chat_short:
            suffix = f"({chat_short})"
            stem = primary[: max(1, 20 - len(suffix))].rstrip()
            annotated = f"{stem}{suffix}"
            if annotated.casefold() not in taken_lower:
                return annotated

        # 再尝试其余备用候选（例如群名片与昵称不同时）
        for c in cleaned_list[1:]:
            if c.casefold() not in taken_lower:
                return c

        # 若仍碰撞，按带群简称编号或 #2/#3 兜底
        idx = 2
        while True:
            if chat_short:
                suffix = f"({chat_short}{idx})"
            else:
                suffix = f"#{idx}"
            stem = primary[: max(1, 20 - len(suffix))].rstrip()
            proposal = f"{stem}{suffix}"
            if proposal.casefold() not in taken_lower:
                return proposal
            idx += 1

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------
    # 会话与消息流（Append-Only + 游标）
    # ------------------------------------------------------------------

    def upsert_chat(
        self,
        chat_id: str,
        chat_type: str,
        name: str,
        now: float | None = None,
        *,
        status: str = "active",
        preserve_left: bool = False,
    ) -> None:
        ts = now if now is not None else time.time()
        status_expr = (
            "CASE WHEN chats.status = 'left' THEN 'left' ELSE excluded.status END"
            if preserve_left
            else "excluded.status"
        )
        self._conn.execute(
            f"""
            INSERT INTO chats(chat_id, chat_type, name, last_active_at, status)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(chat_id) DO UPDATE SET
                name = CASE WHEN excluded.name != '' THEN excluded.name ELSE chats.name END,
                last_active_at = MAX(chats.last_active_at, excluded.last_active_at),
                status = {status_expr}
            """,
            (chat_id, chat_type, name or chat_id, ts, status),
        )
        self._maybe_commit()

    def get_chat(self, chat_id: str) -> ChatInfo | None:
        row = self._conn.execute(
            """
            SELECT chat_id, chat_type, name, last_active_at, status,
                   last_interaction_summary, last_interaction_at
            FROM chats WHERE chat_id = ?
            """,
            (chat_id,),
        ).fetchone()
        if not row:
            return None
        return ChatInfo(
            chat_id=row["chat_id"],
            chat_type=row["chat_type"],
            name=row["name"],
            last_active_at=row["last_active_at"],
            status=row["status"],
            last_interaction_summary=str(row["last_interaction_summary"] or ""),
            last_interaction_at=float(row["last_interaction_at"] or 0.0),
        )

    def update_chat_last_interaction(
        self, chat_id: str, summary: str, at: float | None = None
    ) -> None:
        """记录某群/私聊最近一次真实互动一句话锚点（v1.8.2，0-Token O(1) 更新）。"""
        cleaned = " ".join((summary or "").strip().split())
        if not chat_id or not cleaned:
            return
        if len(cleaned) > 64:
            cleaned = cleaned[:63].rstrip() + "…"
        ts = float(at) if at is not None else time.time()
        self._conn.execute(
            """
            UPDATE chats
            SET last_interaction_summary = ?, last_interaction_at = ?
            WHERE chat_id = ?
            """,
            (cleaned, ts, chat_id),
        )
        self._maybe_commit()

    def list_state_chat_interactions(self) -> list[dict[str, Any]]:
        return [
            dict(row)
            for row in self._conn.execute(
                """SELECT chat_id, chat_type, name, status, last_interaction_summary, last_interaction_at
                   FROM chats WHERE last_interaction_summary != '' OR last_interaction_at != 0
                   ORDER BY chat_id"""
            )
        ]

    def restore_state_chat_interaction(self, record: dict[str, Any]) -> None:
        """恢复互动锚点，不修改现有会话的成员状态、消息或游标。"""
        self._conn.execute(
            """INSERT INTO chats(chat_id, chat_type, name, status, last_active_at,
                                 last_interaction_summary, last_interaction_at)
               VALUES (:chat_id, :chat_type, :name, :status, :last_interaction_at,
                       :last_interaction_summary, :last_interaction_at)
               ON CONFLICT(chat_id) DO UPDATE SET
                   last_interaction_summary = excluded.last_interaction_summary,
                   last_interaction_at = excluded.last_interaction_at
               WHERE excluded.last_interaction_at >= chats.last_interaction_at""",
            record,
        )
        self._maybe_commit()

    def clear_state_chat_interactions(self) -> None:
        self._conn.execute(
            """UPDATE chats SET last_interaction_summary = '', last_interaction_at = 0
               WHERE last_interaction_summary != '' OR last_interaction_at != 0"""
        )
        self._maybe_commit()

    def update_chat_name(self, chat_id: str, name: str) -> None:
        """补充已存在会话的名称，不改变成员状态或活跃时间。"""
        self._conn.execute("UPDATE chats SET name = ? WHERE chat_id = ?", (name, chat_id))
        self._maybe_commit()

    def mark_chat_left(self, chat_id: str) -> None:
        """将已退出或被移出的群标记为 left，并清零未读游标以免残留红点。"""
        now = time.time()
        self._conn.execute(
            "UPDATE chats SET status = 'left', last_active_at = MAX(last_active_at, ?) WHERE chat_id = ?",
            (now, chat_id),
        )
        latest = self.get_latest_seq(chat_id)
        if latest > 0:
            self._advance_cursor_no_commit(chat_id, latest, now)
        self._maybe_commit()

    def sync_active_groups(self, active_groups: list[tuple[str, str]]) -> dict[str, int]:
        """根据 OneBot get_group_list 同步当前在群列表：新群建档/激活，已不在的旧群标为 left。"""
        now = time.time()
        active_ids: set[str] = set()
        for chat_id, group_name in active_groups:
            active_ids.add(chat_id)
            self._conn.execute(
                """
                INSERT INTO chats(chat_id, chat_type, name, last_active_at, status)
                VALUES (?, 'group', ?, ?, 'active')
                ON CONFLICT(chat_id) DO UPDATE SET
                    name = CASE WHEN ? != '' THEN excluded.name ELSE chats.name END,
                    status = 'active'
                """,
                (chat_id, group_name or f"群{chat_id.removeprefix('group:')}", now, group_name),
            )

        marked_left = 0
        existing_rows = self._conn.execute(
            "SELECT chat_id FROM chats WHERE chat_type = 'group' AND status = 'active'"
        ).fetchall()
        for row in existing_rows:
            cid = str(row["chat_id"])
            if cid not in active_ids:
                self._conn.execute("UPDATE chats SET status = 'left' WHERE chat_id = ?", (cid,))
                latest = self.get_latest_seq(cid)
                if latest > 0:
                    self._advance_cursor_no_commit(cid, latest, now)
                marked_left += 1

        self._maybe_commit()
        return {"active": len(active_ids), "marked_left": marked_left}

    def list_chats(self, *, include_left: bool = False, limit: int = 30) -> list[ChatInfo]:
        """列出当前活跃的群聊与私聊会话（按最近活跃时间倒序）。"""
        sql = (
            "SELECT chat_id, chat_type, name, last_active_at, status, "
            "last_interaction_summary, last_interaction_at FROM chats"
        )
        if not include_left:
            sql += " WHERE status = 'active'"
        sql += " ORDER BY last_active_at DESC LIMIT ?"
        rows = self._conn.execute(sql, (limit,)).fetchall()
        return [
            ChatInfo(
                chat_id=r["chat_id"],
                chat_type=r["chat_type"],
                name=r["name"],
                last_active_at=float(r["last_active_at"]),
                status=r["status"],
                last_interaction_summary=str(r["last_interaction_summary"] or ""),
                last_interaction_at=float(r["last_interaction_at"] or 0.0),
            )
            for r in rows
        ]

    def resolve_numeric_chat_id(self, number: str) -> str | None:
        """裸号码只有在已知的群/私聊中唯一时才可作收件人，不能猜类型。"""
        rows = self._conn.execute(
            "SELECT chat_id FROM chats WHERE chat_id IN (?, ?)",
            (f"group:{number}", f"private:{number}"),
        ).fetchall()
        return str(rows[0]["chat_id"]) if len(rows) == 1 else None

    def resolve_chat_id(self, chat_ref: str) -> str | None:
        """支持通过精确 chat_id 或模糊群名/昵称定位 chat_id（降低模型调用门槛）。"""
        if chat_ref.isascii() and chat_ref.isdecimal():
            return self.resolve_numeric_chat_id(chat_ref)
        row = self._conn.execute(
            "SELECT chat_id FROM chats WHERE chat_id = ?",
            (chat_ref,),
        ).fetchone()
        if row:
            return str(row["chat_id"])
        row = self._conn.execute(
            "SELECT chat_id FROM chats WHERE name = ? ORDER BY last_active_at DESC LIMIT 1",
            (chat_ref,),
        ).fetchone()
        if row:
            return str(row["chat_id"])
        row = self._conn.execute(
            "SELECT chat_id FROM chats WHERE instr(lower(name), lower(?)) > 0 "
            "ORDER BY last_active_at DESC LIMIT 1",
            (chat_ref,),
        ).fetchone()
        return str(row["chat_id"]) if row else None

    def find_exact_chat_ids(self, chat_ref: str) -> list[str]:
        """写操作优先接受精确 ID，否则返回最多两个同名会话以识别歧义。"""
        rows = self._conn.execute(
            """
            SELECT chat_id FROM chats WHERE chat_id = ? OR name = ?
            ORDER BY (chat_id = ?) DESC LIMIT 2
            """,
            (chat_ref, chat_ref, chat_ref),
        ).fetchall()
        if rows and rows[0]["chat_id"] == chat_ref:
            return [chat_ref]
        return [str(row["chat_id"]) for row in rows]

    def find_exact_chat_speaker_ids(self, chat_id: str, target: str) -> list[str]:
        """按本会话发言者的 ID、昵称或固定称呼精确查询，保留歧义信号。"""
        rows = self._conn.execute(
            """
            SELECT DISTINCT m.sender_id
            FROM messages m LEFT JOIN user_profiles p ON p.user_id = m.sender_id
            WHERE m.chat_id = ? AND m.is_self = 0 AND m.sender_id NOT IN ('', 'system')
              AND (m.sender_id = ? OR m.sender_name = ? COLLATE NOCASE
                   OR p.canonical_name = ? COLLATE NOCASE)
            LIMIT 2
            """,
            (chat_id, target, target, target),
        ).fetchall()
        return [str(row["sender_id"]) for row in rows]

    def append_message(self, msg: Message, chat_name: str = "") -> Message:
        """无条件将消息写入本地消息流并返回带自增 seq 的 Message（is_self 不覆盖 left 且不越过未读群消息推游标）。"""
        self.upsert_chat(
            msg.chat_id,
            msg.chat_type,
            chat_name or msg.chat_id,
            msg.created_at,
            preserve_left=bool(msg.is_self),
        )
        meta_obj = msg.raw.get("_katbot_meta") if isinstance(msg.raw, dict) else None
        if msg.reply_to_seq is None and isinstance(meta_obj, dict) and meta_obj.get("reply_to_pid"):
            ref_msg = self.get_message_by_platform_id(msg.chat_id, str(meta_obj["reply_to_pid"]))
            if ref_msg is not None:
                msg.reply_to_seq = ref_msg.seq
        meta_json = json.dumps(meta_obj, ensure_ascii=False) if isinstance(meta_obj, dict) and meta_obj else None
        cur = self._conn.execute(
            """
            INSERT INTO messages(
                chat_id, chat_type, platform_msg_id, sender_id, sender_name,
                is_self, content, reply_to_seq, is_at_bot, meta_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                msg.chat_id,
                msg.chat_type,
                msg.platform_msg_id,
                msg.sender_id,
                msg.sender_name,
                1 if msg.is_self else 0,
                msg.content,
                msg.reply_to_seq,
                1 if msg.is_at_bot else 0,
                meta_json,
                msg.created_at,
            ),
        )
        msg.seq = int(cur.lastrowid)
        # 所有未读查询均已过滤 m.is_self = 0，自身消息绝不盲目推进 last_read_seq（防止 Outbox 延时发信吞掉等待期内的群友未读）
        self._maybe_commit()
        return msg

    def _row_to_message(self, row: sqlite3.Row) -> Message:
        raw_dict: dict[str, Any] = {}
        try:
            mj = row["meta_json"]
            if mj:
                parsed = json.loads(mj)
                if isinstance(parsed, dict):
                    raw_dict["_katbot_meta"] = parsed
        except (IndexError, KeyError, json.JSONDecodeError):
            pass
        return Message(
            seq=int(row["seq"]),
            chat_id=row["chat_id"],
            chat_type=row["chat_type"],
            platform_msg_id=row["platform_msg_id"],
            sender_id=row["sender_id"],
            sender_name=row["sender_name"],
            is_self=bool(row["is_self"]),
            content=row["content"],
            reply_to_seq=row["reply_to_seq"],
            is_at_bot=bool(row["is_at_bot"]),
            created_at=float(row["created_at"]),
            raw=raw_dict,
        )

    def get_message_by_seq(self, chat_id: str, seq: int) -> Message | None:
        row = self._conn.execute(
            "SELECT * FROM messages WHERE chat_id = ? AND seq = ? LIMIT 1",
            (chat_id, int(seq)),
        ).fetchone()
        return self._row_to_message(row) if row is not None else None

    def get_message_by_platform_id(self, chat_id: str, platform_msg_id: str) -> Message | None:
        pid = str(platform_msg_id or "").strip()
        if not pid:
            return None
        row = self._conn.execute(
            """
            SELECT * FROM messages
            WHERE chat_id = ? AND platform_msg_id = ?
            ORDER BY seq DESC LIMIT 1
            """,
            (chat_id, pid),
        ).fetchone()
        return self._row_to_message(row) if row is not None else None

    def get_messages_around_seq(
        self, chat_id: str, center_seq: int, *, before: int = 5, after: int = 5
    ) -> list[Message]:
        """读取指定 seq 前后若干条连续消息（供引用跳转查看上下文或交由 Skim Subagent 概括）。"""
        b_rows = self._conn.execute(
            """
            SELECT * FROM messages
            WHERE chat_id = ? AND seq < ?
            ORDER BY seq DESC LIMIT ?
            """,
            (chat_id, int(center_seq), max(0, int(before))),
        ).fetchall()
        c_row = self._conn.execute(
            "SELECT * FROM messages WHERE chat_id = ? AND seq = ? LIMIT 1",
            (chat_id, int(center_seq)),
        ).fetchone()
        a_rows = self._conn.execute(
            """
            SELECT * FROM messages
            WHERE chat_id = ? AND seq > ?
            ORDER BY seq ASC LIMIT ?
            """,
            (chat_id, int(center_seq), max(0, int(after))),
        ).fetchall()
        out = [self._row_to_message(r) for r in reversed(b_rows)]
        if c_row is not None:
            out.append(self._row_to_message(c_row))
        out.extend(self._row_to_message(r) for r in a_rows)
        return out

    def get_read_cursor(self, chat_id: str) -> int:
        row = self._conn.execute(
            "SELECT last_read_seq FROM chat_cursors WHERE chat_id = ?",
            (chat_id,),
        ).fetchone()
        return int(row["last_read_seq"]) if row else 0

    def _advance_cursor_no_commit(self, chat_id: str, seq: int, ts: float | None = None) -> None:
        now = ts if ts is not None else time.time()
        self._conn.execute(
            """
            INSERT INTO chat_cursors(chat_id, last_read_seq, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(chat_id) DO UPDATE SET
                last_read_seq = MAX(chat_cursors.last_read_seq, excluded.last_read_seq),
                updated_at = excluded.updated_at
            """,
            (chat_id, seq, now),
        )

    def advance_read_cursor(self, chat_id: str, seq: int) -> None:
        self._advance_cursor_no_commit(chat_id, seq)
        self._maybe_commit()

    def get_latest_seq(self, chat_id: str) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM messages WHERE chat_id = ?",
            (chat_id,),
        ).fetchone()
        return int(row["max_seq"]) if row else 0

    def get_seq_offset_from_latest(self, chat_id: str, offset: int) -> int:
        """返回指定会话从最新一条往回数第 offset 条消息的 seq（不足则返回该会话最早一条或 1）。"""
        off = max(0, int(offset))
        row = self._conn.execute(
            """
            SELECT seq FROM messages
            WHERE chat_id = ?
            ORDER BY seq DESC
            LIMIT 1 OFFSET ?
            """,
            (chat_id, off),
        ).fetchone()
        if row:
            return int(row["seq"])
        first = self._conn.execute(
            "SELECT MIN(seq) AS min_seq FROM messages WHERE chat_id = ?",
            (chat_id,),
        ).fetchone()
        return int(first["min_seq"]) if first and first["min_seq"] is not None else 1

    def count_messages_after(self, chat_id: str, seq: int, exclude_self: bool = False) -> int:
        sql = "SELECT COUNT(*) AS cnt FROM messages WHERE chat_id = ? AND seq > ?"
        if exclude_self:
            sql += " AND is_self = 0"
        row = self._conn.execute(sql, (chat_id, seq)).fetchone()
        return int(row["cnt"]) if row else 0

    def get_latest_messages(self, chat_id: str, limit: int) -> list[Message]:
        rows = self._conn.execute(
            """
            SELECT * FROM messages
            WHERE chat_id = ?
            ORDER BY seq DESC
            LIMIT ?
            """,
            (chat_id, limit),
        ).fetchall()
        return [self._row_to_message(r) for r in reversed(rows)]

    def get_messages_after(self, chat_id: str, after_seq: int, limit: int = 50) -> list[Message]:
        rows = self._conn.execute(
            """
            SELECT * FROM messages
            WHERE chat_id = ? AND seq > ?
            ORDER BY seq ASC
            LIMIT ?
            """,
            (chat_id, after_seq, limit),
        ).fetchall()
        return [self._row_to_message(r) for r in rows]

    def get_messages_before(self, chat_id: str, before_seq: int, limit: int) -> list[Message]:
        rows = self._conn.execute(
            """
            SELECT * FROM messages
            WHERE chat_id = ? AND seq < ?
            ORDER BY seq DESC
            LIMIT ?
            """,
            (chat_id, before_seq, limit),
        ).fetchall()
        return [self._row_to_message(r) for r in reversed(rows)]

    def get_messages_range(
        self,
        chat_id: str,
        start_seq: int,
        end_seq: int,
        limit: int = 200,
        *,
        newest: bool = False,
    ) -> list[Message]:
        if newest:
            rows = self._conn.execute(
                """
                SELECT * FROM messages
                WHERE chat_id = ? AND seq >= ? AND seq <= ?
                ORDER BY seq DESC
                LIMIT ?
                """,
                (chat_id, start_seq, end_seq, limit),
            ).fetchall()
            return [self._row_to_message(r) for r in reversed(rows)]
        rows = self._conn.execute(
            """
            SELECT * FROM messages
            WHERE chat_id = ? AND seq >= ? AND seq <= ?
            ORDER BY seq ASC
            LIMIT ?
            """,
            (chat_id, start_seq, end_seq, limit),
        ).fetchall()
        return [self._row_to_message(r) for r in rows]

    def get_messages_around_time(
        self, chat_id: str, target_ts: float, window_sec: float = 1800.0, limit: int = 40
    ) -> list[Message]:
        rows = self._conn.execute(
            """
            SELECT * FROM messages
            WHERE chat_id = ? AND created_at BETWEEN ? AND ?
            ORDER BY ABS(created_at - ?) ASC
            LIMIT ?
            """,
            (chat_id, target_ts - window_sec, target_ts + window_sec, target_ts, limit),
        ).fetchall()
        msgs = [self._row_to_message(r) for r in rows]
        msgs.sort(key=lambda m: m.seq)
        return msgs

    def search_recent_messages(
        self,
        chat_id: str,
        keyword: str,
        min_seq: int = 0,
        min_ts: float = 0.0,
        limit: int = 12,
    ) -> list[Message]:
        rows = self._conn.execute(
            """
            SELECT * FROM messages
            WHERE chat_id = ? AND seq >= ? AND created_at >= ? AND content LIKE ?
            ORDER BY seq DESC
            LIMIT ?
            """,
            (chat_id, min_seq, min_ts, f"%{keyword}%", limit),
        ).fetchall()
        return [self._row_to_message(r) for r in reversed(rows)]

    def get_unread_summaries(self) -> list[UnreadSummary]:
        """获取所有存在未读消息的会话红点摘要（按最新消息时间倒序）。"""
        rows = self._conn.execute(
            """
            SELECT
                c.chat_id,
                c.chat_type,
                c.name AS chat_name,
                COUNT(m.seq) AS unread_count,
                MAX(m.is_at_bot) AS has_at_bot,
                MAX(m.created_at) AS latest_at,
                MIN(m.created_at) AS oldest_at,
                MAX(m.seq) AS latest_seq
            FROM chats c
            JOIN messages m ON m.chat_id = c.chat_id
            LEFT JOIN chat_cursors cur ON cur.chat_id = c.chat_id
            WHERE c.status = 'active' AND m.is_self = 0 AND m.seq > COALESCE(cur.last_read_seq, 0)
            GROUP BY c.chat_id
            HAVING unread_count > 0
            ORDER BY has_at_bot DESC, latest_at DESC
            """
        ).fetchall()
        return [
            UnreadSummary(
                chat_id=r["chat_id"],
                chat_type=r["chat_type"],
                chat_name=r["chat_name"],
                unread_count=int(r["unread_count"]),
                has_at_bot=bool(r["has_at_bot"]),
                latest_at=float(r["latest_at"]),
                latest_seq=int(r["latest_seq"]),
                oldest_at=float(r["oldest_at"] or r["latest_at"]),
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Skim Subagent 速览缓存
    # ------------------------------------------------------------------

    def get_skim_cache(self, chat_id: str, start_seq: int, end_seq: int) -> str | None:
        row = self._conn.execute(
            """
            SELECT impression FROM skim_cache
            WHERE chat_id = ? AND start_seq = ? AND end_seq = ?
            """,
            (chat_id, start_seq, end_seq),
        ).fetchone()
        return str(row["impression"]) if row else None

    def set_skim_cache(self, chat_id: str, start_seq: int, end_seq: int, impression: str) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO skim_cache(chat_id, start_seq, end_seq, impression, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (chat_id, start_seq, end_seq, impression, time.time()),
        )
        self._maybe_commit()

    def list_skim_cache(self, chat_id: str, limit: int = 20) -> list[dict[str, Any]]:
        """列出指定会话已缓存的中景速览印象（按最新区间倒序）。"""
        rows = self._conn.execute(
            """
            SELECT start_seq, end_seq, impression, created_at
            FROM skim_cache
            WHERE chat_id = ?
            ORDER BY end_seq DESC
            LIMIT ?
            """,
            (chat_id, limit),
        ).fetchall()
        return [
            {
                "start_seq": int(r["start_seq"]),
                "end_seq": int(r["end_seq"]),
                "impression": str(r["impression"]),
                "created_at": float(r["created_at"]),
            }
            for r in rows
        ]

    def list_chat_cursor_stats(self, limit: int = 100) -> list[dict[str, Any]]:
        """汇总所有会话（含 active/left）的消息流游标、未读数与速览缓存统计（供 WebUI 观测）。"""
        rows = self._conn.execute(
            """
            SELECT
                c.chat_id,
                c.chat_type,
                c.name,
                c.status,
                c.last_active_at,
                c.last_interaction_summary,
                c.last_interaction_at,
                COALESCE(cur.last_read_seq, 0) AS last_read_seq,
                COALESCE(cur.updated_at, 0.0) AS cursor_updated_at,
                COALESCE(ms.latest_seq, 0) AS latest_seq,
                COALESCE(ms.total_messages, 0) AS total_messages,
                COALESCE(ms.unread_count, 0) AS unread_count,
                COALESCE(ms.has_at_bot, 0) AS has_at_bot,
                COALESCE(sk.skim_count, 0) AS skim_count
            FROM chats c
            LEFT JOIN chat_cursors cur ON cur.chat_id = c.chat_id
            LEFT JOIN (
                SELECT
                    m.chat_id,
                    MAX(m.seq) AS latest_seq,
                    COUNT(m.seq) AS total_messages,
                    SUM(CASE WHEN m.is_self = 0 AND m.seq > COALESCE(cu.last_read_seq, 0) THEN 1 ELSE 0 END) AS unread_count,
                    MAX(CASE WHEN m.is_self = 0 AND m.seq > COALESCE(cu.last_read_seq, 0) THEN m.is_at_bot ELSE 0 END) AS has_at_bot
                FROM messages m
                LEFT JOIN chat_cursors cu ON cu.chat_id = m.chat_id
                GROUP BY m.chat_id
            ) ms ON ms.chat_id = c.chat_id
            LEFT JOIN (
                SELECT chat_id, COUNT(*) AS skim_count FROM skim_cache GROUP BY chat_id
            ) sk ON sk.chat_id = c.chat_id
            ORDER BY CASE WHEN c.status = 'active' THEN 0 ELSE 1 END ASC, c.last_active_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [
            {
                "chat_id": str(r["chat_id"]),
                "chat_type": str(r["chat_type"]),
                "name": str(r["name"]),
                "status": str(r["status"]),
                "last_active_at": float(r["last_active_at"]),
                "last_interaction_summary": str(r["last_interaction_summary"] or ""),
                "last_interaction_at": float(r["last_interaction_at"] or 0.0),
                "last_read_seq": int(r["last_read_seq"]),
                "cursor_updated_at": float(r["cursor_updated_at"]),
                "latest_seq": int(r["latest_seq"]),
                "total_messages": int(r["total_messages"]),
                "unread_count": int(r["unread_count"]),
                "has_at_bot": bool(r["has_at_bot"]),
                "skim_count": int(r["skim_count"]),
            }
            for r in rows
        ]

    def list_memories_by_scope(
        self, scope_type: str, scope_id: str, *, limit: int = 50
    ) -> list[tuple[MemoryItem, bool]]:
        """按作用域列出活跃记忆（含是否具备 embedding 向量标志）。"""
        now = time.time()
        rows = self._conn.execute(
            """
            SELECT * FROM memories
            WHERE scope_type = ? AND scope_id = ?
              AND status = 'active'
              AND (expires_at IS NULL OR expires_at > ?)
            ORDER BY importance DESC, last_accessed_at DESC
            LIMIT ?
            """,
            (scope_type, scope_id, now, limit),
        ).fetchall()
        return [(self._row_to_memory(r), r["embedding"] is not None) for r in rows]

    # ------------------------------------------------------------------
    # 长期记忆（SQLite + FTS5）
    # ------------------------------------------------------------------

    def _row_to_memory(self, row: sqlite3.Row) -> MemoryItem:
        return MemoryItem(
            id=int(row["id"]),
            scope_type=row["scope_type"],
            scope_id=row["scope_id"],
            category=row["category"],
            content=row["content"],
            keywords=row["keywords"],
            importance=float(row["importance"]),
            confidence=float(row["confidence"]),
            access_count=int(row["access_count"]),
            created_at=float(row["created_at"]),
            last_accessed_at=float(row["last_accessed_at"]),
            expires_at=float(row["expires_at"]) if row["expires_at"] is not None else None,
            status=row["status"],
        )

    def _attach_person_tags(self, items: list[MemoryItem]) -> list[MemoryItem]:
        """批量挂载记忆的多人物 user_id 标签（单次 IN 查询，避免 N+1）。"""
        if not items:
            return items
        tag_map = self.get_memory_person_tags([it.id for it in items if it.id > 0])
        for it in items:
            tags = list(tag_map.get(it.id, []))
            if it.scope_type == "user" and it.scope_id and it.scope_id != "global" and it.scope_id not in tags:
                tags.insert(0, it.scope_id)
            it.person_ids = tags
        return items

    def set_memory_person_tags(self, memory_id: int, user_ids: list[str]) -> list[str]:
        """覆盖设置某条长期记忆关联的多人物 user_id 标签。"""
        mid = int(memory_id)
        cleaned = list(
            dict.fromkeys(
                str(uid).strip()
                for uid in (user_ids or [])
                if str(uid).strip() and str(uid).strip() not in ("global", "system")
            )
        )
        self._conn.execute("DELETE FROM memory_person_tags WHERE memory_id = ?", (mid,))
        for uid in cleaned:
            self._conn.execute(
                "INSERT OR IGNORE INTO memory_person_tags(memory_id, user_id) VALUES (?, ?)",
                (mid, uid),
            )
        self._maybe_commit()
        return cleaned

    def get_memory_person_tags(self, memory_ids: list[int]) -> dict[int, list[str]]:
        if not memory_ids:
            return {}
        unique_ids = list(dict.fromkeys(int(mid) for mid in memory_ids if int(mid) > 0))
        if not unique_ids:
            return {}
        out: dict[int, list[str]] = {}
        # SQLite 默认参数上限随发行版而异；状态包导出不会对记忆总数截断。
        for start in range(0, len(unique_ids), 900):
            batch = unique_ids[start : start + 900]
            placeholders = ",".join("?" for _ in batch)
            for row in self._conn.execute(
                f"""SELECT memory_id, user_id FROM memory_person_tags
                    WHERE memory_id IN ({placeholders}) ORDER BY memory_id, rowid""",
                batch,
            ):
                out.setdefault(int(row["memory_id"]), []).append(str(row["user_id"]))
        return out

    def list_memories_by_person(
        self, user_id: str, *, status: str = "active", limit: int = 20
    ) -> list[MemoryItem]:
        """按人物 user_id 精确直查所有绑定该人物标签的长期记忆（0 Embedding 成本）。"""
        uid = str(user_id or "").strip()
        if not uid:
            return []
        now = time.time()
        if status == "all":
            rows = self._conn.execute(
                """
                SELECT DISTINCT m.* FROM memories m
                LEFT JOIN memory_person_tags t ON t.memory_id = m.id
                WHERE t.user_id = ? OR (m.scope_type = 'user' AND m.scope_id = ?)
                ORDER BY m.importance DESC, m.last_accessed_at DESC
                LIMIT ?
                """,
                (uid, uid, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT DISTINCT m.* FROM memories m
                LEFT JOIN memory_person_tags t ON t.memory_id = m.id
                WHERE m.status = ?
                  AND (m.expires_at IS NULL OR m.expires_at > ?)
                  AND (t.user_id = ? OR (m.scope_type = 'user' AND m.scope_id = ?))
                ORDER BY m.importance DESC, m.last_accessed_at DESC
                LIMIT ?
                """,
                (status, now, uid, uid, limit),
            ).fetchall()
        return self._attach_person_tags([self._row_to_memory(r) for r in rows])

    def list_memories_by_persons(
        self,
        user_ids: list[str],
        *,
        limit_per_person: int = 2,
        total_limit: int = 6,
    ) -> list[MemoryItem]:
        """按多个在场人物 user_id 轮询直查高价值长期记忆（供醒来快照 0-Embedding 精准挂载）。"""
        clean_uids = list(dict.fromkeys(str(u).strip() for u in (user_ids or []) if str(u).strip()))
        if not clean_uids or total_limit <= 0:
            return []
        per_user: list[list[MemoryItem]] = []
        for uid in clean_uids[:8]:
            rows = self.list_memories_by_person(uid, status="active", limit=max(1, limit_per_person))
            if rows:
                per_user.append(rows)
        picked: list[MemoryItem] = []
        seen: set[int] = set()
        depth = 0
        while per_user and len(picked) < total_limit:
            progressed = False
            for lst in per_user:
                if depth < len(lst):
                    progressed = True
                    it = lst[depth]
                    if it.id not in seen:
                        seen.add(it.id)
                        picked.append(it)
                        if len(picked) >= total_limit:
                            break
            if not progressed:
                break
            depth += 1
        return picked

    def add_memory(
        self,
        item: MemoryItem,
        *,
        embedding: list[float] | None = None,
        person_ids: list[str] | None = None,
    ) -> MemoryItem:
        tokens = tokenize_for_fts(f"{item.content} {item.keywords}")
        emb_blob = pack_embedding(embedding)
        cur = self._conn.execute(
            """
            INSERT INTO memories(
                scope_type, scope_id, category, content, keywords, search_tokens,
                embedding, importance, confidence, access_count, created_at,
                last_accessed_at, expires_at, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item.scope_type,
                item.scope_id,
                item.category,
                item.content,
                item.keywords,
                tokens,
                emb_blob,
                item.importance,
                item.confidence,
                item.access_count,
                item.created_at,
                item.last_accessed_at,
                item.expires_at,
                item.status,
            ),
        )
        item.id = int(cur.lastrowid)
        merged_pids = list(person_ids if person_ids is not None else item.person_ids)
        if item.scope_type == "user" and item.scope_id and item.scope_id != "global":
            if item.scope_id not in merged_pids:
                merged_pids.insert(0, item.scope_id)
        item.person_ids = self.set_memory_person_tags(item.id, merged_pids)
        self._maybe_commit()
        return item

    def get_memory(self, memory_id: int) -> MemoryItem | None:
        row = self._conn.execute("SELECT * FROM memories WHERE id = ?", (int(memory_id),)).fetchone()
        if row is None:
            return None
        item = self._row_to_memory(row)
        self._attach_person_tags([item])
        return item

    def update_memory(
        self,
        memory_id: int,
        *,
        content: str | None = None,
        keywords: str | None = None,
        importance: float | None = None,
        confidence: float | None = None,
        status: str | None = None,
        embedding: list[float] | None = None,
        person_ids: list[str] | None = None,
    ) -> None:
        row = self._conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        if not row:
            return
        new_content = content if content is not None else row["content"]
        new_keywords = keywords if keywords is not None else row["keywords"]
        new_tokens = tokenize_for_fts(f"{new_content} {new_keywords}")
        new_emb = pack_embedding(embedding) if embedding is not None else row["embedding"]
        self._conn.execute(
            """
            UPDATE memories
            SET content = ?, keywords = ?, search_tokens = ?, embedding = ?,
                importance = ?, confidence = ?, status = ?, last_accessed_at = ?
            WHERE id = ?
            """,
            (
                new_content,
                new_keywords,
                new_tokens,
                new_emb,
                importance if importance is not None else row["importance"],
                confidence if confidence is not None else row["confidence"],
                status if status is not None else row["status"],
                time.time(),
                memory_id,
            ),
        )
        if person_ids is not None:
            merged_pids = list(person_ids)
            if row["scope_type"] == "user" and row["scope_id"] and row["scope_id"] != "global":
                if row["scope_id"] not in merged_pids:
                    merged_pids.insert(0, str(row["scope_id"]))
            self.set_memory_person_tags(memory_id, merged_pids)
        self._maybe_commit()

    def delete_memory(self, memory_id: int, *, hard_delete: bool = True) -> bool:
        """删除单条长期记忆：hard_delete=True 时彻底删除并同步清理 FTS5 与人物标签；False 时标记 invalidated。"""
        mid = int(memory_id)
        row = self._conn.execute("SELECT id FROM memories WHERE id = ?", (mid,)).fetchone()
        if row is None:
            return False
        if hard_delete:
            self._conn.execute("DELETE FROM memory_person_tags WHERE memory_id = ?", (mid,))
            self._conn.execute("DELETE FROM memories WHERE id = ?", (mid,))
        else:
            self._conn.execute("UPDATE memories SET status = 'invalidated' WHERE id = ?", (mid,))
        self._maybe_commit()
        return True

    def delete_memories(self, memory_ids: list[int], *, hard_delete: bool = True) -> int:
        """批量删除或作废多条长期记忆（原子事务）。"""
        ids = list(dict.fromkeys(int(i) for i in (memory_ids or []) if int(i) > 0))
        if not ids:
            return 0
        deleted = 0
        with self.atomic():
            for mid in ids:
                if self.delete_memory(mid, hard_delete=hard_delete):
                    deleted += 1
        return deleted

    def purge_person_memories_and_profiles(
        self,
        *,
        include_profiles: bool = True,
        clear_midterm_person_tags: bool = True,
    ) -> dict[str, int]:
        """一键彻底清理所有与人物相关的长期记忆、标签与可选人物档案（保留纯群梗/自身记忆）。"""
        with self.atomic(immediate=True):
            self.reset_memory_work(clear_sleep_queue=True)
            memories_deleted = self._conn.execute(
                """DELETE FROM memories WHERE scope_type = 'user'
                   OR id IN (SELECT memory_id FROM memory_person_tags)"""
            ).rowcount
            tags_cnt = self._conn.execute("DELETE FROM memory_person_tags").rowcount

            profiles_deleted = 0
            if include_profiles:
                profiles_deleted = int(
                    self._conn.execute("SELECT COUNT(*) AS cnt FROM user_profiles").fetchone()["cnt"]
                )
                self._conn.execute("DELETE FROM user_profiles")

            plans_updated = 0
            if clear_midterm_person_tags:
                cur = self._conn.execute(
                    "UPDATE plans SET person_ids_json = '[]' WHERE person_ids_json != '[]'"
                )
                plans_updated = int(cur.rowcount or 0)

        return {
            "memories_deleted": memories_deleted,
            "tags_deleted": tags_cnt,
            "profiles_deleted": profiles_deleted,
            "plans_untagged": plans_updated,
        }

    def purge_all_memories_and_profiles(
        self,
        *,
        include_memories: bool = True,
        include_profiles: bool = True,
        clear_midterm_person_tags: bool = True,
        clear_sleep_queue: bool = True,
    ) -> dict[str, int]:
        """一键原子清理全部 RAG 长期记忆（含 user/group/self 全部状态与 FTS5 索引）、人物印象档案及待整理睡眠队列。"""
        with self.atomic(immediate=True):
            sleep_queue_cleared = self.reset_memory_work(clear_sleep_queue=clear_sleep_queue)
            memories_deleted = 0
            tags_deleted = 0
            if include_memories:
                tags_deleted = self._conn.execute("DELETE FROM memory_person_tags").rowcount
                memories_deleted = self._conn.execute("DELETE FROM memories").rowcount

            profiles_deleted = 0
            if include_profiles:
                profiles_deleted = self._conn.execute("DELETE FROM user_profiles").rowcount

            plans_untagged = 0
            if clear_midterm_person_tags and include_profiles:
                cur = self._conn.execute(
                    "UPDATE plans SET person_ids_json = '[]' WHERE person_ids_json != '[]'"
                )
                plans_untagged = int(cur.rowcount or 0)

        return {
            "memories_deleted": memories_deleted,
            "tags_deleted": tags_deleted,
            "profiles_deleted": profiles_deleted,
            "plans_untagged": plans_untagged,
            "sleep_queue_cleared": sleep_queue_cleared,
        }

    def list_active_memory_embeddings(
        self, *, limit: int = 2000
    ) -> list[tuple[MemoryItem, bytes]]:
        """读取全部带向量的活跃记忆（供内存余弦相似度检索）。"""
        now = time.time()
        rows = self._conn.execute(
            """
            SELECT * FROM memories
            WHERE status = 'active'
              AND embedding IS NOT NULL
              AND (expires_at IS NULL OR expires_at > ?)
            ORDER BY last_accessed_at DESC
            LIMIT ?
            """,
            (now, limit),
        ).fetchall()
        pairs = [(self._row_to_memory(r), bytes(r["embedding"])) for r in rows]
        self._attach_person_tags([p[0] for p in pairs])
        return pairs

    def touch_memories(self, memory_ids: list[int]) -> None:
        """记忆被召回时刷新访问计数与最后访问时间（访问强化）。"""
        if not memory_ids:
            return
        now = time.time()
        placeholders = ",".join("?" for _ in memory_ids)
        self._conn.execute(
            f"""
            UPDATE memories
            SET access_count = access_count + 1, last_accessed_at = ?
            WHERE id IN ({placeholders})
            """,
            [now, *memory_ids],
        )
        self._maybe_commit()

    def list_active_memories(
        self,
        *,
        limit: int = 200,
    ) -> list[MemoryItem]:
        now = time.time()
        rows = self._conn.execute(
            """
            SELECT * FROM memories
            WHERE status = 'active' AND (expires_at IS NULL OR expires_at > ?)
            ORDER BY last_accessed_at DESC LIMIT ?
            """,
            (now, limit),
        ).fetchall()
        return self._attach_person_tags([self._row_to_memory(r) for r in rows])

    def list_memories_created_since(
        self,
        since_ts: float,
        *,
        limit: int = 40,
    ) -> list[MemoryItem]:
        """按创建时间倒序返回指定时刻之后新建的活跃长期记忆（供夜晚全局整理查重合并）。"""
        now = time.time()
        rows = self._conn.execute(
            """
            SELECT * FROM memories
            WHERE status = 'active' AND created_at >= ? AND (expires_at IS NULL OR expires_at > ?)
            ORDER BY created_at DESC LIMIT ?
            """,
            (float(since_ts), now, limit),
        ).fetchall()
        return self._attach_person_tags([self._row_to_memory(r) for r in rows])

    def list_oldest_active_memories(
        self,
        *,
        limit: int = 500,
    ) -> list[MemoryItem]:
        """按最久未访问正序返回活跃记忆（供休息期艾宾浩斯衰减维护扫描）。"""
        now = time.time()
        rows = self._conn.execute(
            """
            SELECT * FROM memories
            WHERE status = 'active' AND (expires_at IS NULL OR expires_at > ?)
            ORDER BY last_accessed_at ASC LIMIT ?
            """,
            (now, limit),
        ).fetchall()
        return self._attach_person_tags([self._row_to_memory(r) for r in rows])

    def archive_expired_memories(self, now: float | None = None) -> int:
        """将已到达 expires_at 的 TTL 活跃记忆批量转入软归档。"""
        ts = now if now is not None else time.time()
        cur = self._conn.execute(
            """
            UPDATE memories
            SET status = 'archived'
            WHERE status = 'active' AND expires_at IS NOT NULL AND expires_at <= ?
            """,
            (ts,),
        )
        self._maybe_commit()
        return cur.rowcount or 0

    def list_memories_with_embeddings(
        self,
        *,
        status: str = "active",
        limit: int = 5000,
    ) -> list[tuple[MemoryItem, bytes | None]]:
        """按状态列出记忆及其原始 float32 embedding 字节（供 CLI 查看与无损导出）。"""
        if status == "all":
            rows = self._conn.execute(
                "SELECT * FROM memories ORDER BY id ASC LIMIT ?",
                (limit,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM memories WHERE status = ? ORDER BY id ASC LIMIT ?",
                (status, limit),
            ).fetchall()
        pairs = [
            (self._row_to_memory(r), bytes(r["embedding"]) if r["embedding"] is not None else None)
            for r in rows
        ]
        self._attach_person_tags([p[0] for p in pairs])
        return pairs

    def add_memory_raw(self, item: MemoryItem, *, embedding_blob: bytes | None = None) -> MemoryItem:
        """直接插入一条记忆及可选原始 float32 字节（用于 JSON 无损导入）。"""
        tokens = tokenize_for_fts(f"{item.content} {item.keywords}")
        cur = self._conn.execute(
            """
            INSERT INTO memories(
                scope_type, scope_id, category, content, keywords, search_tokens,
                embedding, importance, confidence, access_count, created_at,
                last_accessed_at, expires_at, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item.scope_type,
                item.scope_id,
                item.category,
                item.content,
                item.keywords,
                tokens,
                embedding_blob,
                item.importance,
                item.confidence,
                item.access_count,
                item.created_at,
                item.last_accessed_at,
                item.expires_at,
                item.status,
            ),
        )
        item.id = int(cur.lastrowid)
        merged_pids = list(item.person_ids)
        if item.scope_type == "user" and item.scope_id and item.scope_id != "global":
            if item.scope_id not in merged_pids:
                merged_pids.insert(0, item.scope_id)
        item.person_ids = self.set_memory_person_tags(item.id, merged_pids)
        self._maybe_commit()
        return item

    def _row_to_plan(self, r: sqlite3.Row) -> PlanItem:
        cols = set(r.keys())
        raw_pids = r["person_ids_json"] if "person_ids_json" in cols else "[]"
        try:
            pids = [str(x).strip() for x in json.loads(raw_pids or "[]") if str(x).strip()]
        except Exception:
            pids = []
        created_at = float(r["created_at"])
        lb = float(r["last_boosted_at"]) if ("last_boosted_at" in cols and r["last_boosted_at"]) else created_at
        return PlanItem(
            id=int(r["id"]),
            content=r["content"],
            due_at=float(r["due_at"]) if r["due_at"] is not None else None,
            chat_id=r["chat_id"],
            status=r["status"],
            created_at=created_at,
            base_priority=float(r["base_priority"]) if "base_priority" in cols else 0.72,
            priority_tier=str(r["priority_tier"] or "mid") if "priority_tier" in cols else "mid",
            last_boosted_at=lb,
            boost_count=int(r["boost_count"] or 0) if "boost_count" in cols else 0,
            promoted_to_ltm=bool(r["promoted_to_ltm"]) if "promoted_to_ltm" in cols else False,
            person_ids=pids,
            use_count=int(r["use_count"] or 0) if "use_count" in cols else 0,
            last_used_at=float(r["last_used_at"] or 0.0) if "last_used_at" in cols else 0.0,
            idle_wakes=int(r["idle_wakes"] or 0) if "idle_wakes" in cols else 0,
            last_idle_counted_at=float(r["last_idle_counted_at"] or 0.0) if "last_idle_counted_at" in cols else 0.0,
        )

    def list_all_plans(self, limit: int = 500) -> list[PlanItem]:
        rows = self._conn.execute(
            "SELECT * FROM plans ORDER BY id ASC LIMIT ?",
            (limit,),
        ).fetchall()
        return [self._row_to_plan(r) for r in rows]

    def get_table_counts(self) -> dict[str, int]:
        """返回核心数据表的当前记录数，便于清空前预览确认。"""
        counts: dict[str, int] = {}
        for tbl in ("memories", "user_profiles", "plans", "messages", "chats", "skim_cache"):
            row = self._conn.execute(f"SELECT COUNT(*) AS cnt FROM {tbl}").fetchone()
            counts[tbl] = int(row["cnt"]) if row else 0
        row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM runtime_state WHERE key = 'handoff'"
        ).fetchone()
        counts["handoff"] = int(row["cnt"]) if row else 0
        return counts

    def clear_memories(self, *, active_only: bool = False) -> int:
        if active_only:
            self._conn.execute(
                """DELETE FROM memory_person_tags
                   WHERE memory_id IN (SELECT id FROM memories WHERE status = 'active')"""
            )
            cur = self._conn.execute("DELETE FROM memories WHERE status = 'active'")
        else:
            self._conn.execute("DELETE FROM memory_person_tags")
            cur = self._conn.execute("DELETE FROM memories")
            self._conn.execute("INSERT INTO memories_fts(memories_fts) VALUES ('rebuild')")
        self._maybe_commit()
        return cur.rowcount

    def clear_plans(self, *, pending_only: bool = False) -> int:
        cur = self._conn.execute("DELETE FROM plans WHERE status = 'pending'" if pending_only else "DELETE FROM plans")
        self._maybe_commit()
        return cur.rowcount

    def clear_handoff(self) -> int:
        cnt = self.get_table_counts()["handoff"]
        self._conn.execute("DELETE FROM runtime_state WHERE key IN ('handoff', 'last_wake')")
        self._maybe_commit()
        return cnt

    def clear_messages_and_chats(self) -> int:
        cnt = self.get_table_counts()["messages"]
        self._conn.execute("DELETE FROM messages")
        self._conn.execute("DELETE FROM chat_cursors")
        self._conn.execute("DELETE FROM chats")
        self._conn.execute("DELETE FROM skim_cache")
        self._maybe_commit()
        return cnt

    def search_memories_fts(
        self,
        query: str,
        *,
        limit: int = 25,
    ) -> list[tuple[MemoryItem, float]]:
        """使用 FTS5 进行中英文检索；若分词结果为空或命中不足，则自动用 LIKE 兜底。"""
        now = time.time()
        raw_tokens = [t for t in tokenize_for_fts(query).split() if t]
        results: list[tuple[MemoryItem, float]] = []
        seen_ids: set[int] = set()

        if raw_tokens:
            # 去重并优先保留多字词（中文 bigram 与英文/数字词），再补单字，上限提升至 48 以消除长查询前 12 字盲区
            deduped = list(dict.fromkeys(raw_tokens))
            multi_tokens = [t for t in deduped if len(t) >= 2]
            single_tokens = [t for t in deduped if len(t) == 1]
            selected = multi_tokens[:40]
            if len(selected) < 48:
                selected.extend(single_tokens[: 48 - len(selected)])
            safe_terms = [
                f'"{cleaned}"'
                for t in selected
                if (cleaned := t.replace('"', "").strip())
            ]
            fts_expr = " OR ".join(safe_terms)
            sql = """
                SELECT m.*, bm25(memories_fts) AS rank_score
                FROM memories_fts
                JOIN memories m ON m.id = memories_fts.rowid
                WHERE memories_fts MATCH ?
                  AND m.status = 'active'
                  AND (m.expires_at IS NULL OR m.expires_at > ?)
                ORDER BY rank_score ASC LIMIT ?
            """
            try:
                rows = self._conn.execute(sql, (fts_expr, now, limit)).fetchall()
                for r in rows:
                    item = self._row_to_memory(r)
                    # SQLite bm25 越小（越负）越相关，映射到 (0, 1]
                    bm25_val = abs(float(r["rank_score"]))
                    rel = bm25_val / (1.0 + bm25_val) if bm25_val > 0 else 0.35
                    results.append((item, rel))
                    seen_ids.add(item.id)
            except sqlite3.OperationalError:
                pass

        # LIKE 兜底，保证极端短词也能捞出结果
        if len(results) < limit and query.strip():
            like_sql = """
                SELECT * FROM memories
                WHERE status = 'active'
                  AND (expires_at IS NULL OR expires_at > ?)
                  AND (content LIKE ? OR keywords LIKE ?)
                ORDER BY importance DESC, last_accessed_at DESC LIMIT ?
            """
            for r in self._conn.execute(
                like_sql, (now, f"%{query.strip()}%", f"%{query.strip()}%", limit)
            ).fetchall():
                item = self._row_to_memory(r)
                if item.id not in seen_ids:
                    results.append((item, 0.45))
                    seen_ids.add(item.id)

        self._attach_person_tags([it for it, _ in results])
        return results[:limit]

    # ------------------------------------------------------------------
    # 中期记忆池 / 计划栈（Plans）
    # ------------------------------------------------------------------

    def get_plan(self, plan_id: int) -> PlanItem | None:
        r = self._conn.execute("SELECT * FROM plans WHERE id = ?", (int(plan_id),)).fetchone()
        if r is None:
            return None
        return self._row_to_plan(r)

    def add_plan(
        self,
        content: str,
        due_at: float | None = None,
        chat_id: str | None = None,
        *,
        base_priority: float = 0.72,
        priority_tier: str = "mid",
        last_boosted_at: float | None = None,
        boost_count: int = 0,
        promoted_to_ltm: bool = False,
        person_ids: list[str] | None = None,
        created_at: float | None = None,
        status: str = "pending",
        use_count: int = 0,
        last_used_at: float = 0.0,
        idle_wakes: int = 0,
        last_idle_counted_at: float = 0.0,
    ) -> PlanItem:
        now = float(created_at) if created_at is not None else time.time()
        lb = float(last_boosted_at) if last_boosted_at is not None and last_boosted_at > 0 else now
        clean_pids = list(
            dict.fromkeys(str(u).strip() for u in (person_ids or []) if str(u).strip())
        )
        cur = self._conn.execute(
            """
            INSERT INTO plans(
                content, due_at, chat_id, status, created_at,
                base_priority, priority_tier, last_boosted_at,
                boost_count, promoted_to_ltm, person_ids_json,
                use_count, last_used_at, idle_wakes, last_idle_counted_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                content,
                due_at,
                chat_id,
                status,
                now,
                float(base_priority),
                str(priority_tier or "mid"),
                lb,
                int(boost_count),
                1 if promoted_to_ltm else 0,
                json.dumps(clean_pids, ensure_ascii=False),
                max(0, int(use_count)),
                float(last_used_at or 0.0),
                max(0, int(idle_wakes)),
                float(last_idle_counted_at or 0.0),
            ),
        )
        self._maybe_commit()
        return PlanItem(
            id=int(cur.lastrowid),
            content=content,
            due_at=due_at,
            chat_id=chat_id,
            status=status,
            created_at=now,
            base_priority=float(base_priority),
            priority_tier=str(priority_tier or "mid"),
            last_boosted_at=lb,
            boost_count=int(boost_count),
            promoted_to_ltm=bool(promoted_to_ltm),
            person_ids=clean_pids,
            use_count=max(0, int(use_count)),
            last_used_at=float(last_used_at or 0.0),
            idle_wakes=max(0, int(idle_wakes)),
            last_idle_counted_at=float(last_idle_counted_at or 0.0),
        )

    def update_plan(
        self,
        plan_id: int,
        *,
        content: str | None = None,
        due_at: Any = ...,
        chat_id: Any = ...,
        base_priority: float | None = None,
        priority_tier: str | None = None,
        last_boosted_at: float | None = None,
        boost_count: int | None = None,
        promoted_to_ltm: bool | None = None,
        person_ids: list[str] | None = None,
        status: str | None = None,
        use_count: int | None = None,
        last_used_at: float | None = None,
        idle_wakes: int | None = None,
        last_idle_counted_at: float | None = None,
    ) -> PlanItem | None:
        existing = self.get_plan(plan_id)
        if existing is None:
            return None
        new_content = content if content is not None else existing.content
        new_due = existing.due_at if due_at is ... else due_at
        new_chat_id = existing.chat_id if chat_id is ... else chat_id
        new_bp = float(base_priority) if base_priority is not None else existing.base_priority
        new_tier = str(priority_tier) if priority_tier is not None else existing.priority_tier
        new_lb = float(last_boosted_at) if last_boosted_at is not None else existing.last_boosted_at
        new_bc = int(boost_count) if boost_count is not None else existing.boost_count
        new_prom = bool(promoted_to_ltm) if promoted_to_ltm is not None else existing.promoted_to_ltm
        new_pids = (
            list(dict.fromkeys(str(u).strip() for u in person_ids if str(u).strip()))
            if person_ids is not None
            else existing.person_ids
        )
        new_status = status if status is not None else existing.status
        new_uc = max(0, int(use_count)) if use_count is not None else existing.use_count
        new_lu = float(last_used_at) if last_used_at is not None else existing.last_used_at
        new_iw = max(0, int(idle_wakes)) if idle_wakes is not None else existing.idle_wakes
        new_lic = float(last_idle_counted_at) if last_idle_counted_at is not None else existing.last_idle_counted_at
        self._conn.execute(
            """
            UPDATE plans
            SET content = ?, due_at = ?, chat_id = ?, base_priority = ?, priority_tier = ?,
                last_boosted_at = ?, boost_count = ?, promoted_to_ltm = ?,
                person_ids_json = ?, status = ?,
                use_count = ?, last_used_at = ?, idle_wakes = ?, last_idle_counted_at = ?
            WHERE id = ?
            """,
            (
                new_content,
                new_due,
                new_chat_id,
                new_bp,
                new_tier,
                new_lb,
                new_bc,
                1 if new_prom else 0,
                json.dumps(new_pids, ensure_ascii=False),
                new_status,
                new_uc,
                new_lu,
                new_iw,
                new_lic,
                int(plan_id),
            ),
        )
        self._maybe_commit()
        return self.get_plan(plan_id)

    def delete_plan(self, plan_id: int) -> bool:
        cur = self._conn.execute("DELETE FROM plans WHERE id = ?", (int(plan_id),))
        self._maybe_commit()
        return cur.rowcount > 0

    def list_pending_plans(self, limit: int = 20) -> list[PlanItem]:
        rows = self._conn.execute(
            """
            SELECT * FROM plans
            WHERE status = 'pending'
            ORDER BY COALESCE(due_at, 9999999999) ASC, created_at ASC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [self._row_to_plan(r) for r in rows]

    def get_due_plans(self, now: float | None = None) -> list[PlanItem]:
        ts = now if now is not None else time.time()
        rows = self._conn.execute(
            """
            SELECT * FROM plans
            WHERE status = 'pending' AND due_at IS NOT NULL AND due_at <= ?
            ORDER BY due_at ASC
            """,
            (ts,),
        ).fetchall()
        return [self._row_to_plan(r) for r in rows]

    def update_plan_status(self, plan_id: int, status: str) -> None:
        self._conn.execute("UPDATE plans SET status = ? WHERE id = ?", (status, plan_id))
        self._maybe_commit()

    # ------------------------------------------------------------------
    # 运行时状态（Handoff 交接、节律状态持久化）
    # ------------------------------------------------------------------

    SLEEP_QUEUE_KEY = "sleep_consolidation_queue"
    _MEMORY_WORK_GENERATION_KEY = "memory_work_generation"

    def memory_work_generation(self) -> int:
        raw = self.get_state(self._MEMORY_WORK_GENERATION_KEY)
        return int(raw["generation"]) if raw else 0

    def reset_memory_work(self, *, clear_sleep_queue: bool) -> int:
        """使其他进程已捕获的巩固结果失效，可同时丢弃本地观察队列。"""
        with self.atomic(immediate=True):
            self.set_state(self._MEMORY_WORK_GENERATION_KEY, {"generation": self.memory_work_generation() + 1})
            if not clear_sleep_queue:
                return 0
            return self._conn.execute("DELETE FROM runtime_state WHERE key = ?", (self.SLEEP_QUEUE_KEY,)).rowcount

    def get_state(self, key: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT value_json FROM runtime_state WHERE key = ?",
            (key,),
        ).fetchone()
        if not row:
            return None
        return json.loads(row["value_json"])

    def set_state(self, key: str, value: dict[str, Any]) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO runtime_state(key, value_json, updated_at)
            VALUES (?, ?, ?)
            """,
            (key, json.dumps(value, ensure_ascii=False), time.time()),
        )
        self._maybe_commit()

    def load_handoff(self) -> HandoffState:
        raw = self.get_state("handoff")
        if not raw:
            return HandoffState()
        return HandoffState(
            short_term_memo=raw.get("short_term_memo", ""),
            mood=raw.get("mood", "平静"),
            last_focus_chat_id=raw.get("last_focus_chat_id"),
            last_focus_chat_name=raw.get("last_focus_chat_name", ""),
            verbatim_tail=list(raw.get("verbatim_tail", [])),
            updated_at=float(raw.get("updated_at", time.time())),
        )

    def save_handoff(self, handoff: HandoffState) -> None:
        self.set_state(
            "handoff",
            {
                "short_term_memo": handoff.short_term_memo,
                "mood": handoff.mood,
                "last_focus_chat_id": handoff.last_focus_chat_id,
                "last_focus_chat_name": handoff.last_focus_chat_name,
                "verbatim_tail": handoff.verbatim_tail,
                "updated_at": handoff.updated_at,
            },
        )

    def load_last_wake(self) -> LastWakeRecord | None:
        raw = self.get_state("last_wake")
        if not raw:
            return None
        return LastWakeRecord(
            session_id=str(raw.get("session_id") or ""),
            wake_reason=str(raw.get("wake_reason") or ""),
            wake_summary=str(raw.get("wake_summary") or ""),
            close_reason=str(raw.get("close_reason") or ""),
            steps=int(raw.get("steps") or 0),
            messages_sent=int(raw.get("messages_sent") or 0),
            focus_chat_id=raw.get("focus_chat_id"),
            focus_chat_name=str(raw.get("focus_chat_name") or ""),
            next_wake_hint=str(raw.get("next_wake_hint") or "normal"),
            started_at=float(raw.get("started_at") or 0.0),
            ended_at=float(raw.get("ended_at") or 0.0),
        )

    def save_last_wake(self, record: LastWakeRecord) -> None:
        self.set_state(
            "last_wake",
            {
                "session_id": record.session_id,
                "wake_reason": record.wake_reason,
                "wake_summary": record.wake_summary,
                "close_reason": record.close_reason,
                "steps": record.steps,
                "messages_sent": record.messages_sent,
                "focus_chat_id": record.focus_chat_id,
                "focus_chat_name": record.focus_chat_name,
                "next_wake_hint": record.next_wake_hint,
                "started_at": record.started_at,
                "ended_at": record.ended_at,
            },
        )

    # ------------------------------------------------------------------
    # 群成员个人印象档案（user_profiles）
    # ------------------------------------------------------------------

    def _row_to_profile(self, row: sqlite3.Row) -> UserProfile:
        cols = set(row.keys())
        return UserProfile(
            user_id=str(row["user_id"]),
            canonical_name=str(row["canonical_name"] or ""),
            last_nickname=str(row["last_nickname"] or ""),
            aliases=list(json.loads(row["aliases_json"] or "[]")),
            impression=str(row["impression"] or ""),
            familiarity=str(row["familiarity"] or "陌生"),
            affinity=float(row["affinity"] or 0.0),
            at_attempt_ts=[float(x) for x in json.loads(row["at_attempt_ts_json"] or "[]")],
            at_success_ts=[float(x) for x in json.loads(row["at_success_ts_json"] or "[]")],
            last_interaction_summary=str(row["last_interaction_summary"] or ""),
            last_interaction_at=float(row["last_interaction_at"] or 0.0),
            first_seen_chat_id=str(row["first_seen_chat_id"] or "") if "first_seen_chat_id" in cols else "",
            first_seen_chat_name=str(row["first_seen_chat_name"] or "") if "first_seen_chat_name" in cols else "",
            updated_at=float(row["updated_at"] or 0.0),
        )

    def get_user_profile(self, user_id: str) -> UserProfile | None:
        row = self._conn.execute(
            "SELECT * FROM user_profiles WHERE user_id = ?",
            (str(user_id),),
        ).fetchone()
        return self._row_to_profile(row) if row else None

    def get_user_by_canonical_name(self, canonical_name: str) -> UserProfile | None:
        """按全局唯一固定称呼（忽略大小写）精确查找群成员档案。"""
        q = canonical_name.strip()
        if not q:
            return None
        row = self._conn.execute(
            "SELECT * FROM user_profiles WHERE canonical_name = ? COLLATE NOCASE LIMIT 1",
            (q,),
        ).fetchone()
        return self._row_to_profile(row) if row else None

    def is_canonical_name_taken(
        self, canonical_name: str, *, exclude_user_id: str | None = None
    ) -> bool:
        """检查某个固定称呼是否已被其他 QQ 用户占用（忽略大小写）。"""
        q = canonical_name.strip()
        if not q:
            return True
        if exclude_user_id is not None:
            row = self._conn.execute(
                """
                SELECT 1 FROM user_profiles
                WHERE canonical_name = ? COLLATE NOCASE AND user_id != ?
                LIMIT 1
                """,
                (q, str(exclude_user_id)),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT 1 FROM user_profiles WHERE canonical_name = ? COLLATE NOCASE LIMIT 1",
                (q,),
            ).fetchone()
        return row is not None

    def allocate_unique_canonical_name(
        self,
        candidates: list[str],
        user_id: str,
        *,
        exclude_user_id: str | None = None,
        first_seen_chat_name: str = "",
        first_seen_chat_type: str = "group",
    ) -> str:
        """确定性分配全局唯一称呼：优先 QQ 昵称，撞名优先加初识群简称或“(私聊)”，再回退备用名/编号。"""
        rows = self._conn.execute(
            "SELECT user_id, canonical_name FROM user_profiles WHERE canonical_name != ''"
        ).fetchall()
        taken = {
            str(r["canonical_name"]).casefold()
            for r in rows
            if exclude_user_id is None or str(r["user_id"]) != str(exclude_user_id)
        }
        return self._pick_unique_from_taken(
            candidates,
            str(user_id),
            taken,
            first_seen_chat_name=first_seen_chat_name,
            first_seen_chat_type=first_seen_chat_type,
        )

    def upsert_user_profile(self, profile: UserProfile) -> UserProfile:
        self._conn.execute(
            """
            INSERT INTO user_profiles(
                user_id, canonical_name, last_nickname, aliases_json, impression, familiarity,
                affinity, at_attempt_ts_json, at_success_ts_json,
                last_interaction_summary, last_interaction_at,
                first_seen_chat_id, first_seen_chat_name, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                canonical_name = excluded.canonical_name,
                last_nickname = excluded.last_nickname,
                aliases_json = excluded.aliases_json,
                impression = excluded.impression,
                familiarity = excluded.familiarity,
                affinity = excluded.affinity,
                at_attempt_ts_json = excluded.at_attempt_ts_json,
                at_success_ts_json = excluded.at_success_ts_json,
                last_interaction_summary = excluded.last_interaction_summary,
                last_interaction_at = excluded.last_interaction_at,
                first_seen_chat_id = CASE
                    WHEN user_profiles.first_seen_chat_id != '' THEN user_profiles.first_seen_chat_id
                    ELSE excluded.first_seen_chat_id
                END,
                first_seen_chat_name = CASE
                    WHEN user_profiles.first_seen_chat_name != '' THEN user_profiles.first_seen_chat_name
                    ELSE excluded.first_seen_chat_name
                END,
                updated_at = excluded.updated_at
            """,
            (
                profile.user_id,
                profile.canonical_name,
                profile.last_nickname,
                json.dumps(profile.aliases[-12:], ensure_ascii=False),
                profile.impression,
                profile.familiarity,
                profile.affinity,
                json.dumps(profile.at_attempt_ts[-60:]),
                json.dumps(profile.at_success_ts[-60:]),
                profile.last_interaction_summary,
                profile.last_interaction_at,
                profile.first_seen_chat_id,
                profile.first_seen_chat_name,
                profile.updated_at,
            ),
        )
        self._maybe_commit()
        return profile

    def update_user_last_interaction(
        self, user_id: str, summary: str, at: float | None = None
    ) -> None:
        """记录某群友最近一次真实互动一句话锚点（v1.8.2，0-Token O(1) 更新）。"""
        uid = str(user_id or "").strip()
        cleaned = " ".join((summary or "").strip().split())
        if not uid or not cleaned:
            return
        if len(cleaned) > 64:
            cleaned = cleaned[:63].rstrip() + "…"
        ts = float(at) if at is not None else time.time()
        self._conn.execute(
            """
            UPDATE user_profiles
            SET last_interaction_summary = ?, last_interaction_at = ?, updated_at = MAX(updated_at, ?)
            WHERE user_id = ?
            """,
            (cleaned, ts, ts, uid),
        )
        self._maybe_commit()

    def find_user_profile(self, name_or_id: str) -> UserProfile | None:
        """支持通过精确 user_id、精确唯一称呼、当前昵称或历史别名/外号查找人物档案。"""
        q = name_or_id.strip()
        if not q:
            return None
        direct = self.get_user_profile(q)
        if direct is not None:
            return direct
        by_canonical = self.get_user_by_canonical_name(q)
        if by_canonical is not None:
            return by_canonical
        row = self._conn.execute(
            """
            SELECT * FROM user_profiles
            WHERE last_nickname = ? COLLATE NOCASE
            ORDER BY updated_at DESC LIMIT 1
            """,
            (q,),
        ).fetchone()
        if row is not None:
            return self._row_to_profile(row)
        row = self._conn.execute(
            """
            SELECT * FROM user_profiles
            WHERE canonical_name LIKE ? OR last_nickname LIKE ? OR aliases_json LIKE ?
            ORDER BY updated_at DESC LIMIT 1
            """,
            (f"%{q}%", f"%{q}%", f"%{q}%"),
        ).fetchone()
        return self._row_to_profile(row) if row else None

    def list_user_profiles(self, limit: int = 100) -> list[UserProfile]:
        rows = self._conn.execute(
            "SELECT * FROM user_profiles ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [self._row_to_profile(r) for r in rows]

    def clear_user_profiles(self) -> int:
        cnt = self.get_table_counts()["user_profiles"]
        self._conn.execute("DELETE FROM user_profiles")
        self._maybe_commit()
        return cnt

    def count_user_normal_messages_since(self, user_id: str, since_ts: float) -> int:
        """统计某用户在指定时间之后发出的非 @ 正常聊天条数（供个体 @ 稳态负反馈计算）。"""
        row = self._conn.execute(
            """
            SELECT COUNT(*) AS cnt FROM messages
            WHERE sender_id = ? AND is_self = 0 AND is_at_bot = 0 AND created_at >= ?
            """,
            (str(user_id), since_ts),
        ).fetchone()
        return int(row["cnt"]) if row else 0

    def count_messages_by_sender(self, sender_id: str) -> int:
        """统计指定发送者在本地消息流中的累计非自身发言条数（供 0-Token 熟络度演进）。"""
        row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM messages WHERE is_self = 0 AND sender_id = ?",
            (str(sender_id),),
        ).fetchone()
        return int(row["cnt"]) if row else 0

    def count_normal_messages_since_grouped(self, since_ts: float) -> dict[str, int]:
        """一次聚合统计所有用户在指定时间之后发出的非 @ 正常聊天条数（消除 /api/users N+1 查询）。"""
        rows = self._conn.execute(
            """
            SELECT sender_id, COUNT(*) AS cnt FROM messages
            WHERE is_self = 0 AND is_at_bot = 0 AND created_at >= ?
            GROUP BY sender_id
            """,
            (since_ts,),
        ).fetchall()
        return {str(r["sender_id"]): int(r["cnt"]) for r in rows}

    # ------------------------------------------------------------------
    # Token 消耗账本、开发者投喂与预期性价比 ROI 统计
    # ------------------------------------------------------------------

    def record_token_usage(
        self,
        *,
        ts: float,
        day_key: str,
        role: str,
        model: str,
        prompt_tokens: int,
        cached_tokens: int,
        completion_tokens: int,
        reasoning_tokens: int,
        effective_tokens: float,
        session_id: str = "",
        wake_reason: str = "",
        step_index: int = 0,
        thinking_enabled: bool = False,
        thinking_requested: bool = False,
        thinking_level: str = "",
        thinking_scene: str = "",
        compact_chars: int = 0,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO token_usage(
                ts, day_key, role, model, prompt_tokens, cached_tokens,
                completion_tokens, reasoning_tokens, effective_tokens,
                session_id, wake_reason, step_index, thinking_enabled,
                thinking_requested, thinking_level, thinking_scene, compact_chars
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                day_key,
                role,
                model,
                int(prompt_tokens),
                int(cached_tokens),
                int(completion_tokens),
                int(reasoning_tokens),
                float(effective_tokens),
                str(session_id or ""),
                str(wake_reason or ""),
                int(step_index or 0),
                1 if thinking_enabled else 0,
                1 if thinking_requested else 0,
                str(thinking_level or ""),
                str(thinking_scene or ""),
                int(compact_chars or 0),
            ),
        )
        self._maybe_commit()

    def count_recent_unread_in_window(self, since_ts: float) -> dict[str, int]:
        """统计每个活跃群聊在最近窗口内且位于已读游标之后的新增未读条数（用于热聊触发 ACTIVE 水群）。"""
        rows = self._conn.execute(
            """
            SELECT m.chat_id, COUNT(*) AS cnt
            FROM messages m
            JOIN chats c ON c.chat_id = m.chat_id
            LEFT JOIN chat_cursors rc ON rc.chat_id = m.chat_id
            WHERE c.status = 'active'
              AND c.chat_type = 'group'
              AND m.is_self = 0
              AND m.created_at >= ?
              AND m.seq > COALESCE(rc.last_read_seq, 0)
            GROUP BY m.chat_id
            """,
            (float(since_ts),),
        ).fetchall()
        return {str(r["chat_id"]): int(r["cnt"]) for r in rows}

    def get_message_activity_profile(
        self,
        since_ts: float,
        *,
        until_ts: float | None = None,
    ) -> dict[str, Any]:
        """按本地时区聚合统计窗口内非己方消息的 24 小时与星期分布（供节律规划器自动学习群作息权重）。"""
        where = "WHERE is_self = 0 AND created_at >= ?"
        params: list[Any] = [float(since_ts)]
        if until_ts is not None:
            where += " AND created_at < ?"
            params.append(float(until_ts))

        hourly_counts = [0] * 24
        hour_rows = self._conn.execute(
            f"""
            SELECT CAST(strftime('%H', created_at, 'unixepoch', 'localtime') AS INTEGER) AS hr,
                   COUNT(*) AS cnt
            FROM messages
            {where}
            GROUP BY hr
            """,
            tuple(params),
        ).fetchall()
        total_msgs = 0
        for r in hour_rows:
            hr = int(r["hr"] or 0) % 24
            cnt = int(r["cnt"] or 0)
            hourly_counts[hr] += cnt
            total_msgs += cnt

        weekday_totals = [0] * 7
        weekday_days = [0] * 7
        dow_rows = self._conn.execute(
            f"""
            SELECT CAST(strftime('%w', created_at, 'unixepoch', 'localtime') AS INTEGER) AS dow,
                   COUNT(*) AS cnt,
                   COUNT(DISTINCT date(created_at, 'unixepoch', 'localtime')) AS days
            FROM messages
            {where}
            GROUP BY dow
            """,
            tuple(params),
        ).fetchall()
        distinct_days = 0
        for r in dow_rows:
            # SQLite %w: 0=周日, 1=周一..6=周六 -> 转为 Python weekday: 0=周一..6=周日
            py_wd = (int(r["dow"] or 0) - 1) % 7
            weekday_totals[py_wd] = int(r["cnt"] or 0)
            weekday_days[py_wd] = int(r["days"] or 0)
            distinct_days += int(r["days"] or 0)

        return {
            "total_messages": total_msgs,
            "distinct_days": distinct_days,
            "hourly_counts": hourly_counts,
            "weekday_totals": weekday_totals,
            "weekday_days": weekday_days,
        }

    def get_token_analytics(
        self,
        *,
        since_ts: float,
        limit_sessions: int = 15,
    ) -> dict[str, Any]:
        """汇总指定时间窗内的细粒度 Token 开销归因、模型 Thinking 开启率、Compact 健康度与最近唤醒账单。"""
        rows = self._conn.execute(
            """
            SELECT
                id, ts, role, model, prompt_tokens, cached_tokens,
                completion_tokens, reasoning_tokens, effective_tokens,
                session_id, wake_reason, step_index, thinking_enabled,
                thinking_requested, thinking_level, thinking_scene, compact_chars
            FROM token_usage
            WHERE ts >= ?
            ORDER BY ts ASC, id ASC
            """,
            (float(since_ts),),
        ).fetchall()

        total_calls = len(rows)
        tot_prompt = 0
        tot_cached = 0
        tot_comp = 0
        tot_reas = 0
        tot_eff = 0.0

        # 按角色细分（main 再拆为开启思考 / 不思考）
        by_role: dict[str, dict[str, Any]] = {}
        # 按唤醒原因细分
        by_wake: dict[str, dict[str, Any]] = {}
        # Thinking 统计（仅针对主对话，尤其是 step >= 2 可选思考步）
        eligible_steps = 0
        requested_steps = 0
        enabled_main_steps = 0
        main_total_steps = 0
        think_on_eff: list[float] = []
        think_off_eff: list[float] = []
        think_on_out: list[int] = []
        think_off_out: list[int] = []
        think_on_reas: list[int] = []
        by_think_level: dict[str, dict[str, Any]] = {}
        by_think_scene: dict[str, dict[str, Any]] = {}
        compact_samples: list[int] = []
        main_prompt_samples: list[int] = []

        # 按 session_id 聚合最近唤醒账单（兼容旧记录无 session_id 时按 90s 间隔分桶）
        sessions_map: dict[str, dict[str, Any]] = {}
        legacy_bucket_idx = 0
        last_legacy_ts = 0.0

        for r in rows:
            role = str(r["role"] or "main")
            model = str(r["model"] or "")
            p_tok = int(r["prompt_tokens"] or 0)
            c_tok = int(r["cached_tokens"] or 0)
            o_tok = int(r["completion_tokens"] or 0)
            r_tok = int(r["reasoning_tokens"] or 0)
            eff = float(r["effective_tokens"] or 0.0)
            sid = str(r["session_id"] or "")
            w_reason = str(r["wake_reason"] or "")
            step_idx = int(r["step_index"] or 0)
            th_en = bool(int(r["thinking_enabled"] or 0) or (r_tok > 0 and role == "main"))
            th_req = bool(int(r["thinking_requested"] or 0))
            th_lv = str(r["thinking_level"] or "").strip().lower()
            if not th_lv and role in ("main", "memory", "skim"):
                th_lv = "low" if th_en else "off"
            th_sc = str(r["thinking_scene"] or "").strip()
            c_chars = int(r["compact_chars"] or 0)
            ts_val = float(r["ts"] or 0.0)

            tot_prompt += p_tok
            tot_cached += c_tok
            tot_comp += o_tok
            tot_reas += r_tok
            tot_eff += eff

            role_bucket = (
                ("main_think" if th_en else "main_fast")
                if role == "main"
                else role
            )
            rb = by_role.setdefault(
                role_bucket,
                {
                    "bucket": role_bucket,
                    "role": role,
                    "calls": 0,
                    "prompt_tokens": 0,
                    "cached_tokens": 0,
                    "completion_tokens": 0,
                    "reasoning_tokens": 0,
                    "effective_tokens": 0.0,
                    "models": {},
                },
            )
            rb["calls"] += 1
            rb["prompt_tokens"] += p_tok
            rb["cached_tokens"] += c_tok
            rb["completion_tokens"] += o_tok
            rb["reasoning_tokens"] += r_tok
            rb["effective_tokens"] += eff
            if model:
                rb["models"][model] = rb["models"].get(model, 0) + 1

            if role in ("main", "memory", "skim") and th_lv:
                lb = by_think_level.setdefault(
                    th_lv,
                    {
                        "level": th_lv,
                        "calls": 0,
                        "main_calls": 0,
                        "effective_tokens": 0.0,
                        "reasoning_tokens": 0,
                    },
                )
                lb["calls"] += 1
                if role == "main":
                    lb["main_calls"] += 1
                lb["effective_tokens"] += eff
                lb["reasoning_tokens"] += r_tok
                if th_sc:
                    scb = by_think_scene.setdefault(
                        th_sc,
                        {
                            "scene": th_sc,
                            "level": th_lv,
                            "calls": 0,
                            "effective_tokens": 0.0,
                            "reasoning_tokens": 0,
                        },
                    )
                    scb["calls"] += 1
                    scb["effective_tokens"] += eff
                    scb["reasoning_tokens"] += r_tok

            if role == "main":
                main_total_steps += 1
                main_prompt_samples.append(p_tok)
                if c_chars > 0:
                    compact_samples.append(c_chars)
                if step_idx >= 2:
                    eligible_steps += 1
                    if th_req or th_en:
                        requested_steps += 1
                if th_en:
                    enabled_main_steps += 1
                    think_on_eff.append(eff)
                    think_on_out.append(o_tok)
                    think_on_reas.append(r_tok)
                else:
                    think_off_eff.append(eff)
                    think_off_out.append(o_tok)

            # 归并到 Session 账单（跳过纯后台零散 embedding，但保留带 session_id 的 memory/skim）
            if sid:
                sess_key = sid
            elif role in ("main", "skim", "memory"):
                if last_legacy_ts <= 0 or (ts_val - last_legacy_ts) > 90.0:
                    legacy_bucket_idx += 1
                last_legacy_ts = ts_val
                sess_key = f"legacy_{legacy_bucket_idx}"
            else:
                sess_key = ""

            if sess_key:
                sb = sessions_map.setdefault(
                    sess_key,
                    {
                        "session_id": sess_key,
                        "started_at": ts_val,
                        "ended_at": ts_val,
                        "wake_reason": w_reason or "unknown",
                        "model": model,
                        "main_steps": 0,
                        "thinking_steps": 0,
                        "eligible_steps": 0,
                        "sub_calls": 0,
                        "prompt_tokens": 0,
                        "cached_tokens": 0,
                        "completion_tokens": 0,
                        "reasoning_tokens": 0,
                        "effective_tokens": 0.0,
                        "compact_chars_sum": 0,
                        "compact_chars_cnt": 0,
                    },
                )
                sb["ended_at"] = max(sb["ended_at"], ts_val)
                if w_reason and sb["wake_reason"] == "unknown":
                    sb["wake_reason"] = w_reason
                if model and role == "main":
                    sb["model"] = model
                sb["prompt_tokens"] += p_tok
                sb["cached_tokens"] += c_tok
                sb["completion_tokens"] += o_tok
                sb["reasoning_tokens"] += r_tok
                sb["effective_tokens"] += eff
                if role == "main":
                    sb["main_steps"] += 1
                    if step_idx >= 2:
                        sb["eligible_steps"] += 1
                    if th_en:
                        sb["thinking_steps"] += 1
                    if c_chars > 0:
                        sb["compact_chars_sum"] += c_chars
                        sb["compact_chars_cnt"] += 1
                else:
                    sb["sub_calls"] += 1

        # 按唤醒原因汇总
        for sb in sessions_map.values():
            wk = sb["wake_reason"] or "unknown"
            wb = by_wake.setdefault(
                wk,
                {
                    "wake_reason": wk,
                    "sessions": 0,
                    "main_steps": 0,
                    "thinking_steps": 0,
                    "eligible_steps": 0,
                    "effective_tokens": 0.0,
                    "prompt_tokens": 0,
                    "cached_tokens": 0,
                    "completion_tokens": 0,
                },
            )
            wb["sessions"] += 1
            wb["main_steps"] += sb["main_steps"]
            wb["thinking_steps"] += sb["thinking_steps"]
            wb["eligible_steps"] += sb["eligible_steps"]
            wb["effective_tokens"] += sb["effective_tokens"]
            wb["prompt_tokens"] += sb["prompt_tokens"]
            wb["cached_tokens"] += sb["cached_tokens"]
            wb["completion_tokens"] += sb["completion_tokens"]

        role_list = []
        for rb in sorted(by_role.values(), key=lambda x: x["effective_tokens"], reverse=True):
            top_model = max(rb["models"].items(), key=lambda kv: kv[1])[0] if rb["models"] else ""
            role_list.append(
                {
                    "bucket": rb["bucket"],
                    "role": rb["role"],
                    "model": top_model,
                    "calls": rb["calls"],
                    "prompt_tokens": rb["prompt_tokens"],
                    "cached_tokens": rb["cached_tokens"],
                    "completion_tokens": rb["completion_tokens"],
                    "reasoning_tokens": rb["reasoning_tokens"],
                    "effective_tokens": round(rb["effective_tokens"], 1),
                    "share_pct": round((rb["effective_tokens"] / tot_eff * 100.0) if tot_eff > 0 else 0.0, 1),
                }
            )

        wake_list = []
        for wb in sorted(by_wake.values(), key=lambda x: x["effective_tokens"], reverse=True):
            sc = max(1, wb["sessions"])
            el = wb["eligible_steps"]
            wake_list.append(
                {
                    "wake_reason": wb["wake_reason"],
                    "sessions": wb["sessions"],
                    "main_steps": wb["main_steps"],
                    "thinking_steps": wb["thinking_steps"],
                    "eligible_steps": el,
                    "thinking_rate": round((wb["thinking_steps"] / el) if el > 0 else 0.0, 3),
                    "effective_tokens": round(wb["effective_tokens"], 1),
                    "avg_eff_per_session": round(wb["effective_tokens"] / sc, 1),
                    "share_pct": round((wb["effective_tokens"] / tot_eff * 100.0) if tot_eff > 0 else 0.0, 1),
                }
            )

        recent_sessions = []
        for sb in sorted(sessions_map.values(), key=lambda x: x["started_at"], reverse=True)[
            : max(1, int(limit_sessions))
        ]:
            p_sum = sb["prompt_tokens"]
            recent_sessions.append(
                {
                    "session_id": sb["session_id"],
                    "started_at": sb["started_at"],
                    "duration_sec": round(max(0.0, sb["ended_at"] - sb["started_at"]), 1),
                    "wake_reason": sb["wake_reason"],
                    "model": sb["model"],
                    "main_steps": sb["main_steps"],
                    "thinking_steps": sb["thinking_steps"],
                    "sub_calls": sb["sub_calls"],
                    "prompt_tokens": p_sum,
                    "cached_tokens": sb["cached_tokens"],
                    "cache_hit_rate": round((sb["cached_tokens"] / p_sum) if p_sum > 0 else 0.0, 3),
                    "completion_tokens": sb["completion_tokens"],
                    "reasoning_tokens": sb["reasoning_tokens"],
                    "effective_tokens": round(sb["effective_tokens"], 1),
                    "avg_compact_chars": (
                        round(sb["compact_chars_sum"] / sb["compact_chars_cnt"], 1)
                        if sb["compact_chars_cnt"] > 0
                        else 0.0
                    ),
                }
            )

        level_order = ("off", "minimal", "low", "medium", "high")
        total_level_calls = sum(int(v["calls"]) for v in by_think_level.values())
        level_list = []
        for lv_name in level_order:
            lb = by_think_level.get(lv_name)
            if not lb:
                continue
            cnt = int(lb["calls"])
            level_list.append(
                {
                    "level": lv_name,
                    "calls": cnt,
                    "main_calls": int(lb["main_calls"]),
                    "share_pct": round((cnt / total_level_calls * 100.0) if total_level_calls > 0 else 0.0, 1),
                    "effective_tokens": round(float(lb["effective_tokens"]), 1),
                    "avg_eff": round((float(lb["effective_tokens"]) / cnt) if cnt > 0 else 0.0, 1),
                    "reasoning_tokens": int(lb["reasoning_tokens"]),
                    "avg_reasoning": round((int(lb["reasoning_tokens"]) / cnt) if cnt > 0 else 0.0, 1),
                }
            )
        scene_list = sorted(
            (
                {
                    "scene": v["scene"],
                    "level": v["level"],
                    "calls": int(v["calls"]),
                    "effective_tokens": round(float(v["effective_tokens"]), 1),
                    "reasoning_tokens": int(v["reasoning_tokens"]),
                }
                for v in by_think_scene.values()
            ),
            key=lambda x: (-x["calls"], -x["effective_tokens"]),
        )[:12]

        return {
            "totals": {
                "calls": total_calls,
                "sessions": len(sessions_map),
                "prompt_tokens": tot_prompt,
                "cached_tokens": tot_cached,
                "cache_hit_rate": round((tot_cached / tot_prompt) if tot_prompt > 0 else 0.0, 3),
                "completion_tokens": tot_comp,
                "reasoning_tokens": tot_reas,
                "effective_tokens": round(tot_eff, 1),
            },
            "thinking": {
                "main_total_steps": main_total_steps,
                "eligible_steps": eligible_steps,
                "requested_steps": requested_steps,
                "enabled_steps": enabled_main_steps,
                "request_rate": round((requested_steps / eligible_steps) if eligible_steps > 0 else 0.0, 3),
                "overall_rate": round((enabled_main_steps / main_total_steps) if main_total_steps > 0 else 0.0, 3),
                "on_avg_eff": round(sum(think_on_eff) / len(think_on_eff), 1) if think_on_eff else 0.0,
                "off_avg_eff": round(sum(think_off_eff) / len(think_off_eff), 1) if think_off_eff else 0.0,
                "on_avg_out": round(sum(think_on_out) / len(think_on_out), 1) if think_on_out else 0.0,
                "off_avg_out": round(sum(think_off_out) / len(think_off_out), 1) if think_off_out else 0.0,
                "on_avg_reasoning": round(sum(think_on_reas) / len(think_on_reas), 1) if think_on_reas else 0.0,
                "by_level": level_list,
                "by_scene": scene_list,
            },
            "compact": {
                "avg_compact_chars": (
                    round(sum(compact_samples) / len(compact_samples), 1) if compact_samples else 0.0
                ),
                "avg_step_prompt_tokens": (
                    round(sum(main_prompt_samples) / len(main_prompt_samples), 1)
                    if main_prompt_samples
                    else 0.0
                ),
                "cache_hit_rate": round((tot_cached / tot_prompt) if tot_prompt > 0 else 0.0, 3),
            },
            "by_role": role_list,
            "by_wake_reason": wake_list,
            "recent_sessions": recent_sessions,
        }

    def sum_effective_tokens_since(self, since_ts: float, *, until_ts: float | None = None) -> float:
        sql = "SELECT COALESCE(SUM(effective_tokens), 0.0) AS total FROM token_usage WHERE ts >= ?"
        if until_ts is None:
            row = self._conn.execute(sql, (since_ts,)).fetchone()
        else:
            row = self._conn.execute(sql + " AND ts < ?", (since_ts, until_ts)).fetchone()
        return float(row["total"]) if row else 0.0

    def sum_session_effective_tokens(self, session_id: str, *, role: str) -> float:
        row = self._conn.execute(
            "SELECT COALESCE(SUM(effective_tokens), 0.0) FROM token_usage WHERE session_id = ? AND role = ?",
            (session_id, role),
        ).fetchone()
        return float(row[0])

    def get_last_token_usage_ts(self) -> float | None:
        """返回最近一次真实 Token 消耗记录的时间戳（用于四池 ODE 冷启动精准锚定回充起点）。"""
        row = self._conn.execute("SELECT MAX(ts) AS max_ts FROM token_usage").fetchone()
        if not row or row["max_ts"] is None:
            return None
        return float(row["max_ts"])

    def get_day_token_summary(self, day_key: str) -> dict[str, Any]:
        """汇总指定自然日的 Token 消耗总量、KV Cache 命中率与按角色拆分。"""
        row = self._conn.execute(
            """
            SELECT
                COUNT(*) AS calls,
                COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                COALESCE(SUM(cached_tokens), 0) AS cached_tokens,
                COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                COALESCE(SUM(reasoning_tokens), 0) AS reasoning_tokens,
                COALESCE(SUM(effective_tokens), 0.0) AS effective_tokens
            FROM token_usage
            WHERE day_key = ?
            """,
            (day_key,),
        ).fetchone()
        by_role_rows = self._conn.execute(
            """
            SELECT
                role,
                COUNT(*) AS calls,
                COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                COALESCE(SUM(cached_tokens), 0) AS cached_tokens,
                COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                COALESCE(SUM(effective_tokens), 0.0) AS effective_tokens
            FROM token_usage
            WHERE day_key = ?
            GROUP BY role
            """,
            (day_key,),
        ).fetchall()
        prompt_t = int(row["prompt_tokens"]) if row else 0
        cached_t = int(row["cached_tokens"]) if row else 0
        cache_rate = (cached_t / prompt_t) if prompt_t > 0 else 0.0
        return {
            "day_key": day_key,
            "calls": int(row["calls"]) if row else 0,
            "prompt_tokens": prompt_t,
            "cached_tokens": cached_t,
            "completion_tokens": int(row["completion_tokens"]) if row else 0,
            "reasoning_tokens": int(row["reasoning_tokens"]) if row else 0,
            "effective_tokens": round(float(row["effective_tokens"]), 1) if row else 0.0,
            "cache_hit_rate": round(cache_rate, 4),
            "by_role": {
                str(r["role"]): {
                    "calls": int(r["calls"]),
                    "prompt_tokens": int(r["prompt_tokens"]),
                    "cached_tokens": int(r["cached_tokens"]),
                    "completion_tokens": int(r["completion_tokens"]),
                    "effective_tokens": round(float(r["effective_tokens"]), 1),
                }
                for r in by_role_rows
            },
        }

    def get_day_token_breakdown_by_model(self, day_key: str) -> list[dict[str, Any]]:
        """按 (role, model) 拆解指定自然日的 Token 消耗，供精确成本核算使用。"""
        rows = self._conn.execute(
            """
            SELECT
                role,
                model,
                COUNT(*) AS calls,
                COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                COALESCE(SUM(cached_tokens), 0) AS cached_tokens,
                COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                COALESCE(SUM(reasoning_tokens), 0) AS reasoning_tokens,
                COALESCE(SUM(effective_tokens), 0.0) AS effective_tokens
            FROM token_usage
            WHERE day_key = ?
            GROUP BY role, model
            ORDER BY effective_tokens DESC
            """,
            (day_key,),
        ).fetchall()
        return [
            {
                "role": str(r["role"]),
                "model": str(r["model"]),
                "calls": int(r["calls"]),
                "prompt_tokens": int(r["prompt_tokens"]),
                "cached_tokens": int(r["cached_tokens"]),
                "completion_tokens": int(r["completion_tokens"]),
                "reasoning_tokens": int(r["reasoning_tokens"]),
                "effective_tokens": round(float(r["effective_tokens"]), 1),
            }
            for r in rows
        ]

    def list_hourly_token_buckets(self, *, hours: int = 24, now: float | None = None) -> list[dict[str, Any]]:
        """返回最近 N 小时按小时聚合的等效 Token 消耗与按模型明细（供 WebUI 柱状图与成本提示使用）。"""
        ts = now if now is not None else time.time()
        cur_hour_start = int(ts // 3600) * 3600
        start_ts = cur_hour_start - (hours - 1) * 3600
        rows = self._conn.execute(
            """
            SELECT
                CAST(ts / 3600 AS INTEGER) * 3600 AS bucket_ts,
                role,
                model,
                COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                COALESCE(SUM(cached_tokens), 0) AS cached_tokens,
                COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                COALESCE(SUM(effective_tokens), 0.0) AS eff,
                COUNT(*) AS calls
            FROM token_usage
            WHERE ts >= ?
            GROUP BY bucket_ts, role, model
            ORDER BY bucket_ts ASC
            """,
            (float(start_ts),),
        ).fetchall()
        by_bucket: dict[int, list[dict[str, Any]]] = {}
        for r in rows:
            b = int(r["bucket_ts"])
            by_bucket.setdefault(b, []).append(
                {
                    "role": str(r["role"]),
                    "model": str(r["model"]),
                    "prompt_tokens": int(r["prompt_tokens"]),
                    "cached_tokens": int(r["cached_tokens"]),
                    "completion_tokens": int(r["completion_tokens"]),
                    "effective_tokens": float(r["eff"]),
                    "calls": int(r["calls"]),
                }
            )
        out: list[dict[str, Any]] = []
        for i in range(hours):
            b = start_ts + i * 3600
            parts = by_bucket.get(b, [])
            eff = sum(p["effective_tokens"] for p in parts)
            calls = sum(p["calls"] for p in parts)
            out.append(
                {
                    "bucket_ts": float(b),
                    "effective_tokens": round(eff, 1),
                    "calls": calls,
                    "parts": parts,
                }
            )
        return out

    def prune_old_token_usage(self, older_than_ts: float) -> int:
        cur = self._conn.execute("DELETE FROM token_usage WHERE ts < ?", (older_than_ts,))
        self._maybe_commit()
        return cur.rowcount or 0

    def add_token_feed(
        self,
        *,
        day_key: str,
        amount: int,
        mood_bonus: float,
        note: str = "",
        source: str = "cli",
        created_at: float | None = None,
    ) -> dict[str, Any]:
        ts = created_at if created_at is not None else time.time()
        cur = self._conn.execute(
            """
            INSERT INTO token_feeds(day_key, amount, mood_bonus, note, source, consumed_at, created_at)
            VALUES (?, ?, ?, ?, ?, NULL, ?)
            """,
            (day_key, int(amount), float(mood_bonus), note.strip(), source, ts),
        )
        self._maybe_commit()
        return {
            "id": int(cur.lastrowid),
            "day_key": day_key,
            "amount": int(amount),
            "mood_bonus": float(mood_bonus),
            "note": note.strip(),
            "source": source,
            "consumed_at": None,
            "created_at": ts,
        }

    def sum_day_token_feeds(self, day_key: str) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(SUM(amount), 0) AS total FROM token_feeds WHERE day_key = ?",
            (day_key,),
        ).fetchone()
        return int(row["total"]) if row else 0

    def sum_month_token_feeds(self, month_key: str) -> int:
        """汇总指定自然月（YYYY-MM）累计投喂的等效 Token 总量。"""
        row = self._conn.execute(
            "SELECT COALESCE(SUM(amount), 0) AS total FROM token_feeds WHERE day_key LIKE ?",
            (f"{month_key}-%",),
        ).fetchone()
        return int(row["total"]) if row else 0

    def sum_token_feeds_since(self, since_ts: float, *, until_ts: float | None = None) -> int:
        """汇总指定区间内投喂的等效 Token 总量（截止时间不包含在内）。"""
        if until_ts is None:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(amount), 0) AS total FROM token_feeds WHERE created_at >= ?",
                (since_ts,),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(amount), 0) AS total FROM token_feeds WHERE created_at >= ? AND created_at < ?",
                (since_ts, until_ts),
            ).fetchone()
        return int(row["total"]) if row else 0

    def list_unconsumed_feeds(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT * FROM token_feeds
            WHERE consumed_at IS NULL
            ORDER BY id ASC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "day_key": str(r["day_key"]),
                "amount": int(r["amount"]),
                "mood_bonus": float(r["mood_bonus"]),
                "note": str(r["note"]),
                "source": str(r["source"]),
                "consumed_at": None,
                "created_at": float(r["created_at"]),
            }
            for r in rows
        ]

    def mark_feeds_consumed(self, feed_ids: list[int], now: float | None = None) -> None:
        if not feed_ids:
            return
        ts = now if now is not None else time.time()
        placeholders = ",".join("?" for _ in feed_ids)
        self._conn.execute(
            f"UPDATE token_feeds SET consumed_at = ? WHERE id IN ({placeholders})",
            [ts, *feed_ids],
        )
        self._maybe_commit()

    def list_recent_feeds(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM token_feeds ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "day_key": str(r["day_key"]),
                "amount": int(r["amount"]),
                "mood_bonus": float(r["mood_bonus"]),
                "note": str(r["note"]),
                "source": str(r["source"]),
                "consumed_at": float(r["consumed_at"]) if r["consumed_at"] is not None else None,
                "created_at": float(r["created_at"]),
            }
            for r in rows
        ]

    def get_roi_stat(self, entity_key: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM roi_stats WHERE entity_key = ?",
            (entity_key,),
        ).fetchone()
        if not row:
            return None
        return {
            "entity_key": str(row["entity_key"]),
            "eff_n": float(row["eff_n"]),
            "pos_weight": float(row["pos_weight"]),
            "neg_weight": float(row["neg_weight"]),
            "ema_mood_delta": float(row["ema_mood_delta"]),
            "ema_cost": float(row["ema_cost"]),
            "last_seen_at": float(row["last_seen_at"]),
            "updated_at": float(row["updated_at"]),
        }

    def upsert_roi_stat(self, stat: dict[str, Any]) -> None:
        self._conn.execute(
            """
            INSERT INTO roi_stats(
                entity_key, eff_n, pos_weight, neg_weight, ema_mood_delta,
                ema_cost, last_seen_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(entity_key) DO UPDATE SET
                eff_n = excluded.eff_n,
                pos_weight = excluded.pos_weight,
                neg_weight = excluded.neg_weight,
                ema_mood_delta = excluded.ema_mood_delta,
                ema_cost = excluded.ema_cost,
                last_seen_at = excluded.last_seen_at,
                updated_at = excluded.updated_at
            """,
            (
                str(stat["entity_key"]),
                float(stat["eff_n"]),
                float(stat["pos_weight"]),
                float(stat["neg_weight"]),
                float(stat["ema_mood_delta"]),
                float(stat["ema_cost"]),
                float(stat["last_seen_at"]),
                float(stat["updated_at"]),
            ),
        )
        self._maybe_commit()

    def list_roi_stats(self, prefix: str = "", limit: int = 200) -> list[dict[str, Any]]:
        if prefix:
            rows = self._conn.execute(
                "SELECT * FROM roi_stats WHERE entity_key LIKE ? ORDER BY updated_at DESC LIMIT ?",
                (f"{prefix}%", limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM roi_stats ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "entity_key": str(r["entity_key"]),
                "eff_n": float(r["eff_n"]),
                "pos_weight": float(r["pos_weight"]),
                "neg_weight": float(r["neg_weight"]),
                "ema_mood_delta": float(r["ema_mood_delta"]),
                "ema_cost": float(r["ema_cost"]),
                "last_seen_at": float(r["last_seen_at"]),
                "updated_at": float(r["updated_at"]),
            }
            for r in rows
        ]

    def delete_state(self, key: str) -> None:
        self._conn.execute("DELETE FROM runtime_state WHERE key = ?", (key,))
        self._maybe_commit()

    def clear_roi_stats(self) -> int:
        cur = self._conn.execute("DELETE FROM roi_stats")
        self._maybe_commit()
        return cur.rowcount or 0

    def clear_token_feeds(self) -> int:
        cur = self._conn.execute("DELETE FROM token_feeds")
        self._maybe_commit()
        return cur.rowcount or 0

    def clear_token_usage(self) -> int:
        cur = self._conn.execute("DELETE FROM token_usage")
        self._maybe_commit()
        return cur.rowcount or 0

    def clear_token_usage_before(self, ts: float) -> None:
        self._conn.execute("DELETE FROM token_usage WHERE ts < ?", (ts,))
        self._maybe_commit()

    def list_token_usage_rows(self, *, since_ts: float | None = None, limit: int = 20000) -> list[dict[str, Any]]:
        where = "WHERE ts >= ?" if since_ts is not None else ""
        params = (since_ts, limit) if since_ts is not None else (limit,)
        return [
            dict(row)
            for row in self._conn.execute(
                f"""SELECT ts, day_key, role, model, prompt_tokens, cached_tokens, completion_tokens,
                           reasoning_tokens, effective_tokens, session_id, wake_reason, step_index,
                           thinking_enabled, thinking_requested, thinking_level, thinking_scene, compact_chars
                    FROM token_usage {where} ORDER BY ts, id LIMIT ?""",
                params,
            )
        ]

    def restore_token_feed_consumption(self, feed_id: int, consumed_at: float) -> None:
        self._conn.execute(
            "UPDATE token_feeds SET consumed_at = ? WHERE id = ? AND consumed_at IS NULL",
            (consumed_at, feed_id),
        )
        self._maybe_commit()

    def insert_token_feed_raw(self, rec: dict[str, Any]) -> None:
        self._conn.execute(
            """
            INSERT INTO token_feeds(day_key, amount, mood_bonus, note, source, consumed_at, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(rec.get("day_key") or ""),
                int(rec.get("amount") or 0),
                float(rec.get("mood_bonus") or 0.0),
                str(rec.get("note") or ""),
                str(rec.get("source") or "import"),
                float(rec["consumed_at"]) if rec.get("consumed_at") is not None else None,
                float(rec["created_at"]),
            ),
        )
        self._maybe_commit()
