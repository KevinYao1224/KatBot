"""KatBot 统一状态模块（katbot.state）。

集中管理机器人的 6 大核心状态域：
1. 短期记忆截断（ShortTermStateManager: HandoffState）
2. 上一次唤醒行为（ShortTermStateManager: LastWakeRecord）
3. 计划干的事情（PlanStateManager）
4. 长期记忆库（LongTermMemoryState）
5. 人物相关印象与个体交流/@意愿（PeopleStateManager）
6. 社交电量与节律等拟人身心状态（PsycheStateManager）

外部模块（调度器、WakeContextBuilder、AgentSessionRunner、工具层与 App）统一通过 `BotState` 访问。
"""

from .long_term import LongTermMemoryState, MemoryManager, RecallHit, RecallResult
from .manager import BotState, SessionBudget, WakeStateSnapshot
from .people import AtGateEvaluation, PeopleStateManager, UserProfileManager
from .plans import PlanStateManager
from .psyche import (
    HomeostasisMonitor,
    HomeostasisSnapshot,
    PsycheSnapshot,
    PsycheStateManager,
    RhythmEngine,
    RhythmState,
)
from .short_term import ShortTermStateManager
from .tools import register_state_tools

__all__ = [
    "AtGateEvaluation",
    "BotState",
    "HomeostasisMonitor",
    "HomeostasisSnapshot",
    "LongTermMemoryState",
    "MemoryManager",
    "PeopleStateManager",
    "PlanStateManager",
    "PsycheSnapshot",
    "PsycheStateManager",
    "RhythmEngine",
    "RhythmState",
    "SessionBudget",
    "ShortTermStateManager",
    "UserProfileManager",
    "WakeStateSnapshot",
    "register_state_tools",
]
