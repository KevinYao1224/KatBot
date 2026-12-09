"""KatBot 统一状态模块（katbot.state）。

集中管理机器人的全部内部状态域：
1. 短期记忆截断（ShortTermStateManager: HandoffState）
2. 上一次唤醒行为（ShortTermStateManager: LastWakeRecord）
3. 计划干的事情（PlanStateManager）
4. 长期记忆库（LongTermMemoryState）
5. 人物相关印象与个体交流/@意愿（PeopleStateManager）
6. 拟人身心状态：生物节律 + Token 双池精力 + 极简防刷屏 + 心情条 + 投喂（PsycheStateManager）
7. 预期消耗与心情收益性价比系统（ROIStateManager）
"""

from .console import DeveloperConsoleManager
from .long_term import LongTermMemoryState, MemoryManager, RecallHit, RecallResult
from .manager import BotState, SessionBudget, WakeStateSnapshot
from .people import AtGateEvaluation, PeopleStateManager, UserProfileManager
from .plans import PlanStateManager
from .proactive import ProactiveCandidate, ProactiveEvaluation, ProactiveTopicManager
from .psyche import (
    VIBE_MOOD_DELTAS,
    EnergyAdaptiveSnapshot,
    EnergyPaceController,
    EnergySnapshot,
    HomeostasisMonitor,
    HomeostasisSnapshot,
    MoodSnapshot,
    MoodTracker,
    PsycheSnapshot,
    PsycheStateManager,
    RhythmEngine,
    RhythmState,
    TokenEnergyEngine,
)
from .roi import ROIEvaluation, ROIStateManager
from .short_term import ShortTermStateManager
from .tools import register_state_tools

__all__ = [
    "AtGateEvaluation",
    "BotState",
    "DeveloperConsoleManager",
    "EnergyAdaptiveSnapshot",
    "EnergyPaceController",
    "EnergySnapshot",
    "HomeostasisMonitor",
    "HomeostasisSnapshot",
    "LongTermMemoryState",
    "MemoryManager",
    "MoodSnapshot",
    "MoodTracker",
    "PeopleStateManager",
    "PlanStateManager",
    "ProactiveCandidate",
    "ProactiveEvaluation",
    "ProactiveTopicManager",
    "PsycheSnapshot",
    "PsycheStateManager",
    "ROIEvaluation",
    "ROIStateManager",
    "RecallHit",
    "RecallResult",
    "RhythmEngine",
    "RhythmState",
    "SessionBudget",
    "ShortTermStateManager",
    "TokenEnergyEngine",
    "UserProfileManager",
    "VIBE_MOOD_DELTAS",
    "WakeStateSnapshot",
    "register_state_tools",
]
