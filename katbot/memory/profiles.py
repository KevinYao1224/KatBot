"""向后兼容导出垫片：人物档案与个体 @ 门控已统一迁移至 `katbot.state.people`。"""

from ..state.people import AtGateEvaluation, PeopleStateManager, UserProfileManager

__all__ = ["AtGateEvaluation", "PeopleStateManager", "UserProfileManager"]
