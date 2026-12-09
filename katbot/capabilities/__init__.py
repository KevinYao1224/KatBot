"""源码级轻量扩展能力（Capability）基类与示例扩展。"""

from .base import Capability
from .fun_dice import FunDiceCapability
from .self_overview import SelfOverviewCapability

__all__ = ["Capability", "FunDiceCapability", "SelfOverviewCapability"]
