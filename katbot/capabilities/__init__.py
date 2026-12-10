"""源码级轻量扩展能力（Capability）基类与示例扩展。"""

from .base import Capability
from .fun_dice import FunDiceCapability

__all__ = ["Capability", "FunDiceCapability"]
