"""通用时间格式化与中文相对时间表达式解析工具（零外部依赖）。"""

from __future__ import annotations

import datetime
import re
import time


def format_relative_time(ts: float, now: float | None = None) -> str:
    """将 Unix 时间戳转为符合人类直觉的中文相对时间表达。"""
    current = now if now is not None else time.time()
    diff = max(0.0, current - ts)
    if diff < 45:
        return "刚刚"
    if diff < 3600:
        return f"{int(diff // 60)}分钟前"
    if diff < 86400:
        return f"{int(diff // 3600)}小时前"
    days = int(diff // 86400)
    if days == 1:
        return "昨天"
    if days < 7:
        return f"{days}天前"
    if days < 30:
        return f"{days // 7}周前"
    return f"{days // 30}个月前"


def format_clock_time(ts: float) -> str:
    """格式化为 HH:MM（供单条消息旁白使用）。"""
    return datetime.datetime.fromtimestamp(ts).strftime("%H:%M")


def parse_relative_time_anchor(expr: str, now: float | None = None) -> float | None:
    """解析自然中文相对时间锚点，返回近似 Unix 时间戳。

    支持示例：
    - "半小时前"、"30分钟前"、"2小时前"、"3天前"
    - "昨晚"、"昨天晚上"、"昨天下午"、"昨天上午"、"昨天"、"前天"
    - "今天上午"、"今天中午"、"今天下午"
    """
    current = now if now is not None else time.time()
    text = (expr or "").strip().lower()
    if not text:
        return None

    if "半小时" in text or "半个小时" in text:
        return current - 1800

    m_min = re.search(r"(\d+)\s*(?:分钟|分|min)", text)
    if m_min:
        return current - int(m_min.group(1)) * 60

    m_hr = re.search(r"(\d+)\s*(?:小时|钟头|h|hr)", text)
    if m_hr:
        return current - int(m_hr.group(1)) * 3600

    m_day = re.search(r"(\d+)\s*(?:天|日|d)", text)
    if m_day:
        return current - int(m_day.group(1)) * 86400

    m_week = re.search(r"(\d+)\s*(?:周|星期|礼拜)", text)
    if m_week:
        return current - int(m_week.group(1)) * 7 * 86400

    dt_now = datetime.datetime.fromtimestamp(current)

    def _day_at(days_ago: int, hour: int) -> float:
        target = (dt_now - datetime.timedelta(days=days_ago)).replace(
            hour=hour, minute=0, second=0, microsecond=0
        )
        return target.timestamp()

    if "前天" in text:
        return _day_at(2, 15)
    if "昨晚" in text or "昨天晚上" in text:
        return _day_at(1, 21)
    if "昨天下午" in text:
        return _day_at(1, 15)
    if "昨天上午" in text or "昨天早上" in text:
        return _day_at(1, 10)
    if "昨天" in text:
        return _day_at(1, 15)
    if "今天上午" in text or "今天早上" in text:
        return _day_at(0, 10)
    if "今天中午" in text:
        return _day_at(0, 12)
    if "今天下午" in text:
        return _day_at(0, 15)
    if "上周" in text or "上星期" in text:
        return current - 7 * 86400
    if "上个月" in text or "上月" in text:
        return current - 30 * 86400

    return None
