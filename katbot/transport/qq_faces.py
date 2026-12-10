"""QQ 系统小黄脸（face）、商城大表情（mface）与贴表情（emoji_like）零成本映射表。

纯静态字典，零外部依赖、零网络、零 Token 成本，覆盖 QQ/NTQQ/OneBot v11/LuckyLilliaBot 常见表情 ID。
"""

from __future__ import annotations

import re
from typing import Any

# QQ / NTQQ 常见系统小黄脸 ID -> 简短自然中文名
QQ_FACE_NAMES: dict[int, str] = {
    0: "惊讶",
    1: "撇嘴",
    2: "色",
    3: "发呆",
    4: "得意",
    5: "流泪",
    6: "害羞",
    7: "闭嘴",
    8: "睡",
    9: "大哭",
    10: "尴尬",
    11: "发怒",
    12: "调皮",
    13: "呲牙",
    14: "微笑",
    15: "难过",
    16: "酷",
    18: "抓狂",
    19: "吐",
    20: "偷笑",
    21: "可爱",
    22: "白眼",
    23: "傲慢",
    24: "饥饿",
    25: "困",
    26: "惊恐",
    27: "流汗",
    28: "憨笑",
    29: "悠闲",
    30: "奋斗",
    31: "咒骂",
    32: "疑问",
    33: "嘘",
    34: "晕",
    35: "折磨",
    36: "衰",
    37: "骷髅",
    38: "敲打",
    39: "再见",
    41: "发抖",
    42: "爱情",
    43: "跳跳",
    46: "猪头",
    49: "拥抱",
    53: "蛋糕",
    54: "闪电",
    55: "炸弹",
    56: "刀",
    57: "足球",
    59: "便便",
    60: "咖啡",
    61: "饭",
    63: "玫瑰",
    64: "凋谢",
    66: "爱心",
    67: "心碎",
    69: "礼物",
    74: "太阳",
    75: "月亮",
    76: "赞",
    77: "踩",
    78: "握手",
    79: "胜利",
    85: "飞吻",
    86: "怄火",
    89: "西瓜",
    96: "冷汗",
    97: "擦汗",
    98: "抠鼻",
    99: "鼓掌",
    100: "糗大了",
    101: "坏笑",
    102: "左哼哼",
    103: "右哼哼",
    104: "哈欠",
    105: "鄙视",
    106: "委屈",
    107: "快哭了",
    108: "阴险",
    109: "亲亲",
    110: "吓",
    111: "可怜",
    112: "菜刀",
    113: "啤酒",
    114: "篮球",
    115: "乒乓",
    116: "示爱",
    117: "瓢虫",
    118: "抱拳",
    119: "勾引",
    120: "拳头",
    121: "差劲",
    122: "爱你",
    123: "NO",
    124: "OK",
    125: "转圈",
    126: "磕头",
    127: "回头",
    128: "跳绳",
    129: "挥手",
    130: "激动",
    131: "街舞",
    132: "献吻",
    133: "左太极",
    134: "右太极",
    136: "双喜",
    137: "鞭炮",
    138: "灯笼",
    140: "K歌",
    144: "喝彩",
    145: "祈祷",
    146: "爆筋",
    147: "棒棒糖",
    148: "喝奶",
    151: "飞机",
    158: "钞票",
    168: "药",
    169: "手枪",
    171: "茶",
    172: "眨眼睛",
    173: "泪奔",
    174: "无奈",
    175: "卖萌",
    176: "小纠结",
    177: "喷血",
    178: "斜眼笑",
    179: "doge",
    180: "惊喜",
    181: "骚扰",
    182: "笑哭",
    183: "我最美",
    185: "羊驼",
    187: "幽灵",
    188: "蛋",
    190: "菊花",
    192: "红包",
    193: "大笑",
    194: "不开心",
    197: "冷漠",
    198: "呃",
    199: "好棒",
    200: "拜托",
    201: "点赞",
    202: "无聊",
    203: "托脸",
    204: "吃",
    205: "送花",
    206: "害怕",
    207: "花痴",
    208: "小样儿",
    210: "飙泪",
    211: "我不看",
    212: "托腮",
    214: "啵啵",
    215: "糊脸",
    216: "拍头",
    217: "扯一扯",
    218: "舔一舔",
    219: "蹭一蹭",
    220: "拽炸天",
    221: "顶呱呱",
    222: "抱抱",
    223: "暴击",
    224: "开枪",
    225: "撩一撩",
    226: "拍桌",
    227: "拍手",
    228: "恭喜",
    229: "干杯",
    230: "嘲讽",
    231: "哼",
    232: "佛系",
    233: "掐一掐",
    234: "惊呆",
    235: "颤抖",
    236: "啃头",
    237: "偷看",
    238: "扇脸",
    239: "原谅",
    240: "喷脸",
    241: "生日快乐",
    242: "头撞击",
    243: "甩头",
    244: "扔狗",
    245: "加油必胜",
    246: "加油抱抱",
    247: "口罩护体",
    260: "搬砖中",
    261: "忙到飞起",
    262: "脑阔疼",
    263: "沧桑",
    264: "捂脸",
    265: "辣眼睛",
    266: "哦哟",
    267: "头秃",
    268: "问号脸",
    269: "暗中观察",
    270: "emm",
    271: "吃瓜",
    272: "呵呵哒",
    273: "我酸了",
    274: "太南了",
    276: "辣椒酱",
    277: "汪汪",
    278: "汗",
    279: "打脸",
    280: "击掌",
    281: "无眼笑",
    282: "敬礼",
    283: "狂笑",
    284: "面无表情",
    285: "摸鱼",
    286: "魔鬼笑",
    287: "哦",
    288: "请",
    289: "睁眼",
    290: "敲开心",
    291: "震惊",
    292: "让我康康",
    293: "摸锦鲤",
    294: "期待",
    295: "拿到红包",
    296: "真好",
    297: "拜谢",
    298: "元宝",
    299: "牛啊",
    300: "胖三斤",
    301: "好闪",
    302: "左拜年",
    303: "右拜年",
    304: "红包包",
    305: "右亲亲",
    306: "牛气冲天",
    307: "喵喵",
    308: "求红包",
    309: "谢红包",
    310: "新年烟花",
    311: "打call",
    312: "变形",
    313: "嗑到了",
    314: "仔细分析",
    315: "加油",
    316: "我没事",
    317: "菜汪",
    318: "崇拜",
    319: "比心",
    320: "庆祝",
    321: "老色痞",
    322: "拒绝",
    323: "嫌弃",
    324: "吃糖",
    325: "惊吓",
    326: "生气",
    332: "举牌",
    333: "烟花",
    334: "虎虎生威",
    336: "豹富",
    337: "花朵脸",
    338: "我想开了",
    339: "舔屏",
    341: "打招呼",
    342: "酸Q",
    343: "我方了",
    344: "大怨种",
    345: "红包多多",
    346: "你真棒棒",
    347: "大展宏兔",
    348: "草莓",
    349: "坚强",
    350: "贴贴",
    351: "敲敲",
    352: "咦",
    353: "拜托",
    354: "尊重",
    355: "耶",
    356: "666",
    357: "裂开",
    358: "送你一朵花",
    359: "干饭",
    360: "比耶",
    392: "龙年快乐",
    424: "续标识",
}


def _strip_brackets(text: str) -> str:
    s = (text or "").strip()
    if s.startswith("[") and s.endswith("]") and len(s) >= 2:
        s = s[1:-1].strip()
    if s.startswith("/") and len(s) >= 2:
        s = s[1:].strip()
    return s


def resolve_qq_face(face_id: Any, *, raw_text: str = "") -> str:
    """将 QQ face_id 渲染为人类可读标签，例如 `[表情:doge]`。"""
    cleaned_raw = _strip_brackets(raw_text)
    if cleaned_raw:
        return f"[表情:{cleaned_raw}]"
    try:
        fid = int(str(face_id).strip())
    except (TypeError, ValueError):
        return "[表情]"
    name = QQ_FACE_NAMES.get(fid)
    if name:
        return f"[表情:{name}]"
    return f"[表情#{fid}]"


def resolve_emoji_like(emoji_id: Any) -> str:
    """将 QQ 贴表情 ID（小黄脸 ID 或 Unicode 码点十进制）渲染为可读表情符号或名称。"""
    try:
        eid = int(str(emoji_id).strip())
    except (TypeError, ValueError):
        return str(emoji_id or "表情")
    if eid in QQ_FACE_NAMES:
        return f"[{QQ_FACE_NAMES[eid]}]"
    # OneBot / QQ 贴表情中 >= 1000 通常为 Unicode 码点（如 128077 -> 👍, 128514 -> 😂, 10084 -> ❤）
    if 0x2000 <= eid <= 0x10FFFF:
        try:
            return chr(eid)
        except ValueError:
            pass
    return f"[表情#{eid}]"


def format_mface_segment(data: dict[str, Any]) -> str:
    """格式化 QQ 商城大表情 / 超级表情段。"""
    summary = _strip_brackets(str(data.get("summary") or ""))
    if summary:
        return f"[大表情:{summary}]"
    return "[大表情]"


def format_image_segment(data: dict[str, Any]) -> str:
    """格式化图片 / 动画表情包段（0 成本读取 summary 与 sub_type）。"""
    summary = _strip_brackets(str(data.get("summary") or ""))
    sub_type = data.get("sub_type") if data.get("sub_type") is not None else data.get("subType")
    is_sticker = str(sub_type) == "1"
    if is_sticker:
        if summary and summary not in ("动画表情", "图片"):
            return f"[表情包:{summary}]"
        return "[动画表情]"
    if summary and summary != "图片":
        return f"[图片:{summary}]"
    return "[图片]"


# ----------------------------------------------------------------------
# 反向映射与出站小黄脸分段解析（0 Token 成本双向打通接收与发送/贴表情）
# ----------------------------------------------------------------------

def _build_face_name_to_id() -> dict[str, int]:
    mapping: dict[str, int] = {}
    # 较小 ID 常见经典表情优先，同名时保留较常用项
    for fid, name in QQ_FACE_NAMES.items():
        key = name.strip().lower()
        if key and key not in mapping:
            mapping[key] = fid
    # 补充口语高频同义词
    synonyms: dict[str, int] = {
        "狗头": 179,
        "旺柴": 277,
        "柴犬": 277,
        "破涕为笑": 182,
        "苦笑": 182,
        "问号": 268,
        "疑惑": 32,
        "思考": 314,
        "强": 76,
        "大拇指": 76,
        "心": 66,
        "红心": 66,
        "呲牙笑": 13,
        "龇牙": 13,
        "哭笑": 182,
        "流泪哭": 5,
        "尴尬笑": 10,
        "打call": 311,
        "酸q": 342,
        "no": 123,
        "ok": 124,
        "emm": 270,
        "emmm": 270,
    }
    for alias, fid in synonyms.items():
        mapping[alias.lower()] = fid
    return mapping


QQ_FACE_NAME_TO_ID: dict[str, int] = _build_face_name_to_id()

_OUTBOUND_FACE_TAG_RE = re.compile(
    r"\[(?:表情\s*[:：\-]\s*(?P<name>[^\[\]\n]{1,16})|表情#(?P<num>\d{1,4})|CQ:face,id=(?P<cq>\d{1,4}))\]",
    re.IGNORECASE,
)


def resolve_qq_face_id(name_or_id: str) -> int | None:
    """将小黄脸中文名、同义词、`[表情:xxx]` 或 `#182` 解析为整数 face_id；未知返回 None。"""
    s = (name_or_id or "").strip()
    if not s:
        return None
    if s.startswith("[") and s.endswith("]") and len(s) >= 2:
        s = s[1:-1].strip()
    for prefix in ("表情:", "表情：", "表情-", "表情#", "/"):
        if s.lower().startswith(prefix):
            s = s[len(prefix):].strip()
            break
    if s.startswith("#"):
        s = s[1:].strip()
    if s.isascii() and s.isdecimal():
        val = int(s)
        if val in QQ_FACE_NAMES:
            return val
        return None
    return QQ_FACE_NAME_TO_ID.get(s.lower())


def parse_text_with_qq_faces(text: str) -> list[dict[str, Any]]:
    """将出站文本中的 `[表情:笑哭]` / `[表情-doge]` / `[表情#182]` / `[CQ:face,id=182]` 拆分为 OneBot v11 消息段。

    无法识别的括号文本原样保留在 text 段中，绝不吞字。
    """
    if not text:
        return [{"type": "text", "data": {"text": ""}}]
    if "[" not in text:
        return [{"type": "text", "data": {"text": text}}]

    segments: list[dict[str, Any]] = []
    text_buf: list[str] = []
    pos = 0

    def _flush_text() -> None:
        if text_buf:
            combined = "".join(text_buf)
            text_buf.clear()
            if combined:
                segments.append({"type": "text", "data": {"text": combined}})

    for m in _OUTBOUND_FACE_TAG_RE.finditer(text):
        start, end = m.span()
        if start > pos:
            text_buf.append(text[pos:start])
        fid: int | None = None
        num_s = m.group("num") or m.group("cq")
        if num_s:
            cand = int(num_s)
            if 0 <= cand <= 600:
                fid = cand
        else:
            fid = resolve_qq_face_id(m.group("name") or "")

        if fid is not None:
            _flush_text()
            segments.append({"type": "face", "data": {"id": str(fid)}})
        else:
            text_buf.append(m.group(0))
        pos = end

    if pos < len(text):
        text_buf.append(text[pos:])
    _flush_text()

    return segments or [{"type": "text", "data": {"text": text}}]
