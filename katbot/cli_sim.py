"""KatBot 本地交互式 CLI 仿真器。

用途：无需连真实 QQ 群，零风控在本地终端模拟：
- 多群/私聊消息入池、高频刷屏、@Bot 立即唤醒；
- 实时打印机器人内心 CoT、Tool 调用、视野裁剪与发出的真实短句；
- 检查未读红点池、交接备忘 + 最后 5-10 句原文尾巴、长期记忆与节律状态。
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from .app import KatBotApp
from .config import load_config
from .llm.mock_llm import MockLLMClient
from .store.models import WakeReason
from .transport.mock import MockTransport


def _print_help() -> None:
    print(
        "\n=== KatBot CLI 仿真器指令 ===\n"
        "  直接输入文本                向当前模拟会话发送一条普通消息（不立刻唤醒，进入蓄水池）\n"
        "  @文本                       向当前会话发送一条 @Kat 的消息（立即唤醒）\n"
        "  /use <chat_id> <名称>       切换模拟会话（如 /use group:1001 摸鱼群 或 /use private:2001 小明）\n"
        "  /as <uid> <昵称>            切换当前模拟发言人（如 /as 3002 老王）\n"
        "  /flood <条数>               向当前群瞬间灌入 N 条测试刷屏消息（验证最新 8 条 + 速览机制）\n"
        "  /wake                       手动触发一次心跳唤醒\n"
        "  /status                     查看节律状态、未读红点栏与待办计划\n"
        "  /handoff                    查看最新交接备忘与附带的最后 5-10 句原文尾巴\n"
        "  /mem [关键词]               查看或检索长期记忆\n"
        "  /help                       显示本帮助\n"
        "  /quit                       退出仿真器\n"
    )


async def run_cli_simulator(
    *, config_path: str | None = None, use_real_llm: bool = False
) -> None:
    cfg = load_config(config_path)
    cfg.data_dir = Path("data/sim")
    cfg.transport.mode = "mock"
    cfg.transport.send_interval_min_sec = 0.0
    cfg.transport.send_interval_max_sec = 0.0
    if not use_real_llm:
        cfg.llm.provider = "mock"

    def _on_trace(kind: str, text: str) -> None:
        print(f"  {text}")

    def _on_outbound(text: str) -> None:
        print(f"\n>>> {text}\n")

    transport = MockTransport(on_outbound=_on_outbound)
    llm = None if use_real_llm else MockLLMClient()

    app = KatBotApp(cfg, transport=transport, llm=llm, on_trace=_on_trace)
    await app.transport.start()
    # 仿真器默认开启调度器（让 @ 或特殊私聊能够自动异步触发），同时支持 /wake 手动步进
    await app.scheduler.start()

    cur_chat_id = "group:1001"
    cur_chat_name = "摸鱼测试群"
    cur_uid = "2001"
    cur_uname = "阿明"

    print(
        f"KatBot CLI 仿真器已启动（LLM={'真实 API' if use_real_llm else '离线 Mock'}，"
        f"数据库={cfg.db_path}）"
    )
    print(f"当前模拟会话: {cur_chat_name} ({cur_chat_id}) | 发言人: {cur_uname} ({cur_uid})")
    _print_help()

    loop = asyncio.get_running_loop()
    try:
        while True:
            try:
                line = await loop.run_in_executor(None, input, f"[{cur_chat_name}/{cur_uname}]> ")
            except (EOFError, KeyboardInterrupt):
                break

            text = line.strip()
            if not text:
                continue
            if text in ("/quit", "/exit"):
                break
            if text == "/help":
                _print_help()
                continue

            if text.startswith("/use "):
                parts = text.split(maxsplit=2)
                if len(parts) >= 2:
                    cur_chat_id = parts[1]
                    cur_chat_name = parts[2] if len(parts) >= 3 else cur_chat_id
                    print(f"已切换到模拟会话: {cur_chat_name} ({cur_chat_id})")
                continue

            if text.startswith("/as "):
                parts = text.split(maxsplit=2)
                if len(parts) >= 2:
                    cur_uid = parts[1]
                    cur_uname = parts[2] if len(parts) >= 3 else f"群友{cur_uid}"
                    print(f"已切换发言人: {cur_uname} ({cur_uid})")
                continue

            if text.startswith("/flood"):
                parts = text.split()
                n = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 25
                for i in range(1, n + 1):
                    await transport.inject_message(
                        chat_id=cur_chat_id,
                        chat_name=cur_chat_name,
                        sender_id=f"300{i % 4}",
                        sender_name=f"群友{i % 4}",
                        content=f"刷屏闲聊测试第 {i} 条，今天晚饭吃啥好呢",
                    )
                print(f"已向 {cur_chat_name} 灌入 {n} 条未读消息（输入 /wake 观察机器人如何只看最新几条与速览）")
                continue

            if text == "/wake":
                await app.trigger_manual_wake(
                    reason=WakeReason.HEARTBEAT, summary="CLI 手动心跳唤醒"
                )
                continue

            if text == "/status":
                unreads = app.db.get_unread_summaries()
                plans = app.state.plans.list_pending()
                psyche = app.state.evaluate_psyche()
                lw = app.state.short_term.load_last_wake()
                print(f"身心状态: {psyche.combined_label} | Session活跃={app.scheduler.is_session_active}")
                if lw is not None:
                    print(
                        f"上次唤醒: reason={lw.wake_reason}, steps={lw.steps}, "
                        f"sent={lw.messages_sent}, close={lw.close_reason}"
                    )
                print("未读红点:", [(u.chat_name, u.chat_id, u.unread_count, u.has_at_bot) for u in unreads])
                print("待办计划:", [(p.id, p.content) for p in plans])
                continue

            if text == "/handoff":
                h = app.state.short_term.load_handoff()
                print(f"交接备忘 ({h.mood}): {h.short_term_memo or '(空)'}")
                print(f"最后聚焦: {h.last_focus_chat_name} ({h.last_focus_chat_id})")
                for item in h.verbatim_tail:
                    print(f"  [{item.get('sender')}]: {item.get('content')}")
                continue

            if text.startswith("/mem"):
                q = text[4:].strip()
                if q:
                    items = await app.state.long_term.recall(q)
                else:
                    items = app.state.long_term.list_active(limit=15)
                print(app.state.long_term.format_memories_as_impressions(items))
                continue

            is_at = text.startswith("@")
            content = text[1:].strip() if is_at else text
            await transport.inject_message(
                chat_id=cur_chat_id,
                chat_name=cur_chat_name,
                sender_id=cur_uid,
                sender_name=cur_uname,
                content=content,
                is_at_bot=is_at,
            )
            if is_at:
                # 稍微让出事件循环，让异步唤醒打印出来
                await asyncio.sleep(0.1)
    finally:
        await app.stop()
        print("KatBot CLI 仿真器已退出。")
