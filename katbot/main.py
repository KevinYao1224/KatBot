"""KatBot 命令行启动入口：支持正常 OneBot WS 运行、本地 CLI 仿真与记忆管理子命令。"""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys

from .app import KatBotApp
from .cli_sim import run_cli_simulator
from .config import load_config
from .state.cli import feed_tokens_cli, run_config_cli, run_console_cli, run_memory_cli


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


async def _run_production(config_path: str | None) -> None:
    cfg = load_config(config_path)
    _setup_logging(cfg.log_level)

    trace_logger = logging.getLogger("katbot.trace")
    app = KatBotApp(cfg, on_trace=lambda _kind, text: trace_logger.info("%s", text))
    await app.start()

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            # Windows 事件循环不支持 add_signal_handler，改由 KeyboardInterrupt 捕获
            pass

    logging.getLogger("katbot").info("KatBot 运行中，按 Ctrl+C 优雅退出...")
    fatal_exit = False
    stop_waiter = asyncio.create_task(stop_event.wait(), name="katbot-stop-wait")
    fatal_waiter = asyncio.create_task(app.scheduler.fatal_event.wait(), name="katbot-fatal-wait")
    try:
        done, pending = await asyncio.wait(
            {stop_waiter, fatal_waiter},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for t in pending:
            t.cancel()
        if fatal_waiter in done and not stop_event.is_set():
            fatal_exit = True
            logging.getLogger("katbot").critical("检测到认知调度器意外停止，主进程将以非零码退出以便 systemd 重启。")
    except (KeyboardInterrupt, asyncio.CancelledError):
        stop_waiter.cancel()
        fatal_waiter.cancel()
    finally:
        await app.stop()
    if fatal_exit:
        raise SystemExit(1)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="KatBot - 节律与注意力驱动的拟人化 QQ 机器人运行时"
    )
    parser.add_argument("-c", "--config", default=None, help="TOML 配置文件路径（如 config.toml）")
    parser.add_argument("--sim", action="store_true", help="启动本地交互式 CLI 仿真器（默认离线 Mock）")
    parser.add_argument(
        "--real-llm",
        action="store_true",
        help="配合 --sim 使用：在 CLI 仿真器中调用配置文件里的真实 LLM API",
    )

    # 共享 -c 参数，方便写在子命令前或子命令后
    cfg_parent = argparse.ArgumentParser(add_help=False)
    cfg_parent.add_argument(
        "-c",
        "--config",
        dest="sub_config",
        default=argparse.SUPPRESS,
        help="TOML 配置文件路径（如 config.toml）",
    )

    subparsers = parser.add_subparsers(dest="command")
    mem_parser = subparsers.add_parser(
        "memory",
        parents=[cfg_parent],
        help="查看、导出、导入或清空 KatBot 记忆数据库",
    )
    mem_sub = mem_parser.add_subparsers(dest="mem_action")

    # memory list
    p_list = mem_sub.add_parser("list", parents=[cfg_parent], help="列出当前长期记忆条目与留存分")
    p_list.add_argument(
        "--status",
        default="active",
        choices=["active", "archived", "invalidated", "all"],
        help="按状态筛选（默认 active）",
    )
    p_list.add_argument("-q", "--query", default="", help="可选关键词检索")
    p_list.add_argument("-n", "--limit", type=int, default=30, help="最多显示条数（默认 30）")

    # memory export
    p_export = mem_sub.add_parser("export", parents=[cfg_parent], help="导出记忆与状态快照（v3 JSON 或 Markdown，不含原始消息）")
    p_export.add_argument("-o", "--output", required=True, help="导出文件路径（如 backup.json 或 backup.md）")
    p_export.add_argument(
        "-f",
        "--format",
        default="",
        choices=["", "json", "md"],
        help="导出格式（留空时根据后缀自动判断 json/md）",
    )
    p_export.add_argument(
        "--include-inactive",
        action="store_true",
        help="是否包含已归档/已失效记忆与历史计划",
    )
    p_export.add_argument(
        "--no-usage",
        action="store_true",
        help="不导出 Token 用量账本（默认导出全部账目）",
    )

    # memory import
    p_import = mem_sub.add_parser("import", parents=[cfg_parent], help="导入 JSON 状态包（v1/v2 仅支持增量导入）")
    p_import.add_argument("input", help="JSON 备份文件路径")
    p_import.add_argument("--replace", action="store_true", help="按 v3 状态包声明的范围覆盖；保留本月已有用量")
    p_import.add_argument("--reembed", action="store_true", help="导入时调用当前配置的 Embedding API 重新计算向量")
    p_import.add_argument("--no-plans", action="store_true", help="不导入计划栈")
    p_import.add_argument("--no-handoff", action="store_true", help="不覆盖短期交接与上次唤醒")
    p_import.add_argument("--no-psyche", action="store_true", help="不导入心情与四池 ODE 精力状态")
    p_import.add_argument("--no-roi", action="store_true", help="不导入 ROI 统计")
    p_import.add_argument("--no-feeds", action="store_true", help="不导入投喂记录")
    usage = p_import.add_mutually_exclusive_group()
    usage.add_argument("--include-usage", action="store_true", default=None, help="导入包内用量（覆盖时默认启用）")
    usage.add_argument("--no-usage", dest="include_usage", action="store_false", help="不导入或替换用量")

    # memory profiles
    p_prof = mem_sub.add_parser("profiles", parents=[cfg_parent], help="查看群成员个人印象档案、好感与实时@响应概率")
    p_prof.add_argument("-n", "--limit", type=int, default=30, help="最多显示人数（默认 30）")

    # memory consolidate
    p_cons = mem_sub.add_parser("consolidate", parents=[cfg_parent], help="手动立即执行一次夜晚级全局记忆整理（带人格+中期池+新旧记忆查重）")
    force = p_cons.add_mutually_exclusive_group()
    force.add_argument("--force", dest="no_force", action="store_false", default=False, help="立即执行，忽略每日冷却限制（默认）")
    force.add_argument("--no-force", action="store_true", help="遵守每日冷却限制")

    # memory plans（手动查看/编辑中期记忆板，支持热执行）
    p_plans = mem_sub.add_parser("plans", parents=[cfg_parent], help="手动查看/新增/编辑/续命/转长期/删除中期记忆板条目（支持热执行）")
    plans_sub = p_plans.add_subparsers(dest="plan_action")

    plans_sub.add_parser("list", parents=[cfg_parent], help="列出当前活跃中期记忆板")

    pl_add = plans_sub.add_parser("add", parents=[cfg_parent], help="手动新增一条中期记忆")
    pl_add.add_argument("content", help="中期记忆正文")
    pl_add.add_argument("-p", "--priority", default="mid", choices=["low", "mid", "high"], help="优先级档位")
    pl_add.add_argument("--people", default="", help="关联人物称呼或 QQ 号（逗号分隔）")
    pl_add.add_argument("--chat-id", default="", help="可选关联会话 ID")
    pl_add.add_argument("--delay-minutes", type=float, default=None, help="可选定时提醒（分钟后）")

    pl_edit = plans_sub.add_parser("edit", parents=[cfg_parent], help="手动编辑单条中期记忆")
    pl_edit.add_argument("id", type=int, help="中期记忆条目 ID")
    pl_edit.add_argument("--content", default=None, help="新的正文内容")
    pl_edit.add_argument("-p", "--priority", default=None, choices=["low", "mid", "high"], help="新的优先级档位")
    pl_edit.add_argument("--people", default=None, help="新的关联人物（逗号分隔，空串清空）")
    pl_edit.add_argument("--delay-minutes", type=float, default=None, help="重新设置定时提醒（分钟后）")
    pl_edit.add_argument("--clear-due", action="store_true", help="清除定时提醒")
    pl_edit.add_argument("--reset-decay", action="store_true", help="重置衰减计时并清零闲置轮数")

    pl_ping = plans_sub.add_parser("ping", parents=[cfg_parent], help="为单条中期记忆轻续命")
    pl_ping.add_argument("id", type=int, help="中期记忆条目 ID")

    pl_prom = plans_sub.add_parser("promote", parents=[cfg_parent], help="将单条中期记忆沉淀为长期记忆并移出中期板")
    pl_prom.add_argument("id", type=int, help="中期记忆条目 ID")
    pl_prom.add_argument("--category", default="episode", choices=["fact", "preference", "episode", "meme", "relation"], help="长期记忆分类")

    pl_drop = plans_sub.add_parser("drop", parents=[cfg_parent], help="移除单条中期记忆")
    pl_drop.add_argument("id", type=int, help="中期记忆条目 ID")
    pl_drop.add_argument("--hard", action="store_true", help="硬删数据库行（默认标为 done）")

    pl_clear = plans_sub.add_parser("clear", parents=[cfg_parent], help="清空当前活跃中期记忆板")
    pl_clear.add_argument("--all", dest="clear_all", action="store_true", help="连同历史记录一起清空")

    # memory clear
    p_clear = mem_sub.add_parser("clear", parents=[cfg_parent], help="按范围清空记忆数据（建议先停服，需加 --yes）")
    p_clear.add_argument(
        "--scope",
        default="memory_all",
        choices=["ltm", "profiles", "handoff", "plans", "memory_all", "all"],
        help="ltm=仅长期记忆, profiles=仅人物档案, handoff=仅短期交接, plans=仅计划, memory_all=全部记忆与档案(保留消息流), all=全量重置",
    )
    p_clear.add_argument("--yes", action="store_true", help="确认执行清空（不加仅预览统计）")

    # state 与 memory 共享导入导出入口
    state_parser = subparsers.add_parser(
        "state",
        parents=[cfg_parent],
        help="导出 / 导入指定范围的记忆与状态（不含原始消息、会话游标与缓存）",
    )
    state_sub = state_parser.add_subparsers(dest="mem_action")
    s_export = state_sub.add_parser("export", parents=[cfg_parent], help="导出记忆、档案、心情、精力、ROI、计划和账本")
    s_export.add_argument("-o", "--output", required=True, help="导出文件路径（如 katbot_state.json 或 report.md）")
    s_export.add_argument("-f", "--format", default="", choices=["", "json", "md"], help="导出格式（默认按后缀）")
    s_export.add_argument("--include-inactive", action="store_true", help="包含归档/失效记忆与历史计划")
    s_export.add_argument("--no-usage", action="store_true", help="不导出 Token 用量账本（默认导出全部账目）")

    s_import = state_sub.add_parser("import", parents=[cfg_parent], help="增量导入状态包，或按 v3 包的范围覆盖还原")
    s_import.add_argument("input", help="JSON 状态备份文件路径")
    s_import.add_argument("--replace", action="store_true", help="按 v3 状态包声明的范围覆盖；保留本月已有用量")
    s_import.add_argument("--reembed", action="store_true", help="导入时重算向量")
    s_import.add_argument("--no-plans", action="store_true", help="不导入计划栈")
    s_import.add_argument("--no-handoff", action="store_true", help="不覆盖短期交接")
    s_import.add_argument("--no-psyche", action="store_true", help="不导入心情与四池 ODE 状态")
    s_import.add_argument("--no-roi", action="store_true", help="不导入 ROI 统计")
    s_import.add_argument("--no-feeds", action="store_true", help="不导入投喂记录")
    usage = s_import.add_mutually_exclusive_group()
    usage.add_argument("--include-usage", action="store_true", default=None, help="导入包内用量（覆盖时默认启用）")
    usage.add_argument("--no-usage", dest="include_usage", action="store_false", help="不导入或替换用量")

    # config 子命令：配置包管理（list / apply / export / import，与 WebUI 配置台同源，严格零密钥）
    cfg_cmd = subparsers.add_parser(
        "config",
        parents=[cfg_parent],
        help="脱敏配置包管理（list / apply / export / import，不含密钥，可分享与热切换）",
    )
    cfg_sub = cfg_cmd.add_subparsers(dest="cfg_action")
    cfg_sub.add_parser("list", parents=[cfg_parent], help="列出 configs/ 下的所有配置包与当前激活状态")

    c_apply = cfg_sub.add_parser("apply", parents=[cfg_parent], help="激活指定配置包并持久化至 runtime_config.toml")
    c_apply.add_argument("pack", help="配置包名称（存于 configs/<名称>/pack.toml）")

    c_export = cfg_sub.add_parser("export", parents=[cfg_parent], help="导出当前配置或指定配置包（.toml 或 .json，零密钥）")
    c_export.add_argument("-o", "--output", required=True, help="导出路径（如 my_pack.toml 或 my_pack.json）")
    c_export.add_argument("-f", "--format", default="", choices=["", "toml", "json"], help="导出格式")
    c_export.add_argument("--pack", default="", help="可选：导出指定配置包名（留空则导出当前生效配置）")
    c_export.add_argument("--name", default="", help="可选：写入 meta.name")
    c_export.add_argument("--desc", default="", help="可选：写入 meta.description")

    c_import = cfg_sub.add_parser("import", parents=[cfg_parent], help="导入 .toml 或 .json 配置包（可存入包库并应用）")
    c_import.add_argument("input", help="配置包文件路径")
    c_import.add_argument("-f", "--format", default="", choices=["", "toml", "json"], help="输入格式")
    c_import.add_argument("--save-pack", default="", help="可选：存入 configs/<名称>/pack.toml")
    c_import.add_argument("--apply", action="store_true", help="立即写入 runtime_config.toml 生效（未指定 --save-pack 时默认开启）")

    # feed 子命令：开发者向 Bot 投喂等效 Token（走统一 DeveloperConsoleManager 通道）
    feed_parser = subparsers.add_parser(
        "feed",
        parents=[cfg_parent],
        help="开发者投喂等效 Token（热生效无需重启，提高今日额度并通知 Bot 下次醒来感知）",
    )
    feed_parser.add_argument("amount", type=int, help="要投喂的等效 Token 数量（例如 50000）")
    feed_parser.add_argument("-m", "--note", default="", help="可选附言（如“今天表现不错，加个鸡腿”）")
    feed_parser.add_argument("--silent", action="store_true", help="静默投喂，不向 AI 下次唤醒注入提示")

    # console 子命令：统一开发者调试台干预（发 Console Message / 调心情 / 调精力 / 查审计日志）
    con_parser = subparsers.add_parser(
        "console",
        parents=[cfg_parent],
        help="开发者调试台热干预（发送 Console Message、手动调整心情/精力额度、查看干预日志）",
    )
    con_sub = con_parser.add_subparsers(dest="console_action")

    con_msg = con_sub.add_parser("msg", parents=[cfg_parent], help="向 Bot 下次唤醒注入一条 Console Message")
    con_msg.add_argument("message", help="要发送给 AI 的控制台消息内容")

    con_mood = con_sub.add_parser("mood", parents=[cfg_parent], help="手动调整连续心情条")
    con_mood.add_argument("--score", type=float, default=None, help="直接设为指定心情分 (0-100)")
    con_mood.add_argument("--delta", type=float, default=None, help="相对增减心情分 (如 +15 / -20)")
    con_mood.add_argument("--notify", action="store_true", help="同时向 AI 下次唤醒注入提示")
    con_mood.add_argument("-m", "--message", default="", help="可选自定义 Console Message（填写即自动通知 AI）")

    con_energy = con_sub.add_parser("energy", parents=[cfg_parent], help="手动调整社交电量、5h/月配额偏置或重置单耗自校准")
    con_energy.add_argument("--mode", default="percent", choices=["percent", "set", "delta"], help="数值模式（默认 percent）")
    con_energy.add_argument("--battery", type=float, default=None, help="社交电量 (0-100)")
    con_energy.add_argument("--window-5h", dest="window_5h", type=float, default=None, help="5h 弹性窗口数值")
    con_energy.add_argument("--hour", type=float, default=None, help="兼容别名：同 --battery")
    con_energy.add_argument("--day", type=float, default=None, help="兼容别名：同 --window-5h")
    con_energy.add_argument("--week", type=float, default=None, help="兼容占位参数")
    con_energy.add_argument("--month", type=float, default=None, help="月度余额偏置数值")
    con_energy.add_argument("--refill", action="store_true", help="一键满血回充至 100%% 并解除充能锁")
    con_energy.add_argument("--clear-chatter", action="store_true", help="清空 15 分钟防刷屏刹车")
    con_energy.add_argument("--reset-calibration", action="store_true", help="重置在线单耗自校准器")
    con_energy.add_argument("--notify", action="store_true", help="同时向 AI 下次唤醒注入提示")
    con_energy.add_argument("-m", "--message", default="", help="可选自定义 Console Message")

    con_log = con_sub.add_parser("log", parents=[cfg_parent], help="查看最近调试台干预与 Console Message 日志")
    con_log.add_argument("-n", "--limit", type=int, default=20, help="最多显示条数（默认 20）")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    config_path = getattr(args, "sub_config", None) or args.config

    if args.command == "feed":
        cfg = load_config(config_path)
        try:
            res = feed_tokens_cli(
                cfg,
                args.amount,
                note=args.note,
                source="cli",
                notify_ai=not getattr(args, "silent", False),
            )
        except ValueError as exc:
            print(f"投喂失败: {exc}")
            sys.exit(1)
        f = res["feed"]
        e = res["energy"]
        m = res["mood"]
        cost_info = res.get("cost")
        budget_cost = res.get("daily_budget_cost")
        cost_part = (
            f"（约合 {cost_info['est_formatted']}，上限 {cost_info['max_formatted']}）"
            if cost_info
            else ""
        )
        budget_cost_part = (
            f"，约合 {budget_cost['est_formatted']}（上限 {budget_cost['max_formatted']}）"
            if budget_cost
            else ""
        )
        print(
            f"投喂成功！+{f['amount']:,} 等效 Token{cost_part} (附言: {f['note'] or '无'})\n"
            f"- 今日总限额: {e['daily_effective_budget']:,}{budget_cost_part}（今日已投喂 {e['fed_today']:,}，当前剩余 {e['remaining_today']:,.0f}）\n"
            f"- 当前综合精力: {e['energy_pct']}% | 当前心情: {m['score']}/100 ({m['label']}, +{f['mood_bonus']})\n"
            f"- 已写入数据库，Bot 下次醒来时会看到本次投喂通知（无需重启服务）。"
        )
        return

    if args.command in ("memory", "state"):
        cfg = load_config(config_path)
        code = run_memory_cli(cfg, args)
        if code != 0:
            sys.exit(code)
        return

    if args.command == "config":
        cfg = load_config(config_path)
        code = run_config_cli(cfg, args)
        if code != 0:
            sys.exit(code)
        return

    if args.command == "console":
        cfg = load_config(config_path)
        code = run_console_cli(cfg, args)
        if code != 0:
            sys.exit(code)
        return

    if args.sim:
        asyncio.run(run_cli_simulator(config_path=config_path, use_real_llm=args.real_llm))
    else:
        try:
            asyncio.run(_run_production(config_path))
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
