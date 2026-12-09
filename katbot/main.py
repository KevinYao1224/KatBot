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
from .memory.cli import run_memory_cli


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
    try:
        await stop_event.wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await app.stop()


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
        default=None,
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
    p_export = mem_sub.add_parser("export", parents=[cfg_parent], help="导出记忆与交接状态（支持热导出，无需停服）")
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

    # memory import
    p_import = mem_sub.add_parser("import", parents=[cfg_parent], help="从 JSON 备份导入记忆（支持保留或重算向量）")
    p_import.add_argument("input", help="JSON 备份文件路径")
    p_import.add_argument("--replace", action="store_true", help="先清空现有记忆再导入（建议先停服）")
    p_import.add_argument("--reembed", action="store_true", help="导入时调用当前配置的 Embedding API 重新计算向量")
    p_import.add_argument("--no-plans", action="store_true", help="不导入计划栈")
    p_import.add_argument("--no-handoff", action="store_true", help="不覆盖短期交接状态")

    # memory profiles
    p_prof = mem_sub.add_parser("profiles", parents=[cfg_parent], help="查看群成员个人印象档案、好感与实时@响应概率")
    p_prof.add_argument("-n", "--limit", type=int, default=30, help="最多显示人数（默认 30）")

    # memory clear
    p_clear = mem_sub.add_parser("clear", parents=[cfg_parent], help="按范围清空记忆数据（建议先停服，需加 --yes）")
    p_clear.add_argument(
        "--scope",
        default="memory_all",
        choices=["ltm", "profiles", "handoff", "plans", "memory_all", "all"],
        help="ltm=仅长期记忆, profiles=仅人物档案, handoff=仅短期交接, plans=仅计划, memory_all=全部记忆与档案(保留消息流), all=全量重置",
    )
    p_clear.add_argument("--yes", action="store_true", help="确认执行清空（不加仅预览统计）")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    config_path = getattr(args, "sub_config", None) or args.config

    if args.command == "memory":
        cfg = load_config(config_path)
        code = run_memory_cli(cfg, args)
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
