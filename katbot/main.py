"""KatBot 命令行启动入口：支持正常 OneBot WS 运行与本地 CLI 交互仿真。"""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal

from .app import KatBotApp
from .cli_sim import run_cli_simulator
from .config import load_config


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


def main() -> None:
    parser = argparse.ArgumentParser(description="KatBot - 节律与注意力驱动的拟人化 QQ 机器人运行时")
    parser.add_argument("-c", "--config", default=None, help="TOML 配置文件路径（如 config.toml）")
    parser.add_argument("--sim", action="store_true", help="启动本地交互式 CLI 仿真器（默认离线 Mock）")
    parser.add_argument(
        "--real-llm",
        action="store_true",
        help="配合 --sim 使用：在 CLI 仿真器中调用配置文件里的真实 LLM API",
    )
    args = parser.parse_args()

    if args.sim:
        asyncio.run(run_cli_simulator(config_path=args.config, use_real_llm=args.real_llm))
    else:
        try:
            asyncio.run(_run_production(args.config))
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
