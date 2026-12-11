"""Run with the wheel's environment: python -I tests/smoke_installed_wheel.py."""

import asyncio
import os
from importlib.metadata import distribution
from pathlib import Path
import subprocess
import sysconfig
from tempfile import TemporaryDirectory
import tomllib

import httpx

import katbot
from katbot.app import KatBotApp
from katbot.config import load_config
from katbot.prompts.manager import PromptManager
from katbot.skills.manager import SkillManager


def check_cli() -> None:
    operator_config = Path("operator.toml")
    operator_config.write_text('configs_dir = "operator-packs"\n', encoding="utf-8")
    fixture = Path("operator-packs/WheelSmoke/pack.toml")
    fixture.parent.mkdir(parents=True)
    fixture.write_text('[meta]\nname = "WheelSmoke"\n', encoding="utf-8")
    executable = Path(sysconfig.get_path("scripts")) / ("katbot.exe" if os.name == "nt" else "katbot")
    env = {name: value for name, value in os.environ.items() if name not in {"PYTHONHOME", "PYTHONPATH"}}
    env["PYTHONIOENCODING"] = "utf-8"
    for argv, input_text, expected in (
        (["--help"], None, "--sim"),
        (["console", "energy", "--help"], None, "100% 并解除充能锁"),
        (["config", "-c", str(operator_config), "list"], None, "WheelSmoke [WheelSmoke]"),
        (["--sim"], "/quit\n", "KatBot CLI 仿真器已启动（LLM=离线 Mock"),
    ):
        result = subprocess.run(
            [str(executable), *argv], input=input_text, env=env, capture_output=True,
            encoding="utf-8", check=True, timeout=10,
        )
        assert expected in result.stdout, result.stdout


async def smoke() -> None:
    installed = distribution("katbot")
    assert Path(katbot.__file__).resolve() == installed.locate_file("katbot/__init__.py").resolve()
    assert installed.version == katbot.__version__
    assets = installed.locate_file("katbot/_assets")
    config_example = (assets / "config.example.toml").read_text(encoding="utf-8")
    assert "sources" in tomllib.loads((assets / "models.example.toml").read_text(encoding="utf-8"))

    cfg_path = Path("config.toml")
    cfg_path.write_text(config_example, encoding="utf-8")
    cfg = load_config(cfg_path)
    cfg.transport.mode = "mock"
    cfg.llm.provider = "mock"
    cfg.webui.host = "127.0.0.1"
    cfg.webui.port = 0
    cfg.prompts.pack = "SleepyCat"
    app = KatBotApp(cfg)
    try:
        assert app.webui is not None
        await app.webui.start()
        async with httpx.AsyncClient(base_url=app.webui.url, verify=False, trust_env=False, timeout=5) as client:
            root = await client.get("/")
            root.raise_for_status()
            assert 'name="katbot-csrf"' in root.text and "KatBot" in root.text
            overview = await client.get("/api/overview")
            overview.raise_for_status()
            assert overview.json()["meta"]["version"] == installed.version
        assert "佛系群友" in app.prompts.load_raw("system")
        assert app.prompts.get_pack_chain() == ["SleepyCat", "Basic"]
        identity = Path("prompts/SleepyCat/persona/identity.md")
        identity.write_text("Wheel hot reload persona", encoding="utf-8")
        assert "Wheel hot reload persona" in app.prompts.load_raw("system")
        assert "Wheel hot reload persona" in PromptManager(cfg.prompts).load_raw("system")
        assert "佛系群友" in (assets / identity).read_text(encoding="utf-8")
        skill = app.skills.get("casual_games")
        assert skill is not None and "roll_or_pick" in skill.tools
        filename = Path("skills/casual_games.md")
        filename.write_text(filename.read_text(encoding="utf-8") + "\nWheel hot reload skill\n", encoding="utf-8")
        app.skills.reload()
        assert "Wheel hot reload skill" in app.skills.get("casual_games").instructions
        assert "Wheel hot reload skill" in SkillManager(cfg.skills_dir).get("casual_games").instructions
        assert "Wheel hot reload skill" not in (assets / filename).read_text(encoding="utf-8")
    finally:
        await app.stop()


if __name__ == "__main__":
    original = Path.cwd()
    with TemporaryDirectory(prefix="katbot-wheel-smoke-") as cwd:
        try:
            os.chdir(cwd)
            asyncio.run(smoke())
            check_cli()
        finally:
            os.chdir(original)
    print("Installed KatBot wheel smoke passed")
