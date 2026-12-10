"""Stage the checked-in runtime assets without duplicating the editable packs."""

from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py


def _assets():
    for pack in (Path("prompts/Basic"), Path("prompts/SleepyCat")):
        yield from sorted(
            path for path in pack.rglob("*")
            if path.is_file() and path.suffix in {".md", ".txt", ".toml"}
        )
    yield Path("skills/casual_games.md")
    yield Path("config.example.toml")
    yield Path("models.example.toml")


class BuildWithAssets(build_py):
    def get_source_files(self):
        return super().get_source_files() + [path.as_posix() for path in _assets()]

    def run(self):
        super().run()
        for source in _assets():
            target = Path(self.build_lib) / "katbot" / "_assets" / source
            self.mkpath(str(target.parent))
            self.copy_file(str(source), str(target))


setup(cmdclass={"build_py": BuildWithAssets})
