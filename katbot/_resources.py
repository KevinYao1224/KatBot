"""Make bundled defaults editable without modifying the installed package."""

from errno import EEXIST, ENOTEMPTY
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory


_BUNDLED_ASSETS = Path(__file__).resolve().parent / "_assets"


def seed_builtin_dir(path: str | Path, name: str) -> None:
    """Populate a missing conventional work directory; leave custom paths alone."""
    target = Path(path)
    if target != Path(name) or target.exists():
        return
    source = _BUNDLED_ASSETS / name
    if not source.is_dir():
        return  # Source checkouts use their editable top-level directories.
    with TemporaryDirectory(dir=target.parent) as temp:
        staging = Path(temp) / name
        copytree(source, staging)
        try:
            staging.rename(target)
        except OSError as exc:
            if exc.errno not in {EEXIST, ENOTEMPTY} or not target.is_dir():
                raise
