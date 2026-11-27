import os
from pathlib import Path


def default_cache_base(package_name: str = "linac") -> Path:
    base = os.environ.get("CACHE_DIR")
    if base:
        return Path(base).expanduser() / package_name

    if os.environ.get("SLURM_JOB_ID"):
        slurm_tmp = os.environ.get("SLURM_TMPDIR")
        if slurm_tmp:
            return Path(slurm_tmp) / package_name

        tmp = os.environ.get("TMPDIR", "/tmp")
        return Path(tmp) / package_name

    xdg_cache_home = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache_home:
        return Path(xdg_cache_home).expanduser() / package_name

    return Path("~/.cache").expanduser() / package_name


cache_path = default_cache_base("linac")
