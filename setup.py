from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from setuptools import find_packages, setup
from setuptools.command.build_py import build_py as _build_py

ROOT = Path(__file__).resolve().parent


class BuildMusaCommX(_build_py):
    """Compile libmusa_commx.so via build.sh unless COMMX_SKIP_NATIVE_BUILD=1."""

    def run(self) -> None:
        skip = os.environ.get("COMMX_SKIP_NATIVE_BUILD", "0") == "1"
        so_pkg = ROOT / "commx_musa" / "libmusa_commx.so"
        if not skip:
            mcc = shutil.which(os.environ.get("MCC", "mcc"))
            if mcc is None:
                raise RuntimeError(
                    "mcc compiler not found in PATH. Run inside an MTT S5000 MUSA container "
                    "or set COMMX_SKIP_NATIVE_BUILD=1 for a pure-Python wheel/metadata install."
                )
            subprocess.check_call(["bash", str(ROOT / "build.sh")], cwd=str(ROOT))
        if so_pkg.exists():
            self.distribution.package_data = {"commx_musa": ["libmusa_commx.so"]}
        super().run()


setup(
    name="commx-musa",
    version="2.1.0",
    packages=find_packages(include=["commx_musa", "commx_musa.*"]),
    package_data={"commx_musa": ["*.so"]},
    include_package_data=True,
    cmdclass={"build_py": BuildMusaCommX},
)
