"""Offline unit & negative-control tests for commx_musa (no GPU required).

Inspired by MIXL/MTUCX negative-control testing: validates that fail-closed guards reject
unsafe MCCL environment combinations, missing libmlx5.so, dual-mapped libmccl.so copies,
and invalid scripts/benchmark artifacts without needing hardware GPUs.
"""
from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import subprocess
import tempfile
import unittest
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


env_mod = _load_module("commx_env_test", "commx_musa/utils/env.py")
tel_mod = _load_module("commx_tel_test", "commx_musa/utils/telemetry.py")


class TestFailClosedEnvGuards(unittest.TestCase):
    def test_p2p_guard_blocks_unsafe_multinode_combo(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"MCCL_LOCAL_REGISTER": "1", "MCCL_NET_GDR_READ": "1"},
            clear=False,
        ):
            with self.assertRaisesRegex(RuntimeError, "proxy SIGSEGV"):
                env_mod.check_mccl_p2p_env_guard(num_nodes=2, op_name="alltoall_bf16")

    def test_p2p_guard_allows_safe_or_singlenode_configs(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"MCCL_LOCAL_REGISTER": "0", "MCCL_NET_GDR_READ": "1"},
            clear=False,
        ):
            env_mod.check_mccl_p2p_env_guard(num_nodes=4, op_name="alltoall_bf16")
        with mock.patch.dict(
            os.environ,
            {"MCCL_LOCAL_REGISTER": "1", "MCCL_NET_GDR_READ": "1"},
            clear=False,
        ):
            env_mod.check_mccl_p2p_env_guard(num_nodes=1, op_name="alltoall_bf16")

    def test_gdaki_guard_rejects_missing_libmlx5(self) -> None:
        with mock.patch("ctypes.CDLL", side_effect=OSError("libmlx5.so: cannot open")):
            with self.assertRaisesRegex(RuntimeError, "libmlx5.so"):
                env_mod.configure_gdaki_env()

    def test_gdaki_defaults_and_user_override(self) -> None:
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in {
                "MCCL_GIN_TYPE",
                "MCCL_IB_SL",
                "MCCL_DMABUF_ENABLE",
                "MCCL_IB_DATA_DIRECT",
                "DOCA_GPUNETIO_DISABLE_GDRCOPY",
            }
        }
        clean_env["MCCL_DMABUF_ENABLE"] = "1"  # Explicit opt-in (e.g., MUSA 5.3.0+) must be preserved
        with mock.patch("ctypes.CDLL", return_value=mock.MagicMock()):
            with mock.patch.dict(os.environ, clean_env, clear=True):
                env_mod.configure_gdaki_env()
                self.assertEqual(os.environ["MCCL_GIN_TYPE"], "3")
                self.assertEqual(os.environ["MCCL_IB_SL"], "0")
                self.assertEqual(os.environ["MCCL_DMABUF_ENABLE"], "1")
                self.assertEqual(os.environ["MCCL_IB_DATA_DIRECT"], "0")
                self.assertEqual(os.environ["DOCA_GPUNETIO_DISABLE_GDRCOPY"], "1")

    def test_check_mccl_so_detects_dual_mapping(self) -> None:
        fake_maps = (
            "7f0000-7f1000 r-xp 00000000 00:01 1 /usr/local/musa/lib/libmccl.so.2.30.4\n"
            "7f2000-7f3000 r-xp 00000000 00:01 2 /opt/conda/lib/torch_musa/libmccl.so.2\n"
        )
        with tempfile.TemporaryDirectory() as td:
            maps_file = pathlib.Path(td) / "maps"
            maps_file.write_text(fake_maps)
            real_path_cls = pathlib.Path

            def _fake_path(p):
                if str(p) == "/proc/self/maps":
                    return maps_file
                return real_path_cls(p)

            with mock.patch.object(env_mod.pathlib, "Path", side_effect=_fake_path):
                info = env_mod.check_mccl_so(strict=False)
                self.assertFalse(info["consistent"])
                self.assertEqual(len(info["mapped_mccl"]), 2)
                with self.assertRaisesRegex(RuntimeError, "ABI mismatch"):
                    env_mod.check_mccl_so(strict=True)


class TestTelemetryAndScripts(unittest.TestCase):
    def test_detect_compute_hcas_env_fallback(self) -> None:
        with mock.patch("subprocess.check_output", side_effect=FileNotFoundError("no ip")):
            with mock.patch.dict(os.environ, {"MCCL_IB_HCA": "=mlx5_0:1,mlx5_1:1"}, clear=False):
                self.assertEqual(tel_mod.detect_compute_hcas(), ["mlx5_0:1", "mlx5_1:1"])

    def test_shell_scripts_syntax_and_safety_invariants(self) -> None:
        for rel in [
            "build.sh",
            "develop.sh",
            "install.sh",
            "scripts/detect_roce_hcas.sh",
            "scripts/preflight_12gates.sh",
            "scripts/run_multinode.sh",
        ]:
            p = REPO_ROOT / rel
            res = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, msg=f"bash -n failed for {rel}: {res.stderr}")

        pf_text = (REPO_ROOT / "scripts/preflight_12gates.sh").read_text()
        self.assertIn("mt_peer_mem", pf_text)
        self.assertIn("COMMX_MUSA_ROCE_SUBNET_REGEX", pf_text)
        self.assertIn("gpu0*/mtlink/capability", pf_text)
        # Safety invariant: must never read /sys/kernel/mm/memory_peers/mt_peermem/*
        for line in pf_text.splitlines():
            if not line.lstrip().startswith("#"):
                self.assertNotIn("/sys/kernel/mm/memory_peers/mt_peermem", line)

    def test_benchmark_jsons_parse_cleanly(self) -> None:
        bench_dir = REPO_ROOT / "benchmarks"
        jsons = sorted(p for p in bench_dir.glob("*.json") if not p.name.startswith("."))
        self.assertGreater(len(jsons), 0)
        for jf in jsons:
            data = json.loads(jf.read_text(encoding="utf-8"))
            self.assertIsInstance(data, dict, msg=f"{jf.name} must be a JSON object")


if __name__ == "__main__":
    unittest.main()
