# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import subprocess
import sys

import pytest
from fastapi import FastAPI

from vllm.entrypoints.common.cli_args import BaseFrontendArgs
from vllm.entrypoints.launchers.api_server.routers import register_api_routers
from vllm.utils.argparse_utils import FlexibleArgumentParser

pytestmark = pytest.mark.skip_global_cleanup

CACHE_RESET_PATHS = (
    "/reset_prefix_cache",
    "/reset_mm_cache",
    "/reset_encoder_cache",
)
OTHER_DEV_PATHS = (
    "/collective_rpc",
    "/server_info",
    "/sleep",
    "/wake_up",
    "/is_sleeping",
)


def _parse(argv: list[str]):
    parser = BaseFrontendArgs.add_cli_args(FlexibleArgumentParser())
    return parser.parse_args(argv)


def _paths(args) -> list[str]:
    app = FastAPI()
    app.state.args = args
    register_api_routers(args, app, ("generate",))
    return sorted(route.path for route in app.routes)


def test_cache_reset_routes_stay_unregistered_when_the_flag_is_off(monkeypatch):
    monkeypatch.setenv("VLLM_SERVER_DEV_MODE", "0")
    args = _parse([])

    assert args.enable_cache_reset is False
    paths = _paths(args)
    assert set(CACHE_RESET_PATHS).isdisjoint(paths)
    assert set(OTHER_DEV_PATHS).isdisjoint(paths)


def test_enable_cache_reset_registers_only_the_cache_routes(monkeypatch):
    monkeypatch.setenv("VLLM_SERVER_DEV_MODE", "0")
    off = _paths(_parse([]))
    on = _paths(_parse(["--enable-cache-reset"]))

    assert set(on) - set(off) == set(CACHE_RESET_PATHS)
    assert [on.count(path) for path in CACHE_RESET_PATHS] == [1, 1, 1]
    assert set(OTHER_DEV_PATHS).isdisjoint(on)


def test_disable_cache_reset_under_dev_mode_removes_only_the_cache_routes(monkeypatch):
    monkeypatch.setenv("VLLM_SERVER_DEV_MODE", "1")
    enabled = _paths(_parse(["--enable-cache-reset"]))
    disabled = _paths(_parse(["--disable-cache-reset"]))

    assert set(enabled) - set(disabled) == set(CACHE_RESET_PATHS)
    assert [disabled.count(path) for path in CACHE_RESET_PATHS] == [0, 0, 0]
    assert set(OTHER_DEV_PATHS) <= set(enabled)
    assert set(OTHER_DEV_PATHS) <= set(disabled)


@pytest.mark.parametrize("dev_mode", ["0", "1"])
def test_enable_cache_reset_defaults_to_server_dev_mode(dev_mode):
    code = (
        "from vllm.entrypoints.common.cli_args import BaseFrontendArgs\n"
        "from vllm.utils.argparse_utils import FlexibleArgumentParser\n"
        "parser = BaseFrontendArgs.add_cli_args(FlexibleArgumentParser())\n"
        "print(parser.parse_args([]).enable_cache_reset,"
        " parser.parse_args(['--disable-cache-reset']).enable_cache_reset)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=os.environ | {"VLLM_SERVER_DEV_MODE": dev_mode},
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.split()[-2:] == [str(dev_mode == "1"), "False"]
