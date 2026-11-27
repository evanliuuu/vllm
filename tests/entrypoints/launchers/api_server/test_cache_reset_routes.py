# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from fastapi import FastAPI

from vllm.entrypoints.common.cli_args import BaseFrontendArgs
from vllm.entrypoints.launchers.api_server.routers import register_api_routers
from vllm.utils.argparse_utils import FlexibleArgumentParser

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


def test_dev_mode_route_surface_is_unchanged(monkeypatch):
    monkeypatch.setenv("VLLM_SERVER_DEV_MODE", "1")
    baseline = _paths(_parse([]))

    for argv in ([], ["--enable-cache-reset"], ["--disable-cache-reset"]):
        paths = _paths(_parse(argv))
        assert paths == baseline
    assert [baseline.count(path) for path in CACHE_RESET_PATHS] == [1, 1, 1]
    assert set(OTHER_DEV_PATHS) <= set(baseline)
