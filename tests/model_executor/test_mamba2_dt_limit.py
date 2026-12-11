# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Prefill `dt` clamp comes from each Mamba2 caller's config."""

import math

import pytest
import torch
from transformers import (
    FalconH1Config,
    GraniteMoeHybridConfig,
    MambaConfig,
    NemotronHConfig,
    Zamba2Config,
)

from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.config import CacheConfig, VllmConfig, set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.model_executor.models.falcon_h1 import FalconH1SSMDecoderLayer
from vllm.model_executor.models.granitemoehybrid import (
    GraniteMoeHybridMambaDecoderLayer,
)
from vllm.model_executor.models.mamba2 import Mamba2DecoderLayer
from vllm.model_executor.models.zamba2 import Zamba2MambaDecoderLayer
from vllm.models.nemotron_h.common.model import NemotronHMambaDecoderLayer
from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadata

_OPEN = (0.0, float("inf"))
_MISSING = object()


def _make(cls, **kwargs):
    # HF config signatures differ from ty's stubs for a few Mamba fields.
    return cls(**kwargs)


_SCAN = "vllm.model_executor.layers.mamba.mamba_mixer2.mamba_chunk_scan_combined_varlen"


def _mixer(limit: object = _MISSING, *, prefix: str, model_config=None):
    cfg = VllmConfig()
    kwargs = dict(
        hidden_size=16,
        ssm_state_size=4,
        conv_kernel_size=4,
        intermediate_size=16,
        use_conv_bias=False,
        use_bias=False,
        n_groups=1,
        num_heads=2,
        head_dim=8,
        cache_config=CacheConfig(),
        model_config=model_config,
        prefix=prefix,
    )
    if limit is not _MISSING:
        kwargs["time_step_limit"] = limit
    with override_parallel_groups(SingleRankGroup()), set_current_vllm_config(cfg):
        return MambaMixer2(**kwargs), cfg


def test_default_and_explicit_limits() -> None:
    assert _mixer(prefix="d")[0].dt_limit == _OPEN
    assert _mixer(None, prefix="n")[0].dt_limit == _OPEN
    assert _mixer((0.01, 2), prefix="t")[0].dt_limit == (0.01, 2.0)
    assert _mixer([1, 4.5], prefix="l")[0].dt_limit == (1.0, 4.5)


@pytest.mark.parametrize(
    "bad",
    [(1.0, 0.5), (math.nan, 1.0), (True, 1.0), ("0", 1), (0.0,), [0.0, 1.0, 2.0]],
)
def test_rejects_invalid_limit(bad) -> None:
    with pytest.raises(ValueError, match="time_step_limit"):
        _mixer(bad, prefix="bad")


def test_prefill_and_warmup_forward_dt_limit(monkeypatch) -> None:
    class _Chunk:
        dtype = torch.float32

        def get_mamba_chunk_size(self):
            return 8

    mixer, cfg = _mixer((0.01, 2.0), prefix="scan", model_config=_Chunk())
    seen: list = []
    monkeypatch.setattr(_SCAN, lambda *args, **kwargs: seen.append(kwargs["dt_limit"]))
    monkeypatch.setattr(
        "vllm.model_executor.layers.mamba.mamba_mixer2.causal_conv1d_fn",
        lambda x, *a, **k: x,
    )
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    mixer.kv_cache = (torch.zeros(1, 8, 3), torch.zeros(1, 2, 8, 4))
    meta = Mamba2AttentionMetadata(
        num_prefills=1,
        num_prefill_tokens=4,
        num_decodes=0,
        num_decode_tokens=0,
        num_reqs=1,
        has_initial_states_p=None,
        query_start_loc_p=torch.tensor([0, 4], dtype=torch.int32),
        state_indices_tensor_p=torch.zeros(1, dtype=torch.int32),
        state_indices_tensor_d=None,
        query_start_loc_d=None,
        num_accepted_tokens=None,
        seq_lens=torch.tensor([4], dtype=torch.int32),
        chunk_size=8,
    )
    with set_forward_context({mixer.prefix: meta}, cfg):
        mixer.conv_ssm_forward(torch.randn(4, 42), torch.empty(4, 16))
    prefill_n = len(seen)
    mixer._warmup_ssd_kernels(torch.randn(8, 42))
    assert seen[:prefill_n] == [(0.01, 2.0)]
    assert seen[prefill_n:] and set(seen[prefill_n:]) == {(0.01, 2.0)}


def test_callers_wire_config_limit() -> None:
    shared = dict(
        hidden_size=16,
        mamba_d_state=4,
        mamba_n_heads=2,
        mamba_d_head=8,
        mamba_expand=1,
        mamba_n_groups=1,
        mamba_d_conv=4,
    )
    cases = (
        (
            lambda: Mamba2DecoderLayer(
                _make(
                    MambaConfig,
                    hidden_size=16,
                    state_size=4,
                    num_heads=2,
                    head_dim=8,
                    expand=1,
                    n_groups=1,
                    conv_kernel=4,
                    time_step_limit=(0.01, 1.0),
                ),
                prefix="m",
            ),
            "mixer",
            (0.01, 1.0),
        ),
        (
            lambda: GraniteMoeHybridMambaDecoderLayer(
                GraniteMoeHybridConfig(
                    **shared,
                    num_local_experts=0,
                    shared_intermediate_size=0,
                    time_step_limit=(0.05, 5.0),
                ),
                layer_idx=0,
                prefix="g",
            ),
            "mamba",
            (0.05, 5.0),
        ),
        (
            lambda: FalconH1SSMDecoderLayer(
                FalconH1Config(**shared, mamba_d_ssm=16, time_step_limit=[0.04, 4.0]),
                prefix="f",
            ),
            "mamba",
            (0.04, 4.0),
        ),
        (
            lambda: Zamba2MambaDecoderLayer(
                _make(
                    Zamba2Config,
                    hidden_size=16,
                    mamba_d_state=4,
                    n_mamba_heads=2,
                    mamba_headdim=8,
                    mamba_expand=1,
                    mamba_ngroups=1,
                    mamba_d_conv=4,
                    time_step_min=0.003,
                ),
                prefix="z",
            ),
            "mamba",
            (0.003, float("inf")),
        ),
        (
            lambda: NemotronHMambaDecoderLayer(
                NemotronHConfig(
                    hidden_size=16,
                    ssm_state_size=4,
                    mamba_num_heads=2,
                    mamba_head_dim=8,
                    n_groups=1,
                    conv_kernel=4,
                    time_step_limit=(0.02, 2.0),
                    time_step_min=0.001,
                    time_step_max=0.1,
                ),
                layer_idx=0,
                prefix="n",
            ),
            "mixer",
            (0.02, 2.0),
        ),
    )
    with (
        override_parallel_groups(SingleRankGroup()),
        set_current_vllm_config(VllmConfig()),
    ):
        for build, attr, expected in cases:
            assert getattr(build(), attr).dt_limit == expected
