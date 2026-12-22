# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm.model_executor.models.falcon import FalconAttention


def test_falcon_attention_rejects_zero_attention_heads():
    config = SimpleNamespace(
        hidden_size=64,
        num_attention_heads=0,
        new_decoder_architecture=False,
        multi_query=False,
        num_kv_heads=1,
    )
    with (
        patch(
            "vllm.model_executor.models.falcon.get_tensor_model_parallel_world_size",
            return_value=1,
        ),
        pytest.raises(ValueError, match="num_attention_heads must be positive"),
    ):
        FalconAttention(config)
