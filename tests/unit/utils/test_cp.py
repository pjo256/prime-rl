import importlib
import sys
import types

import torch


def _load_cp_module():
    if "ring_flash_attn" not in sys.modules:
        ring_flash_attn = types.ModuleType("ring_flash_attn")

        def update_ring_flash_attn_params(cu_seqlens: torch.Tensor, cp_group: object):
            return None

        ring_flash_attn.update_ring_flash_attn_params = update_ring_flash_attn_params
        sys.modules["ring_flash_attn"] = ring_flash_attn

    return importlib.import_module("prime_rl.utils.cp")


def test_setup_cp_params_uses_provided_cu_seqlens(monkeypatch):
    cp = _load_cp_module()
    captured: dict[str, object] = {}

    def fake_update_ring_flash_attn_params(cu_seqlens: torch.Tensor, cp_group: object):
        captured["cu_seqlens"] = cu_seqlens.clone()
        captured["cp_group"] = cp_group

    ring_flash_attn = importlib.import_module("ring_flash_attn")
    monkeypatch.setattr(ring_flash_attn, "update_ring_flash_attn_params", fake_update_ring_flash_attn_params)

    input_ids = torch.arange(8).unsqueeze(0)
    position_ids = torch.tensor([[0, 1, 2, 0, 1, 0, 1, 2]], dtype=torch.long)
    cu_seqlens = torch.tensor([0, 3, 5, 8], dtype=torch.int32)
    cp_group = object()

    sharded_input_ids, sharded_position_ids = cp.setup_cp_params(
        input_ids=input_ids,
        position_ids=position_ids,
        cp_rank=1,
        cp_world_size=2,
        cp_group=cp_group,
        cu_seqlens=cu_seqlens,
    )

    assert torch.equal(sharded_input_ids, input_ids[:, 4:])
    assert torch.equal(sharded_position_ids, position_ids[:, 4:])
    assert torch.equal(captured["cu_seqlens"], cu_seqlens)
    assert captured["cp_group"] is cp_group


def test_setup_cp_params_falls_back_to_position_ids(monkeypatch):
    cp = _load_cp_module()
    captured: dict[str, object] = {}

    def fake_update_ring_flash_attn_params(cu_seqlens: torch.Tensor, cp_group: object):
        captured["cu_seqlens"] = cu_seqlens.clone()
        captured["cp_group"] = cp_group

    ring_flash_attn = importlib.import_module("ring_flash_attn")
    monkeypatch.setattr(ring_flash_attn, "update_ring_flash_attn_params", fake_update_ring_flash_attn_params)

    input_ids = torch.arange(8).unsqueeze(0)
    position_ids = torch.tensor([[0, 1, 2, 0, 1, 0, 1, 2]], dtype=torch.long)
    cp_group = object()

    cp.setup_cp_params(
        input_ids=input_ids,
        position_ids=position_ids,
        cp_rank=0,
        cp_world_size=2,
        cp_group=cp_group,
    )

    assert torch.equal(captured["cu_seqlens"], torch.tensor([0, 3, 5, 8], dtype=torch.int32))
    assert captured["cp_group"] is cp_group
