import pytest
import torch

from prime_rl.trainer.utils import get_response_lengths


@pytest.mark.parametrize(
    ("position_ids", "expected_lengths"),
    [
        ([0, 1, 2, 0, 1, 2], [3, 3]),
        ([0, 1, 2, 0], [3, 1]),
        ([0, 1, 2, 0, 0, 0], [3, 3]),
        ([0, 0, 0], [3]),
    ],
)
def test_get_response_lengths(position_ids: list[int], expected_lengths: list[int]):
    lengths = get_response_lengths(torch.tensor(position_ids, dtype=torch.long))
    assert lengths == expected_lengths


def test_get_response_lengths_empty_tensor():
    lengths = get_response_lengths(torch.tensor([], dtype=torch.long))
    assert lengths == []
