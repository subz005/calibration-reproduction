import pytest
import torch

from src.models import resnet


@pytest.mark.parametrize("depth, params", [(20, 269_722), (56, 853_018), (110, 1_727_962)])
def test_parameter_counts_match_he_et_al(depth, params):
    """He et al. (2016) table 6: 0.27M, 0.85M and 1.7M for CIFAR-10."""
    assert sum(p.numel() for p in resnet(depth, 10).parameters()) == params


def test_output_shape():
    assert resnet(20, 100)(torch.zeros(2, 3, 32, 32)).shape == (2, 100)


def test_invalid_depth():
    with pytest.raises(ValueError):
        resnet(57, 10)
