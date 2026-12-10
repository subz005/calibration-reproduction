import numpy as np
import pytest
import torch

from src import data


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_train_and_validation_never_overlap(seed):
    train, val = data.split_indices(50_000, 5_000, seed)
    assert len(train) == 45_000 and len(val) == 5_000
    assert not set(train) & set(val)
    assert set(train) | set(val) == set(range(50_000))


def test_split_is_repeatable_and_differs_by_seed():
    a, b, c = (data.split_indices(100, 20, s)[1] for s in (0, 0, 1))
    np.testing.assert_array_equal(a, b)
    assert set(a) != set(c)


def test_load_dataset_takes_val_from_train_and_test_from_the_test_file(monkeypatch):
    import torchvision

    class FakeCIFAR:
        def __init__(self, root, train, download):
            n = 50_000 if train else 10_000
            # Pixel values mark where each image came from.
            self.data = np.full((n, 32, 32, 3), 10 if train else 200, np.uint8)
            self.targets = list(np.arange(n) % 100)

    monkeypatch.setattr(torchvision.datasets, "CIFAR100", FakeCIFAR)
    d = data.load_dataset("cifar100", n_val=5_000, seed=0)
    assert d.x_train.shape == (45_000, 3, 32, 32)
    assert d.x_val.shape[0] == 5_000 and d.x_test.shape[0] == 10_000
    assert (d.x_train == 10).all() and (d.x_val == 10).all() and (d.x_test == 200).all()
    np.testing.assert_array_equal(d.y_val.numpy(), d.val_idx % 100)
    assert d.num_classes == 100


def test_unknown_dataset_is_an_error():
    with pytest.raises(ValueError):
        data.load_dataset("mnist", 10, 0)


def test_augment_crops_and_flips_each_image_on_its_own():
    x = torch.arange(32 * 32).float().view(1, 1, 32, 32).expand(64, 3, 32, 32) + 1
    out = data.augment(x, torch.Generator().manual_seed(0))
    assert out.shape == x.shape
    assert len({tuple(o.flatten().tolist()) for o in out}) > 30
    # Any valid result is a window of the zero-padded image or of its mirror image.
    padded = torch.nn.functional.pad(x[:1], (4,) * 4)
    windows = padded.unfold(2, 32, 1).unfold(3, 32, 1)[0, 0].reshape(-1, 32, 32)
    for o in out[:10, 0]:
        assert any(torch.equal(o, w) or torch.equal(o, w.flip(1)) for w in windows)
