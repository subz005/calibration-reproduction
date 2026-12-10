"""Experiment settings, read from configs/<name>.yaml."""
import dataclasses
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
# Run order: the main result first, the slowest and least essential last.
ORDER = ["c100_r56", "c100_r56_wd0", "c100_r56_wd5e-4", "c100_r20", "c10_r56", "c100_r110"]


@dataclasses.dataclass(frozen=True)
class Config:
    name: str
    dataset: str
    depth: int
    weight_decay: float
    seeds: tuple = (0, 1, 2)
    epochs: int = 100
    batch_size: int = 128
    lr: float = 0.1
    momentum: float = 0.9
    warmup_epochs: int = 1  # at lr / 10, as He et al. do for ResNet-110
    n_val: int = 5_000
    checkpoint_every: int = 5

    def settings(self):
        """Everything that affects the trained model."""
        d = dataclasses.asdict(self)
        return {k: v for k, v in d.items() if k not in ("name", "seeds", "checkpoint_every")}


def load_config(name):
    raw = yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text(encoding="utf8"))
    raw["seeds"] = tuple(raw["seeds"])
    raw["weight_decay"] = float(raw["weight_decay"])  # YAML reads 1e-4 as text
    return Config(name=name, **raw)


def smoke_config(cfg):
    """The same run shrunk to seconds on synthetic images, to test the pipeline."""
    return dataclasses.replace(cfg, dataset="synthetic", epochs=2, n_val=300, seeds=cfg.seeds[:2])
