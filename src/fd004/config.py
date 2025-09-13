from dataclasses import dataclass
from typing import Optional, Dict, Any
import yaml
import os

@dataclass
class Settings:
    data_dir: str = "data/raw/FD004"
    seed: int = 42
    save_artifacts: bool = True

    sequence_window: int = 30

    # DL block
    dl_enabled: bool = True
    dl_model: str = "lstm"   # or "gru"
    dl_epochs: int = 20
    dl_batch: int = 256
    dl_units: int = 64
    dl_dropout: float = 0.2

    @classmethod
    def from_yaml(cls, path: Optional[str]) -> "Settings":
        if not path:
            return cls()
        if not os.path.exists(path):
            raise FileNotFoundError(f"Config not found: {path}")
        with open(path, "r") as f:
            cfg = yaml.safe_load(f) or {}

        dl = cfg.get("dl", {}) or {}
        return cls(
            data_dir=cfg.get("data_dir", cls.data_dir),
            seed=cfg.get("seed", cls.seed),
            save_artifacts=cfg.get("save_artifacts", cls.save_artifacts),
            sequence_window=cfg.get("sequence_window", cls.sequence_window),
            dl_enabled=dl.get("enabled", cls.dl_enabled),
            dl_model=dl.get("model", cls.dl_model),
            dl_epochs=dl.get("epochs", cls.dl_epochs),
            dl_batch=dl.get("batch", cls.dl_batch),
            dl_units=dl.get("units", cls.dl_units),
            dl_dropout=dl.get("dropout", cls.dl_dropout),
        )

    def override(self, **kwargs: Any) -> "Settings":
        """Override fields (e.g., from CLI). None values are ignored."""
        for k, v in kwargs.items():
            if v is None:
                continue
            if hasattr(self, k):
                setattr(self, k, v)
        return self
