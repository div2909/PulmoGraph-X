import os
import random
import numpy as np
import torch


def seed_everything(seed: int = 42, deterministic: bool = True) -> None:
    """Set random seeds across Python, NumPy, PyTorch, and PyG for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    try:
        from torch_geometric import seed_everything as pyg_seed_everything

        pyg_seed_everything(seed)
    except ImportError:
        pass


def get_device(preference: str = "auto") -> torch.device:
    """Resolve torch device cleanly from config string."""
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if preference == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(preference)