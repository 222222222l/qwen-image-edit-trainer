import os
import random

import numpy as np
import torch

DEFAULT_CUBLAS_WORKSPACE_CONFIG = ":4096:8"


def seed_everything(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Keep deterministic behavior, but avoid the tiny workspace that can stall large training jobs.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", DEFAULT_CUBLAS_WORKSPACE_CONFIG)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
