import os
import random
import numpy as np
import tensorflow as tf


def set_global_seed(seed: int = 42) -> None:
    """Garantiza reproducibilidad completa en todos los componentes."""
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    print(f"[SEED] Semilla global fijada: {seed}")