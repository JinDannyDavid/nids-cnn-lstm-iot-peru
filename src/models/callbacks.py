from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard, Callback
)
from typing import List
import numpy as np


def get_standard_callbacks(
    model_path: str,
    log_dir: str,
    patience_early_stop: int = 10,
    patience_reduce_lr: int = 5,
    factor_reduce_lr: float = 0.1,
    min_lr: float = 1e-6
) -> List[Callback]:
    """Callbacks estándar para entrenamiento."""
    return [
        EarlyStopping(
            monitor='val_loss', patience=patience_early_stop,
            restore_best_weights=True, verbose=1
        ),
        ModelCheckpoint(
            filepath=model_path, monitor='val_loss',
            save_best_only=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss', factor=factor_reduce_lr,
            patience=patience_reduce_lr, min_lr=min_lr, verbose=1
        ),
        TensorBoard(log_dir=log_dir, histogram_freq=1),
    ]


class EpochTimeLogger(Callback):
    """Callback para registrar tiempo por época."""
    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_start = np.datetime64('now')

    def on_epoch_end(self, epoch, logs=None):
        epoch_time = np.datetime64('now') - self.epoch_start
        print(f"[TIME] Época {epoch+1}: {epoch_time.astype('timedelta64[s]')}s")