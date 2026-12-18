"""Compass plugin for fixed features ``[N, D, 1]``: identity encoder plus the Compass task head (Dropout+Linear
for classification and matching, Compass's two-hidden-layer regression MLP for SEED-VIG)."""
from torch import nn
from utils.ModelLoader import ModelLoader


class Loader_OpViewFrozen(ModelLoader):
    def __init__(self, eeg_dataset, finetune_strategy="head_only", dropout_rate=0.5):
        if finetune_strategy != "head_only":
            raise ValueError("fixed features support head_only only")
        if eeg_dataset.eeg_data.ndim != 3 or eeg_dataset.eeg_data.shape[-1] != 1:
            raise ValueError("expected [N, D, 1] fixed features")
        super().__init__(eeg_dataset, finetune_strategy)
        self.main_model = nn.Identity()
        self.feature_dim = eeg_dataset.eeg_data.shape[1]
        self.set_task_head(self.task_type, self.nb_classes, dropout_rate)
        self.apply_finetune_strategy()

    def forward(self, x):
        return self.task_head(self.main_model(x))
