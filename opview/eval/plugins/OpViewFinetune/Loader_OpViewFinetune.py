"""Compass plugin for full fine-tuning on raw windows ``[N, C, T]``: one view's encoder (trainable, held in eval
mode), its fixed count-sketch readout, and the Compass task head."""
import torch
from utils.ModelLoader import ModelLoader

from opview.features.export import encode
from opview.features.readout import load_arm


class Loader_OpViewFinetune(ModelLoader):
    def __init__(self, eeg_dataset, finetune_strategy="full", dropout_rate=0.5):
        if finetune_strategy != "full":
            raise ValueError("OpViewFinetune supports full fine-tuning only; fixed features use OpViewFrozen")
        spec = getattr(eeg_dataset, "opview_encoder", None)
        if spec is None:
            raise ValueError("the EEGData carries no opview_encoder (opview.eval.finetune.cell_data attaches it)")
        if eeg_dataset.eeg_data.ndim != 3 or eeg_dataset.eeg_data.shape[1] != len(spec.xyz):
            raise ValueError("expected raw windows [N, C, T] with one position per channel")
        super().__init__(eeg_dataset, finetune_strategy)
        # Building the encoder draws nothing from torch's global generator, so the head, the shuffles and the
        # dropout masks of a seed are the same for T and RC.
        with torch.random.fork_rng(devices=[]):
            self.main_model, _ = load_arm(spec.view, spec.arm, spec.checkpoint, "cpu")
        self.view, self.options, self.readout = spec.view, dict(spec.options), spec.readout
        self.register_buffer("xyz", torch.as_tensor(spec.xyz, dtype=torch.float32), persistent=False)
        self.feature_dim = self.readout.width
        self.set_task_head(self.task_type, self.nb_classes, dropout_rate)
        self.apply_finetune_strategy()

    def train(self, mode=True):
        """Compass sets train mode every epoch; the encoder stays in eval mode (no drop-path), the head follows."""
        super().train(mode)
        self.main_model.eval()
        return self

    def features(self, x):
        """``[b, C, T]`` µV -> the sketch columns ``[b, k]`` the head reads, differentiable in the encoder."""
        return self.readout.differentiable(encode(self.view, self.main_model, x, self.xyz, **self.options)["tokens"])

    def forward(self, x):
        return self.task_head(self.features(x))
