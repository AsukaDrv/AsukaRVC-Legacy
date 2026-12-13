"""Thin JIT-helper wrapper around the fairseq-free ContentVec model."""

from rvc.lib.contentvec import load_contentvec


def get_hubert_model(model_path, device="cpu", is_half=False):
    model = load_contentvec(model_path, device, is_half)
    model.forward = model.infer
    return model
