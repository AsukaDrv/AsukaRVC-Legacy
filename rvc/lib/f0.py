"""Pitch (F0) extraction with two methods: rmvpe and fcpe.

    rmvpe   RMVPE pitch model (default, bundled with assets/rmvpe/rmvpe.pt)
    fcpe    FCPE pitch model from torchfcpe (weights are bundled in the package)

Both return one F0 value per 10 ms frame at 16 kHz, in Hz, with 0 for unvoiced frames.

High Register
    The default pitch ceiling (F0_MAX, 1100 Hz) is fine for most voices. Very high
    voices (for example child or soprano singing) can exceed it, and the values above
    the ceiling are squashed into the top coarse pitch bin. With high_register enabled,
    the ceiling is raised to F0_MAX_HIGH (1800 Hz) for the coarse pitch quantisation.
"""

import os

import numpy as np
import torch

from rvc.lib.logger import get_logger

logger = get_logger(__name__)

SAMPLE_RATE = 16000
HOP_SIZE = 160  # 10 ms at 16 kHz
F0_MIN = 50.0
F0_MAX = 1100.0
F0_MAX_HIGH = 1800.0  # ceiling used when the High Register option is enabled
F0_METHODS = ("rmvpe", "fcpe")
DEFAULT_F0_METHOD = "rmvpe"
RMVPE_THRESHOLD = 0.03
FCPE_THRESHOLD = 0.006


def normalize_method(method):
    """Return a supported method name.

    Old names that meant the same model (for example "rmvpe_gpu") map to "rmvpe".
    Any other name raises ValueError.
    """
    name = str(method or DEFAULT_F0_METHOD).strip().lower()
    if name in ("rmvpe_gpu", "rmvpe_dml"):
        name = "rmvpe"
    if name not in F0_METHODS:
        raise ValueError(
            f"Unsupported F0 method '{method}'. Use one of: {', '.join(F0_METHODS)}."
        )
    return name


def resolve_device(device):
    """FCPE does not run on DirectML (privateuseone), so those devices fall back to CPU."""
    text = str(device)
    return "cpu" if "privateuseone" in text else text


def f0_max_for(high_register=False):
    """Return the pitch ceiling in Hz for the given High Register setting."""
    return F0_MAX_HIGH if high_register else F0_MAX


def resize_f0(f0, length):
    """Pad with zeros or cut f0 so it has exactly `length` frames."""
    f0 = np.asarray(f0, dtype=np.float32).reshape(-1)
    if len(f0) < length:
        f0 = np.pad(f0, (0, length - len(f0)))
    return f0[:length]


class RMVPEExtractor:
    def __init__(self, model_path, device="cpu", is_half=False, use_jit=False):
        from rvc.lib.rmvpe import RMVPE

        logger.info("Loading rmvpe model: %s", model_path)
        self.model = RMVPE(model_path, is_half=is_half, device=device, use_jit=use_jit)

    def compute(self, audio, f0_max=F0_MAX):
        """audio: float32 mono array at 16 kHz. Returns f0 in Hz, one value per frame.

        RMVPE returns the raw pitch with no ceiling, so f0_max only matters later, at
        coarse quantisation in the pipeline. It is accepted here to keep the API the same
        as FCPEExtractor.
        """
        f0 = self.model.infer_from_audio(
            np.asarray(audio, dtype=np.float32), thred=RMVPE_THRESHOLD
        )
        return np.asarray(f0, dtype=np.float32).reshape(-1)


class FCPEExtractor:
    def __init__(self, device="cpu"):
        from torchfcpe import spawn_bundled_infer_model

        self.device = resolve_device(device)
        logger.info("Loading fcpe model on %s", self.device)
        self.model = spawn_bundled_infer_model(self.device)

    def compute(self, audio, f0_max=F0_MAX):
        """audio: float32 mono array at 16 kHz. Returns f0 in Hz, one value per frame."""
        wav = (
            torch.from_numpy(np.asarray(audio, dtype=np.float32))
            .to(self.device)
            .reshape(1, -1, 1)
        )
        with torch.no_grad():
            f0 = self.model.infer(
                wav,
                sr=SAMPLE_RATE,
                decoder_mode="local_argmax",
                threshold=FCPE_THRESHOLD,
                f0_min=F0_MIN,
                f0_max=f0_max,
            )
        return f0.reshape(-1).float().cpu().numpy()


class F0Predictor:
    """Interface used by the ONNX inference path: compute_f0(wav, p_len).

    wav is at the model's sampling rate. It is resampled to 16 kHz for the extractor,
    and the result is returned with exactly p_len frames.
    """

    def __init__(
        self,
        method,
        hop_length=HOP_SIZE,
        sampling_rate=SAMPLE_RATE,
        device="cpu",
        model_path=None,
        is_half=False,
        high_register=False,
    ):
        self.method = normalize_method(method)
        self.hop_length = hop_length
        self.sampling_rate = sampling_rate
        self.f0_max = f0_max_for(high_register)
        if self.method == "rmvpe":
            self.extractor = RMVPEExtractor(
                model_path or os.path.join("assets", "rmvpe", "rmvpe.pt"),
                device=device,
                is_half=is_half,
            )
        else:
            self.extractor = FCPEExtractor(device)

    def compute_f0(self, wav, p_len):
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        if self.sampling_rate != SAMPLE_RATE:
            import librosa

            wav = librosa.resample(
                wav, orig_sr=self.sampling_rate, target_sr=SAMPLE_RATE
            )
        return resize_f0(self.extractor.compute(wav, self.f0_max), p_len)
