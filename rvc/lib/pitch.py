"""CPU pitch (F0) extraction without pyworld.

These functions keep the call signatures that the code used from pyworld
(``harvest``, ``dio``, ``stonemask``) so callers only change their import.
They are built on praat-parselmouth, which is already a project dependency
(it powers the "pm" method).

Unvoiced frames are returned as 0 Hz, as pyworld does. Frame timing starts
at the first analysis window, so the number of frames can differ by a few
from pyworld; callers already resize F0 to the target length.
"""

import numpy as np
import parselmouth


def harvest(x, fs, f0_floor=50.0, f0_ceil=1100.0, frame_period=10.0):
    """Estimate F0 per frame. Returns (f0, t), like ``pyworld.harvest``."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    sound = parselmouth.Sound(x, sampling_frequency=float(fs))
    pitch = sound.to_pitch_ac(
        time_step=float(frame_period) / 1000.0,
        pitch_floor=float(f0_floor),
        pitch_ceiling=float(f0_ceil),
    )
    f0 = np.asarray(pitch.selected_array["frequency"], dtype=np.float64)
    t = np.asarray(pitch.xs(), dtype=np.float64)
    return f0, t


def dio(x, fs, f0_floor=50.0, f0_ceil=1100.0, frame_period=10.0):
    """Same interface as ``pyworld.dio``. Uses the same estimator as ``harvest``."""
    return harvest(x, fs, f0_floor=f0_floor, f0_ceil=f0_ceil, frame_period=frame_period)


def stonemask(x, f0, t, fs):
    """Refine F0 estimates. Returns F0 unchanged: the estimator above is already refined."""
    return np.asarray(f0, dtype=np.float64).copy()
