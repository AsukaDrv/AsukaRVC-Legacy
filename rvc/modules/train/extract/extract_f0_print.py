"""Extract F0 for training on CPU, or on GPU for FCPE, with one process per part.

Usage (started by the training UI):
    python extract_f0_print.py <exp_dir> <n_processes> <f0_method>

f0_method is "rmvpe" or "fcpe". Output per audio file:
    <exp_dir>/2a_f0/<name>.npy       coarse F0 bins (1..255)
    <exp_dir>/2b-f0nsf/<name>.npy    raw F0 in Hz
"""

import logging
import os
import sys
import traceback
from multiprocessing import Process

import numpy as np
import torch

now_dir = os.getcwd()
sys.path.append(now_dir)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")))  # repo root, so `import rvc` works from any cwd

from rvc.lib.audio import load_audio  # noqa: E402
from rvc.lib.f0 import HOP_SIZE, FCPEExtractor, RMVPEExtractor, normalize_method, resize_f0  # noqa: E402

logging.getLogger("numba").setLevel(logging.WARNING)


class FeatureInput:
    def __init__(self, exp_dir, samplerate=16000, hop_size=HOP_SIZE):
        self.exp_dir = exp_dir
        self.fs = samplerate
        self.hop = hop_size
        self.f0_bin = 256
        self.f0_max = 1100.0
        self.f0_min = 50.0
        self.f0_mel_min = 1127 * np.log(1 + self.f0_min / 700)
        self.f0_mel_max = 1127 * np.log(1 + self.f0_max / 700)
        self.extractors = {}

    def printt(self, message):
        print(message)
        with open(os.path.join(self.exp_dir, "extract_f0_feature.log"), "a", encoding="utf-8") as f:
            f.write("%s\n" % message)

    def get_extractor(self, method):
        if method not in self.extractors:
            if method == "rmvpe":
                self.extractors[method] = RMVPEExtractor(
                    os.path.join("assets", "rmvpe", "rmvpe.pt"), device="cpu", is_half=False
                )
            else:
                device = "cuda:0" if torch.cuda.is_available() else "cpu"
                self.extractors[method] = FCPEExtractor(device)
        return self.extractors[method]

    def compute_f0(self, path, f0_method):
        x = load_audio(path, self.fs)
        f0 = self.get_extractor(f0_method).compute(x)
        return resize_f0(f0, x.shape[0] // self.hop + 1)

    def coarse_f0(self, f0):
        f0_mel = 1127 * np.log(1 + f0 / 700)
        f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - self.f0_mel_min) * (self.f0_bin - 2) / (
            self.f0_mel_max - self.f0_mel_min
        ) + 1

        # use 0 or 1
        f0_mel[f0_mel <= 1] = 1
        f0_mel[f0_mel > self.f0_bin - 1] = self.f0_bin - 1
        f0_coarse = np.rint(f0_mel).astype(int)
        assert f0_coarse.max() <= 255 and f0_coarse.min() >= 1, (
            f0_coarse.max(),
            f0_coarse.min(),
        )
        return f0_coarse

    def go(self, paths, f0_method):
        if len(paths) == 0:
            self.printt("no-f0-todo")
            return
        self.printt("todo-f0-%s" % len(paths))
        n = max(len(paths) // 5, 1)  # print at most 5 progress lines per process
        for idx, (inp_path, opt_path1, opt_path2) in enumerate(paths):
            try:
                if idx % n == 0:
                    self.printt("f0ing,now-%s,all-%s,-%s" % (idx, len(paths), inp_path))
                if os.path.exists(opt_path1 + ".npy") and os.path.exists(opt_path2 + ".npy"):
                    continue
                featur_pit = self.compute_f0(inp_path, f0_method)
                np.save(opt_path2, featur_pit, allow_pickle=False)  # nsf
                coarse_pit = self.coarse_f0(featur_pit)
                np.save(opt_path1, coarse_pit, allow_pickle=False)  # ori
            except Exception:
                self.printt("f0fail-%s-%s-%s" % (idx, inp_path, traceback.format_exc()))


def main():
    exp_dir = sys.argv[1]
    n_p = int(sys.argv[2])
    f0method = normalize_method(sys.argv[3])

    feature_input = FeatureInput(exp_dir)
    feature_input.printt(" ".join(sys.argv))

    paths = []
    inp_root = os.path.join(exp_dir, "1_16k_wavs")
    opt_root1 = os.path.join(exp_dir, "2a_f0")
    opt_root2 = os.path.join(exp_dir, "2b-f0nsf")
    os.makedirs(opt_root1, exist_ok=True)
    os.makedirs(opt_root2, exist_ok=True)
    for name in sorted(os.listdir(inp_root)):
        inp_path = os.path.join(inp_root, name)
        if "spec" in inp_path:
            continue
        paths.append([inp_path, os.path.join(opt_root1, name), os.path.join(opt_root2, name)])

    ps = []
    for i in range(n_p):
        p = Process(target=feature_input.go, args=(paths[i::n_p], f0method))
        ps.append(p)
        p.start()
    for p in ps:
        p.join()


if __name__ == "__main__":
    main()
