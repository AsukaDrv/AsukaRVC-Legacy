import soundfile

from rvc.lib.infer_pack.onnx_inference import OnnxRVC

hop_size = 512
sampling_rate = 40000  # sample rate
f0_up_key = 0  # pitch shift
sid = 0  # speaker ID
f0_method = "rmvpe"  # F0 extraction: "rmvpe" or "fcpe"
model_path = "ShirohaRVC.onnx"  # full model path
vec_name = (
    "vec-256-layer-9"  # auto-expanded to f"pretrained/{vec_name}.onnx"; needs the ONNX vec model
)
wav_path = "123.wav"  # input path or BytesIO instance
out_path = "out.wav"  # output path or BytesIO instance

model = OnnxRVC(
    model_path, vec_path=vec_name, sr=sampling_rate, hop_size=hop_size, device="cuda"
)

audio = model.inference(wav_path, sid, f0_method=f0_method, f0_up_key=f0_up_key)

soundfile.write(out_path, audio, sampling_rate)
