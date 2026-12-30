"""Starts the real engine and its page with a small open Bangla listening model, so it can be filmed on a machine without a graphics card.
    python demo/serve.py MODELS_FOLDER [PORT]        Credit: MASHWOOD CREATIONS
The model is sherpa-onnx-streaming-zipformer-bn-vosk-2026-02-09 from the k2-fsa/sherpa-onnx releases. It is far smaller than the
models the engine picks on a normal computer, so expect more slips than usual."""
import glob, sys, time
import numpy as np, sherpa_onnx as S, uvicorn
from mash_mix import model_plan
from mash_mix.backends.asr import sherpa_onnx as base
from mash_mix.backends.registry import register_stt
from mash_mix.types import Segment, Transcription
D = glob.glob(sys.argv[1] + "/sherpa-onnx-streaming-zipformer-bn*/")[0]
@register_stt("sherpa-onnx")
class Streaming(base.SherpaOnnxSTTBackend):
    def load(self, model=None, **kw):
        if not self._loaded: self._r = S.OnlineRecognizer.from_transducer(tokens=D + "tokens.txt", encoder=D + "encoder.onnx", decoder=D + "decoder.onnx", joiner=D + "joiner.onnx", num_threads=2, enable_endpoint_detection=True, rule1_min_trailing_silence=1.2, rule2_min_trailing_silence=.7); self._loaded = True; self._model_id = "sherpa-onnx Bangla zipformer"
    def transcribe(self, audio, sample_rate, *, language=None, **kw):
        self.load(); t0 = time.perf_counter(); x = base._prepare_audio(audio, sample_rate); x = np.concatenate([x, np.zeros(sample_rate, "float32")]); s = self._r.create_stream(); out, step, base_t = [], sample_rate // 5, 0.0
        for i in range(0, len(x), step):
            s.accept_waveform(sample_rate, x[i:i + step])
            while self._r.is_ready(s): self._r.decode_stream(s)
            if self._r.is_endpoint(s) or i + step >= len(x):
                text = self._r.get_result(s).strip(); ts = self._r.timestamps(s)
                if text and ts: out.append(Segment(start=base_t + ts[0], end=base_t + ts[-1] + .4, text=text, words=[]))
                self._r.reset(s); base_t = (i + step) / sample_rate
        return Transcription(text=" ".join(g.text for g in out), language=language or "bn-BD", duration=len(audio) / sample_rate, segments=out, backend=self.name, model=self._model_id, elapsed=time.perf_counter() - t0, meta={})
model_plan.plan_for = lambda *a, **k: [model_plan.Candidate("sherpa-onnx", D, "Bangla zipformer, small")]

if __name__ == "__main__":
    if sys.argv[2:3] == ["--cli"]: from mash_mix.cli import main; sys.exit(main(sys.argv[3:]))   # any mash-mix command with the same small model
    uvicorn.run("mash_mix.server.app:app", host="127.0.0.1", port=int(sys.argv[2]) if len(sys.argv) > 2 else 8000, log_level="warning")
