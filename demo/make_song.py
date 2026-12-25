"""Makes a short Bangla spoken song for the demo: an open voice reads invented lines over generated music.
    python demo/make_song.py MODELS_FOLDER OUT.wav        Credit: MASHWOOD CREATIONS"""
import sys
import numpy as np, sherpa_onnx as S, soundfile as sf
M, OUT = sys.argv[1:3]; V = M + "/vits-coqui-bn-custom_female/"; SR = 44100; BPM = 96; beat = 60 / BPM; BEATS = 52; N = int((BEATS * beat + 1) * SR)
LINES = ["নদীর ঘাটে নৌকা ভাসে", "হাটের পথে রঙিন চুড়ি", "মেঘের দেশে যাব আমি", "আমার সোনার গ্রাম খানি", "আকাশে ওড়ে লাল ঘুড়ি"]
tts = S.OfflineTts(S.OfflineTtsConfig(model=S.OfflineTtsModelConfig(vits=S.OfflineTtsVitsModelConfig(model=V + "model.onnx", tokens=V + "tokens.txt", lexicon=""), num_threads=2)))
f = lambda m: 440 * 2 ** ((m - 69) / 12); band = np.zeros(N); voice = np.zeros(N)
def note(at, d, m, amp, soft):
    a = int(at * SR); n = min(int(d * SR), N - a)
    if n > 0: t = np.arange(n) / SR; band[a:a + n] += amp * sum(np.sin(2 * np.pi * f(m) * k * t) / k ** 1.4 for k in range(1, 4 if soft else 8)) * np.exp(-t * (2 if soft else 3.4)) * np.minimum(1, t / .006)
for b in range(BEATS):
    r = [50, 50, 45, 50][(b // 8) % 4]
    for k in (0,): note((b + k / 2) * beat, 1, r + [12, 19, 24, 27, 24, 19, 15, 19][b % 8], .05, False)
    if b % 4 == 0: note(b * beat, 1.4, r - 12, .12, True)
    a = int(b * beat * SR); t = np.arange(int(.2 * SR)) / SR; band[a:a + len(t)] += (.5 if b % 2 == 0 else .3) * np.sin(2 * np.pi * (50 * t + 8 * (1 - np.exp(-t * 30)))) * np.exp(-t * 16) + .1 * np.random.default_rng(b).normal(size=len(t)) * np.exp(-t * 70)
for i, s in enumerate(LINES):
    g = tts.generate(s + "।", sid=0, speed=.85); x = np.array(g.samples); x = np.interp(np.arange(int(len(x) * SR / g.sample_rate)) * g.sample_rate / SR, np.arange(len(x)), x); x *= .8 / max(.01, np.abs(x).max()); a = int((6 + i * 8) * beat * SR); voice[a:a + len(x)] += x[:N - a]
sf.write(OUT, np.stack([band * .55 + voice, band * .55 + voice], 1) * .85, SR, subtype="PCM_16"); print(OUT, round(N / SR, 1), "seconds")
