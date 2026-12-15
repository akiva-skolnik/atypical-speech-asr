"""Mild, realistic audio augmentation for a personal ASR, and a listening page to check it doesn't distort the speaker's voice.

The effects simulate other channels, not another speaker: phone-mic EQ, a small room, WhatsApp-like Opus, narrowband
(calls), quiet background noise, level and speed. There's deliberately no pitch shift and no masking: her timing and
pronunciation are the signal.

Library use (16 kHz mono float32 in, same out):
    from augment import augment, EFFECTS
    y = augment(x, rng)              # random mild chain (each effect with its own probability)
    y = EFFECTS["opus"](x, rng)      # one effect

Listening page:
    python tools/augment.py --dataset <dataset>/dataset.jsonl --audio-root <dataset> --out <dir> [--n 6]
Noise: pass --noise-dir <dir of real noise wavs> (e.g. MUSAN noise/) to use real noise; without it, coloured noise.
"""
import argparse
import glob
import html
import json
import os
import random
import shutil
import subprocess
import tempfile

import numpy as np
import soundfile as sf
from scipy import signal

SR = 16000
NOISE_FILES: list = []


def _rms(x):
    return float(np.sqrt(np.mean(x ** 2) + 1e-12))


def _fit(y, n):
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def phone_eq(x, rng):
    """Small phone mic: less low end (high-pass ~120-250 Hz), a gentle presence bump, top rolled off at 5-7 kHz."""
    hp = rng.uniform(120, 250)
    lp = rng.uniform(5000, 7000)
    y = signal.sosfilt(signal.butter(2, hp, "highpass", fs=SR, output="sos"), x)
    y = signal.sosfilt(signal.butter(4, lp, "lowpass", fs=SR, output="sos"), y)
    # +2..4 dB around 2-3 kHz (peaking filter)
    f0, gain_db, q = rng.uniform(2000, 3000), rng.uniform(2, 4), 1.0
    a = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / SR
    alpha = np.sin(w0) / (2 * q)
    b = [1 + alpha * a, -2 * np.cos(w0), 1 - alpha * a]
    den = [1 + alpha / a, -2 * np.cos(w0), 1 - alpha / a]
    y = signal.lfilter(b, den, y)
    return (y * _rms(x) / _rms(y)).astype(np.float32)


def room(x, rng):
    """Small room: synthetic exponentially decaying impulse response, RT60 0.15-0.4 s, mostly dry."""
    rt60 = rng.uniform(0.15, 0.4)
    n = int(rt60 * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    ir[: int(0.002 * SR)] = 0
    ir /= np.sqrt(np.sum(ir ** 2))
    wet = signal.fftconvolve(x, ir)[: len(x)]
    mix = rng.uniform(0.15, 0.35)
    y = (1 - mix) * x + mix * wet * _rms(x) / (_rms(wet) + 1e-9)
    return y.astype(np.float32)


def _ffmpeg_roundtrip(x, enc_args, ext):
    with tempfile.TemporaryDirectory() as d:
        a, b, c = os.path.join(d, "a.wav"), os.path.join(d, "b" + ext), os.path.join(d, "c.wav")
        sf.write(a, x, SR)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", a, *enc_args, b], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", b, "-ar", str(SR), "-ac", "1", c], check=True)
        y, _ = sf.read(c, dtype="float32")
    return _fit(y, len(x))


def opus(x, rng):
    """WhatsApp-like Opus voice note at 12-24 kbps."""
    kbps = int(rng.choice([12, 16, 20, 24]))
    return _ffmpeg_roundtrip(x, ["-c:a", "libopus", "-b:a", f"{kbps}k", "-application", "voip"], ".ogg")


def narrowband(x, rng):
    """Phone-call band (300-3400 Hz at 8 kHz), like the WhatsApp-call clips."""
    y = signal.resample_poly(x, 1, 2)
    y = signal.sosfilt(signal.butter(4, [300, 3400], "bandpass", fs=8000, output="sos"), y)
    y = signal.resample_poly(y, 2, 1)
    return _fit(y, len(x)).astype(np.float32)


def _noise(n, rng):
    if NOISE_FILES:
        f = NOISE_FILES[rng.integers(len(NOISE_FILES))]
        z, sr = sf.read(f, dtype="float32", always_2d=True)
        z = z.mean(1)
        if sr != SR:
            z = signal.resample_poly(z, SR, sr)
        if len(z) < n:
            z = np.tile(z, n // len(z) + 1)
        s = rng.integers(0, len(z) - n + 1)
        return z[s: s + n]
    # coloured noise: pink (1/f) or brown-ish, a stand-in for room / street hum
    w = rng.standard_normal(n)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1 / SR)
    f[0] = f[1]
    spec /= f ** (rng.choice([0.5, 0.8]))
    return np.fft.irfft(spec, n).astype(np.float32)


def noise(x, rng):
    """Quiet background noise, SNR 15-30 dB (never other people's speech)."""
    snr = rng.uniform(15, 30)
    z = _noise(len(x), rng)
    z *= _rms(x) / (_rms(z) * 10 ** (snr / 20))
    return (x + z).astype(np.float32)


def gain(x, rng):
    """Level change of -6..+6 dB, without clipping."""
    y = x * 10 ** (rng.uniform(-6, 6) / 20)
    peak = np.max(np.abs(y)) + 1e-9
    return (y / peak * 0.99 if peak > 0.99 else y).astype(np.float32)


def speed(x, rng):
    """Speed 0.9-1.1 (changes tempo and pitch slightly, like NeMo's speed perturbation)."""
    s = rng.uniform(0.9, 1.1)
    n = int(round(len(x) / s))
    return signal.resample(x, n).astype(np.float32)


EFFECTS = {"phone_eq": phone_eq, "room": room, "opus": opus, "narrowband": narrowband,
           "noise": noise, "gain": gain, "speed": speed}
# Probability of each effect in a training chain. Order matters: acoustics first, then the channel/codec.
CHAIN = [("speed", 0.3), ("room", 0.2), ("noise", 0.3), ("phone_eq", 0.3), ("gain", 0.3),
         ("narrowband", 0.05), ("opus", 0.3)]


def augment(x, rng, chain=CHAIN):
    for name, p in chain:
        if rng.random() < p:
            x = EFFECTS[name](x, rng)
    return x


def load16k(path):
    """Any audio (incl. .opus) -> 16 kHz mono float32."""
    try:
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(1)
    except Exception:
        with tempfile.TemporaryDirectory() as d:
            w = os.path.join(d, "x.wav")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-ar", str(SR), "-ac", "1", w], check=True)
            x, sr = sf.read(w, dtype="float32")
    if sr != SR:
        x = signal.resample_poly(x, SR, sr).astype(np.float32)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--audio-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=6, help="clips (half phone_1, half WhatsApp voice notes)")
    ap.add_argument("--noise-dir")
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    if a.noise_dir:
        NOISE_FILES.extend(glob.glob(os.path.join(a.noise_dir, "**", "*.wav"), recursive=True))

    rows = [json.loads(l) for l in open(a.dataset, encoding="utf-8")]
    pick = random.Random(a.seed)
    ok = lambda r, tops: r["audio"].split("/")[0] in tops and 2.0 <= r.get("duration", 0) <= 8.0
    phone = [r for r in rows if ok(r, {"phone_1"})]
    wa = [r for r in rows if ok(r, {"whatsapp_5", "whatsapp_6", "whatsapp_7"})]
    clips = pick.sample(phone, a.n // 2) + pick.sample(wa, a.n - a.n // 2)

    os.makedirs(os.path.join(a.out, "wav"), exist_ok=True)
    cols = ["original"] + list(EFFECTS) + ["chain"]
    rng = np.random.default_rng(a.seed)
    body = []
    for i, r in enumerate(clips):
        x = load16k(os.path.join(a.audio_root, r["audio"]))
        peak = np.max(np.abs(x)) + 1e-9
        cells = []
        for c in cols:
            if c == "original":
                y, note = x, ""
            elif c == "chain":
                y = x
                used = [n for n, p in CHAIN if rng.random() < max(p, 0.5)]  # a busier chain than training, to hear the worst case
                for n in used:
                    y = EFFECTS[n](y, rng)
                note = "+".join(used)
            else:
                y, note = EFFECTS[c](x, rng), ""
            y = y / max(1.0, np.max(np.abs(y)) / 0.99) if np.max(np.abs(y)) > 0.99 else y
            name = f"{i:02d}_{c}.wav"
            sf.write(os.path.join(a.out, "wav", name), y, SR)
            snr = "" if c == "original" else f"{10 * np.log10(_rms(x) ** 2 / (_rms(_fit(y, len(x)) - x) ** 2 + 1e-12)):.0f} dB"
            cells.append(f'<td><audio controls preload="none" src="wav/{name}"></audio>'
                         f'<div class="m">{html.escape(note)} {snr}</div></td>')
        src = r["audio"].split("/")[0]
        body.append(f'<tr><th><div class="t">{html.escape(r["sentence"])}</div><div class="m">{src} · '
                    f'{r.get("duration", 0):.1f} s</div></th>{"".join(cells)}</tr>')
    head = "".join(f"<th>{c}</th>" for c in ["clip"] + cols)
    desc = "".join(f"<li><b>{n}</b>: {html.escape((f.__doc__ or '').strip())}</li>" for n, f in EFFECTS.items())
    page = f"""<!doctype html><html lang="he"><head><meta charset="utf-8"><title>Augmentation check</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{{font-family:system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}}
table{{border-collapse:collapse}}td,th{{border:1px solid #ddd;padding:6px;vertical-align:top;background:#fff}}
th{{font-weight:600;font-size:13px}}audio{{width:150px;height:32px}}.t{{direction:rtl;font-size:15px;max-width:220px}}
.m{{color:#777;font-size:11px;font-weight:400}}.wrap{{overflow-x:auto}}</style></head><body>
<h1>Augmentation check</h1>
<p>Does any column sound like a different person, or garbled? Each effect is applied alone (at a random strength in its
training range); <b>chain</b> stacks several, more than training usually would. The number under each player is how
far it is from the original (higher = closer). Noise: {"real files" if NOISE_FILES else "synthetic coloured noise (MUSAN on the instance)"}.</p>
<ul>{desc}</ul><div class="wrap"><table><tr>{head}</tr>{"".join(body)}</table></div></body></html>"""
    open(os.path.join(a.out, "index.html"), "w", encoding="utf-8").write(page)
    print("wrote", os.path.join(a.out, "index.html"), f"({len(clips)} clips x {len(cols)} versions)")


if __name__ == "__main__":
    main()
