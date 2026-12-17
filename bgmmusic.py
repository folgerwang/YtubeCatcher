"""Local AI BGM music generator (Meta MusicGen Stereo) and video/audio mixer for YtubeCatcher.

Tailored for soccer / sports highlight clips (plus custom text prompts), running locally on CUDA
(or CPU) via HuggingFace `transformers` with zero gated tokens required.

Run directly as a child process (keeps GPU VRAM isolated and freed immediately on exit):
    python bgmmusic.py --preset stadium --duration 15 --dst bgm.wav [--model small] [--seed 42]
Progress goes to stdout as lines "P <fraction> <text>".
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
import random
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_CACHE = os.path.join(HERE, "models", "musicgen")

MODELS = {
    # key: (label, huggingface repo id)
    "small": ("MusicGen Stereo Small (fast, ~1.2 GB)", "facebook/musicgen-stereo-small"),
    "medium": ("MusicGen Stereo Medium (richer, ~4.1 GB)", "facebook/musicgen-stereo-medium"),
}

PRESETS = {
    # key: (short label, detailed instrumental prompt)
    "stadium": (
        "Soccer: Stadium Anthem",
        "epic soccer stadium highlight anthem, soaring brass fanfare, driving rock drums, "
        "energetic electric guitar riff, triumphant sports broadcast instrumental, high energy, no vocals",
    ),
    "goal_edm": (
        "Soccer: Goal Hype (EDM)",
        "high energy electronic dance sports highlight music, punchy bass drop, euphoric synth lead, "
        "crisp snare build-up, modern football compilation instrumental, 128 bpm, no vocals",
    ),
    "slowmo_epic": (
        "Soccer: Slow-Mo Epic",
        "cinematic slow motion sports highlight orchestral music, deep taiko percussion, "
        "sweeping emotional strings, heroic brass swell, dramatic football goal replay instrumental, no vocals",
    ),
    "brazil": (
        "Soccer: Freestyle / Samba",
        "upbeat Brazilian samba funk football skills music, groovy percussion, catchy electric guitar lick, "
        "punchy bassline, sunny soccer tricks highlight instrumental, 118 bpm, no vocals",
    ),
    "champions": (
        "Soccer: Champions Final",
        "grand heroic orchestral football championship anthem, majestic French horns, powerful timpani drums, "
        "soaring violins, stadium final atmosphere, triumphant instrumental, no vocals",
    ),
    "hiphop": (
        "Soccer: Street / Hip-Hop",
        "hard hitting energetic sports highlight hip hop beat, punchy 808 bass, crisp trap hi-hats, "
        "brass stabs, confident football skills montage instrumental, no vocals",
    ),
    "custom": (
        "Custom prompt...",
        "",
    ),
}

PRESET_ORDER = ("stadium", "goal_edm", "slowmo_epic", "brazil", "champions", "hiphop", "custom")


def _no_window() -> dict:
    return {"creationflags": 0x08000000} if os.name == "nt" else {}


def musicgen_available() -> bool:
    """True when PyTorch and HuggingFace transformers are installed."""
    return bool(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"))


def _normalize_audio(arr, target_rms_db: float = -14.0, max_peak: float = 0.89):
    """Normalize stereo float32 array to pleasant broadcast loudness without digital clipping."""
    import numpy as np
    arr = np.asarray(arr, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    rms = float(np.sqrt(np.mean(arr ** 2)) + 1e-9)
    target_rms = 10.0 ** (target_rms_db / 20.0)
    gain = min(target_rms / rms, 4.0)
    arr = arr * gain
    peak = float(np.max(np.abs(arr)) + 1e-9)
    if peak > max_peak:
        arr = arr * (max_peak / peak)
    return np.clip(arr, -0.99, 0.99)


def _apply_fades(arr, sr: int, fade_in: float = 0.25, fade_out: float = 1.0):
    """Apply smooth cosine fade-in / fade-out to a (samples, channels) array."""
    import numpy as np
    n = arr.shape[0]
    out = arr.copy()
    fi = min(int(fade_in * sr), n // 3)
    if fi > 1:
        t = np.linspace(0.0, math.pi * 0.5, fi, dtype=np.float32)
        out[:fi] *= np.sin(t)[:, None]
    fo = min(int(fade_out * sr), n // 2)
    if fo > 1:
        t = np.linspace(0.0, math.pi * 0.5, fo, dtype=np.float32)
        out[-fo:] *= np.cos(t)[:, None]
    return out


def _crossfade_concat(chunks: list, sr: int, xfade_sec: float = 2.5):
    """Join stereo chunks with equal-power cosine crossfades."""
    import numpy as np
    if not chunks:
        return np.zeros((sr, 2), dtype=np.float32)
    out = chunks[0].copy()
    xf = int(xfade_sec * sr)
    for nxt in chunks[1:]:
        ov = min(xf, out.shape[0] // 3, nxt.shape[0] // 3)
        if ov < 8:
            out = np.concatenate([out, nxt], axis=0)
            continue
        t = np.linspace(0.0, math.pi * 0.5, ov, dtype=np.float32)[:, None]
        blend = out[-ov:] * np.cos(t) + nxt[:ov] * np.sin(t)
        out = np.concatenate([out[:-ov], blend, nxt[ov:]], axis=0)
    return out


def _extract_stereo(audio_tensor):
    """Convert MusicGen output tensor to float32 (samples, 2) numpy array."""
    import numpy as np
    a = audio_tensor.float().cpu().numpy()
    if a.ndim == 3:
        if a.shape[0] == 1 and a.shape[1] == 2:
            a = a[0].T
        elif a.shape[0] == 2 and a.shape[1] == 1:
            a = a[:, 0, :].T
        elif a.shape[0] == 1 and a.shape[1] == 1:
            m = a[0, 0]
            a = np.stack([m, m], axis=1)
        else:
            a = a[0].T
    elif a.ndim == 2:
        a = a.T if a.shape[0] <= 2 else a
    else:
        a = np.stack([a, a], axis=1)
    if a.shape[1] == 1:
        a = np.repeat(a, 2, axis=1)
    return a[:, :2].astype(np.float32)


def generate_bgm(prompt: str, duration: float, dst_wav: str, model_key: str = "small",
                 seed: int | None = None, guidance_scale: float = 3.2,
                 log=print, progress=lambda frac, text: None) -> str:
    """Generate a stereo AI BGM track for `prompt` of length `duration` seconds -> 16-bit PCM WAV."""
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import AutoProcessor, LogitsProcessor, LogitsProcessorList, MusicgenForConditionalGeneration

    duration = max(2.0, min(600.0, float(duration)))
    label, repo = MODELS.get(model_key, MODELS["small"])
    os.makedirs(MODEL_CACHE, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(dst_wav)), exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    progress(0.03, f"Loading {label} (first time downloads model)...")
    log(f"AI BGM: loading {repo} on {dev.type.upper()}...")

    proc = AutoProcessor.from_pretrained(repo, cache_dir=MODEL_CACHE)
    model = MusicgenForConditionalGeneration.from_pretrained(repo, cache_dir=MODEL_CACHE, dtype=dtype)
    model = model.to(dev).eval()

    sr = int(getattr(model.config.audio_encoder, "sampling_rate", 32000))
    fr = float(getattr(model.config.audio_encoder, "frame_rate", 50.0))

    if seed is None:
        seed = random.randint(1, 2_000_000_000)

    # Generate up to 26s per coherent MusicGen pass; for longer clips, generate up to 3 variations
    # and crossfade-tile seamlessly to exact target duration.
    max_chunk_sec = 26.0
    xfade_sec = 2.5
    if duration <= max_chunk_sec:
        chunk_durs = [duration + 0.4]
    else:
        n_unique = min(3, max(2, int(math.ceil(duration / (max_chunk_sec - xfade_sec)))))
        chunk_durs = [22.0] * n_unique

    total_tokens = sum(int(round(d * fr)) for d in chunk_durs)
    done_tokens = [0]

    class _TokenProgress(LogitsProcessor):
        def __call__(self, input_ids, scores):
            done_tokens[0] += 1
            if done_tokens[0] == 1 or done_tokens[0] % 15 == 0 or done_tokens[0] >= total_tokens:
                f_ = min(0.95, 0.08 + 0.87 * (done_tokens[0] / max(1, total_tokens)))
                sec_done = min(duration, done_tokens[0] / fr)
                sec_tot = min(duration, total_tokens / fr)
                progress(f_, f"Composing AI BGM {sec_done:.1f}s / {sec_tot:.1f}s...")
            return scores

    inputs = proc(text=[prompt], padding=True, return_tensors="pt").to(dev)
    chunks = []
    progress(0.08, f"Composing {duration:.0f}s AI BGM...")
    for ci, cdur in enumerate(chunk_durs):
        torch.manual_seed(seed + ci * 9973)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(seed + ci * 9973)
        n_tok = max(64, min(1450, int(round(cdur * fr))))
        with torch.inference_mode():
            audio = model.generate(
                **inputs,
                do_sample=True,
                guidance_scale=guidance_scale,
                max_new_tokens=n_tok,
                logits_processor=LogitsProcessorList([_TokenProgress()]),
            )
        chunks.append(_extract_stereo(audio))

    # Stitch chunks and extend via equal-power crossfade if duration > generated variations
    assembled = _crossfade_concat(chunks, sr, xfade_sec=xfade_sec)
    target_samples = int(round(duration * sr))
    if assembled.shape[0] < target_samples:
        pool = list(chunks)
        idx = 0
        while assembled.shape[0] < target_samples:
            assembled = _crossfade_concat([assembled, pool[idx % len(pool)]], sr, xfade_sec=xfade_sec)
            idx += 1
    assembled = assembled[:target_samples]
    assembled = _normalize_audio(assembled, target_rms_db=-14.0, max_peak=0.89)
    assembled = _apply_fades(assembled, sr, fade_in=0.25, fade_out=min(1.4, duration * 0.18))

    # Save 16-bit PCM WAV (universally playable by winsound, mpv, ffmpeg)
    pcm16 = np.clip(np.round(assembled * 32767.0), -32768, 32767).astype(np.int16)
    sf.write(dst_wav, pcm16, sr, subtype="PCM_16")
    progress(1.0, f"AI BGM ready ({duration:.1f}s)")
    log(f"AI BGM saved: {dst_wav} ({duration:.1f}s @ {sr} Hz stereo, seed={seed})")
    return dst_wav


def _probe_video(ffmpeg: str, path: str) -> tuple[float, bool]:
    """Return (duration_sec, has_audio_stream) for a media file."""
    r = subprocess.run([ffmpeg, "-hide_banner", "-i", path], capture_output=True, stdin=subprocess.DEVNULL,
                       **_no_window())
    err = r.stderr.decode("utf-8", "replace")
    dm = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", err)
    dur = (int(dm.group(1)) * 3600 + int(dm.group(2)) * 60 + float(dm.group(3))) if dm else 0.0
    has_audio = bool(re.search(r"Stream #\d+:\d+.*Audio:", err))
    return dur, has_audio


def fit_bgm_wav(bgm_wav: str, target_dur: float, out_wav: str,
                fade_in: float = 0.25, fade_out: float = 1.2) -> str:
    """Trim or smoothly crossfade-loop `bgm_wav` to exact `target_dur` seconds with clean fades."""
    import numpy as np
    import soundfile as sf

    data, sr = sf.read(bgm_wav, dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    else:
        data = data[:, :2]
    target_n = max(1, int(round(target_dur * sr)))
    if data.shape[0] < target_n:
        # Crossfade-loop cleanly without audible seams
        out = data.copy()
        while out.shape[0] < target_n:
            out = _crossfade_concat([out, data], sr, xfade_sec=min(2.5, data.shape[0] / sr * 0.25))
        data = out[:target_n]
    else:
        data = data[:target_n]
    data = _apply_fades(data, sr, fade_in=fade_in, fade_out=min(fade_out, target_dur * 0.2))
    pcm16 = np.clip(np.round(data * 32767.0), -32768, 32767).astype(np.int16)
    sf.write(out_wav, pcm16, sr, subtype="PCM_16")
    return out_wav


def mix_bgm_onto_video(video_mp4: str, bgm_wav: str, dst_mp4: str, ffmpeg: str,
                       music_vol: int = 50, orig_vol: int = 80) -> str:
    """Losslessly copy video stream from `video_mp4` while mixing `bgm_wav` with original audio."""
    dur, has_audio = _probe_video(ffmpeg, video_mp4)
    if dur <= 0.05:
        dur = 10.0
    m_gain = max(0.0, float(music_vol) / 100.0)
    o_gain = max(0.0, float(orig_vol) / 100.0)
    fit_wav = dst_mp4 + ".bgmfit.wav"
    try:
        fit_bgm_wav(bgm_wav, dur, fit_wav, fade_in=0.3, fade_out=min(1.4, dur * 0.18))
        if not has_audio or o_gain <= 0.001:
            fc = f"[1:a]aresample=48000,volume={m_gain:.4f},alimiter=limit=0.95[aout]"
        else:
            fc = (f"[0:a]aresample=48000,aformat=channel_layouts=stereo,volume={o_gain:.4f}[a0];"
                  f"[1:a]aresample=48000,aformat=channel_layouts=stereo,volume={m_gain:.4f}[a1];"
                  f"[a0][a1]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[aout]")
        r = subprocess.run([
            ffmpeg, "-v", "error", "-y",
            "-i", video_mp4, "-i", fit_wav,
            "-filter_complex", fc,
            "-map", "0:v:0", "-map", "[aout]",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart", dst_mp4,
        ], stdin=subprocess.DEVNULL, capture_output=True, **_no_window())
        if r.returncode != 0:
            raise RuntimeError("BGM video mix failed: " + r.stderr.decode("utf-8", "replace")[-350:])
        return dst_mp4
    finally:
        try:
            os.remove(fit_wav)
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser(description="Generate local AI soccer/highlight BGM music with MusicGen Stereo")
    ap.add_argument("--dst", required=True, help="Output WAV file path")
    ap.add_argument("--preset", default="stadium", choices=sorted(PRESETS))
    ap.add_argument("--prompt", default="", help="Custom prompt (overrides preset when non-empty)")
    ap.add_argument("--duration", type=float, default=15.0, help="Track duration in seconds")
    ap.add_argument("--model", default="small", choices=sorted(MODELS))
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    prompt = a.prompt.strip() or PRESETS.get(a.preset, PRESETS["stadium"])[1]
    if not prompt:
        prompt = PRESETS["stadium"][1]
    generate_bgm(
        prompt=prompt,
        duration=a.duration,
        dst_wav=a.dst,
        model_key=a.model,
        seed=a.seed,
        log=lambda m: print("L " + m, flush=True),
        progress=lambda f, t: print(f"P {f:.4f} {t}", flush=True),
    )


if __name__ == "__main__":
    main()
