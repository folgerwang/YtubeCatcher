"""Multi-channel audio source separation & mixing engine for YtubeCatcher.

Splits a video or audio clip into independent sound-source channels:
  - Speech / Music / SFX                 (TIGER-DnR, 44.1 kHz stereo, PyTorch only)
  - Speakers + Music + SFX (2 or 3 spk)  (TIGER-DnR -> TIGER-speech or SepFormer)
  - 2 Speakers / 3 Speakers              (TIGER-speech 16 kHz / SepFormer 8 kHz, PyTorch only)
  - 4 Stems / 6 Stems (Music)            (Demucs htdemucs / htdemucs_6s, 44.1 kHz stereo)
  - Vocals / Instrumental                (BS-RoFormer via audio-separator, or Demucs fallback)

Each separation writes per-channel lossless WAVs plus a packed multi-channel
file (`mix.wav` / `mix.wv`) for instant zero-latency live Solo/Mute/Volume
mixing in mpv via `lavfi=[pan=stereo|...]`, and supports exporting separate
files per channel, a custom mixed audio/video file, or a multi-track MKA/MKV.
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import math
import os
import re
import subprocess
import tempfile
import threading
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")
OUT_SR = 44100

# Preset registry: key -> metadata dict
PRESETS: dict[str, dict] = {
    "persons": {
        "label": "By Person + Background Sound (AI)",
        "short": "By Person + Background",
        "channels": ["Person 1", "Person 2", "Background Sound"],
        "engine": "diarize_bgm",
        "by_person": True,
        "tip": "AI strips music/SFX/noise onto Background Sound AND continuously unmixes each person's voice into its own channel",
    },
    "persons_raw": {
        "label": "By Person + Noise Removal (Fast)",
        "short": "By Person (Fast)",
        "channels": ["Person 1", "Person 2", "Background Sound"],
        "engine": "diarize_raw",
        "by_person": True,
        "tip": "AI strips room noise/ambience and unmixes each person's voice without BGM separation (best for podcasts/meetings)",
    },
    "sources": {
        "label": "Speech · Music · SFX",
        "short": "Speech / Music / SFX",
        "channels": ["Speech", "Music", "SFX"],
        "engine": "tiger_dnr",
        "tip": "Separate soundtrack into Speech (dialogue), Music, and Sound Effects (TIGER-DnR, 44.1 kHz)",
    },
    "all": {
        "label": "2 Overlapping Speakers + Music + SFX",
        "short": "2 Overlap + BGM",
        "channels": ["Speaker 1", "Speaker 2", "Music", "SFX"],
        "engine": "tiger_all2",
        "tip": "Continuous 2-speaker unmixing plus Music and Sound Effects",
    },
    "speakers2": {
        "label": "2 Overlapping Speakers (Continuous)",
        "short": "2 Overlap",
        "channels": ["Speaker 1", "Speaker 2"],
        "engine": "tiger_speech",
        "tip": "Continuous 2-speaker separation for heavy nonstop overlap (TIGER-speech, 16 kHz)",
    },
    "speakers3": {
        "label": "3 Overlapping Speakers (Continuous)",
        "short": "3 Overlap",
        "channels": ["Speaker 1", "Speaker 2", "Speaker 3"],
        "engine": "sepformer3",
        "tip": "Continuous 3-speaker separation for heavy nonstop overlap (SepFormer, 8 kHz)",
    },
    "speakers3_all": {
        "label": "3 Overlapping Speakers + Music + SFX",
        "short": "3 Overlap + BGM",
        "channels": ["Speaker 1", "Speaker 2", "Speaker 3", "Music", "SFX"],
        "engine": "tiger_all3",
        "tip": "Continuous 3-speaker unmixing plus Music and Sound Effects",
    },
    "stems4": {
        "label": "4 Stems (Vocals · Drums · Bass · Other)",
        "short": "4 Stems",
        "channels": ["Vocals", "Drums", "Bass", "Other"],
        "engine": "demucs4",
        "tip": "Split music into Vocals, Drums, Bass, and Other (Demucs htdemucs)",
    },
    "stems6": {
        "label": "6 Stems (+ Guitar · Piano)",
        "short": "6 Stems",
        "channels": ["Vocals", "Drums", "Bass", "Guitar", "Piano", "Other"],
        "engine": "demucs6",
        "tip": "Split music into Vocals, Drums, Bass, Guitar, Piano, and Other (Demucs htdemucs_6s)",
    },
    "vocals2": {
        "label": "Vocals · Instrumental",
        "short": "Vocals / Music",
        "channels": ["Vocals", "Instrumental"],
        "engine": "vocals2",
        "tip": "Split audio into clean Vocals and Instrumental/BGM (BS-RoFormer or Demucs)",
    },
}
PRESET_ORDER = [
    "persons", "persons_raw", "sources", "all",
    "speakers2", "speakers3", "speakers3_all",
    "stems4", "stems6", "vocals2",
]

CHANNEL_COLORS: dict[str, str] = {
    "Person 1": "#38bdf8",
    "Person 2": "#f59e0b",
    "Person 3": "#a78bfa",
    "Person 4": "#f472b6",
    "Person 5": "#fb923c",
    "Person 6": "#2dd4bf",
    "Person 7": "#facc15",
    "Person 8": "#818cf8",
    "Locked Person": "#38bdf8",
    "Other Voices": "#f59e0b",
    "Background Sound": "#34d399",
    "Sounds": "#34d399",
    "Background": "#34d399",
    "Speech": "#38bdf8",
    "Vocals": "#38bdf8",
    "Speaker 1": "#38bdf8",
    "Speaker 2": "#f59e0b",
    "Speaker 3": "#a78bfa",
    "Music": "#34d399",
    "Instrumental": "#34d399",
    "SFX": "#fb7185",
    "Drums": "#60a5fa",
    "Bass": "#c084fc",
    "Guitar": "#fb923c",
    "Piano": "#f472b6",
    "Other": "#94a3b8",
}

_MODEL_URLS = {
    "tiger_speech": (
        os.path.join(MODEL_DIR, "tiger_speech.safetensors"),
        "https://huggingface.co/JusperLee/TIGER-speech/resolve/main/model.safetensors",
        "TIGER-speech (3.4 MB)",
    ),
    "tiger_dnr": (
        os.path.join(MODEL_DIR, "tiger_dnr.safetensors"),
        "https://huggingface.co/JusperLee/TIGER-DnR/resolve/main/model.safetensors",
        "TIGER-DnR (17 MB)",
    ),
    "sepformer3_dir": os.path.join(MODEL_DIR, "sepformer_3spk"),
    "sepformer3_base": "https://huggingface.co/speechbrain/sepformer-wsj03mix/resolve/main/",
}

_MODEL_CACHE: dict = {}
_CACHE_LOCK = threading.Lock()


class CancelledError(RuntimeError):
    """Raised when a running separation is cancelled by the user."""


def _no_window() -> dict:
    return {"creationflags": 0x08000000} if os.name == "nt" else {}


def _find_ffmpeg() -> str:
    import shutil
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def demucs_available() -> bool:
    return importlib.util.find_spec("torch") is not None and importlib.util.find_spec("demucs") is not None


def roformer_available() -> bool:
    return importlib.util.find_spec("torch") is not None and importlib.util.find_spec("audio_separator") is not None


def onnx_available() -> bool:
    return importlib.util.find_spec("onnxruntime") is not None


def is_person_preset(preset: str) -> bool:
    return bool(PRESETS.get(preset, {}).get("by_person"))


def preset_available(preset: str) -> tuple[bool, str]:
    """Return (ready, reason_if_not) for a preset key."""
    if preset not in PRESETS:
        return False, f"Unknown preset: {preset}"
    eng = PRESETS[preset]["engine"]
    if eng in ("diarize_raw", "diarize_bgm"):
        if not onnx_available():
            return False, "Needs onnxruntime (pip install onnxruntime or run install_vocals.bat)"
        if not torch_available():
            return False, "Needs PyTorch (run install_clearzoom.bat or install_vocals.bat)"
        return True, ""
    if not torch_available():
        return False, "Needs PyTorch (run install_clearzoom.bat or install_vocals.bat)"
    if eng in ("demucs4", "demucs6") and not demucs_available():
        return False, "Needs Demucs (run install_vocals.bat)"
    if eng == "vocals2" and not (roformer_available() or demucs_available()):
        return False, "Needs BS-RoFormer or Demucs (run install_vocals.bat)"
    return True, ""


def channel_color(name: str) -> str:
    if name in CHANNEL_COLORS:
        return CHANNEL_COLORS[name]
    palette = ("#38bdf8", "#f59e0b", "#a78bfa", "#f472b6", "#fb923c", "#2dd4bf", "#facc15", "#818cf8")
    return palette[sum(ord(c) for c in name) % len(palette)]


# --------------------------------------------------------------------------- ffmpeg audio decode / resample / encode
def _trim_args(t0: float | None, t1: float | None) -> list[str]:
    args: list[str] = []
    if t0 is not None and t0 > 0:
        args += ["-ss", f"{t0:.4f}"]
    if t1 is not None:
        dur = max(0.05, t1 - (t0 or 0.0))
        args += ["-t", f"{dur:.4f}"]
    return args


def decode_audio(src: str, sr: int = OUT_SR, channels: int = 2,
                 t0: float | None = None, t1: float | None = None,
                 ffmpeg: str | None = None, headers: dict | None = None) -> np.ndarray:
    """Decode audio from a local file or URL into float32 numpy array of shape (channels, N)."""
    ff = ffmpeg or _find_ffmpeg()
    cmd = [ff, "-v", "error"]
    if headers and re.match(r"^https?://", src, re.I):
        hdr = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
        if hdr:
            cmd += ["-headers", hdr]
    # Fast input seeking for remote/long files when t0 is set
    if t0 is not None and t0 > 0:
        cmd += ["-ss", f"{t0:.4f}"]
    cmd += ["-i", src]
    if t1 is not None:
        dur = max(0.05, t1 - (t0 or 0.0))
        cmd += ["-t", f"{dur:.4f}"]
    cmd += ["-vn", "-f", "f32le", "-ac", str(channels), "-ar", str(sr), "-"]
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, **_no_window())
    if r.returncode != 0:
        raise RuntimeError("Audio decode failed: " + r.stderr.decode(errors="replace")[-400:])
    if not r.stdout:
        raise RuntimeError("No audio samples decoded from source.")
    arr = np.frombuffer(r.stdout, dtype=np.float32)
    n = len(arr) // channels
    if n == 0:
        raise RuntimeError("Decoded audio is empty.")
    return np.ascontiguousarray(arr[:n * channels].reshape(n, channels).T, dtype=np.float32).copy()


def resample_audio(x: np.ndarray, src_sr: int, dst_sr: int, target_len: int | None = None,
                   ffmpeg: str | None = None) -> np.ndarray:
    """High-quality resampling via ffmpeg swresample. x: (C, N) float32 -> (C, M) float32."""
    if src_sr == dst_sr and (target_len is None or x.shape[1] == target_len):
        return np.ascontiguousarray(x, dtype=np.float32)
    ff = ffmpeg or _find_ffmpeg()
    c = x.shape[0]
    raw_in = np.ascontiguousarray(x.T, dtype=np.float32).tobytes()
    cmd = [
        ff, "-v", "error",
        "-f", "f32le", "-ac", str(c), "-ar", str(src_sr), "-i", "-",
        "-f", "f32le", "-ac", str(c), "-ar", str(dst_sr), "-",
    ]
    r = subprocess.run(cmd, input=raw_in, capture_output=True, **_no_window())
    if r.returncode != 0:
        raise RuntimeError("Audio resample failed: " + r.stderr.decode(errors="replace")[-300:])
    arr = np.frombuffer(r.stdout, dtype=np.float32)
    n = len(arr) // c
    y = np.ascontiguousarray(arr[:n * c].reshape(n, c).T, dtype=np.float32).copy()
    if target_len is not None:
        if y.shape[1] < target_len:
            y = np.pad(y, ((0, 0), (0, target_len - y.shape[1])))
        elif y.shape[1] > target_len:
            y = np.ascontiguousarray(y[:, :target_len])
    return y


def write_wav_pcm16(path: str, audio: np.ndarray, sr: int = OUT_SR) -> str:
    """Write (C, N) float32 audio in [-1, 1] to a 16-bit PCM WAV file."""
    c, _ = audio.shape
    pcm = np.clip(audio.T, -1.0, 1.0)
    pcm16 = np.round(pcm * 32767.0).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(c)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm16.tobytes())
    return path


def read_wav_float32(path: str) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV into (C, N) float32 in [-1, 1] plus sample rate."""
    with wave.open(path, "rb") as w:
        c = w.getnchannels()
        sr = w.getframerate()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise RuntimeError(f"Unsupported WAV sample width: {sw}")
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    n = len(arr) // c
    return np.ascontiguousarray(arr[:n * c].reshape(n, c).T), sr


def pack_multichannel(stems: list[np.ndarray], out_dir: str, sr: int = OUT_SR,
                      pad_start_sec: float = 0.0, ffmpeg: str | None = None) -> str:
    """Pack N stereo stems (each (2, L)) into one 2*N-channel audio file for live mpv pan mixing.

    When `pad_start_sec > 0`, streams exact leading silence into a lossless WavPack (.wv)
    file so mpv aligns the clip natively at `t0` with zero audio-delay / EOF issues (pure
    zeros compress ~99.5% in WavPack). Otherwise uses uncompressed WAV for files <= 250 MB.
    """
    n_stems = len(stems)
    length = min(s.shape[1] for s in stems)
    total_ch = n_stems * 2
    est_bytes = length * total_ch * 2
    stacked = np.empty((length, total_ch), dtype="<i2")
    for i, s in enumerate(stems):
        clipped = np.clip(s[:, :length].T, -1.0, 1.0)
        stacked[:, 2 * i:2 * i + 2] = np.round(clipped * 32767.0).astype("<i2")

    pad_samples = int(round(max(0.0, float(pad_start_sec)) * sr))
    if pad_samples == 0 and est_bytes <= 250 * 1024 * 1024:
        dst = os.path.join(out_dir, "mix.wav")
        with wave.open(dst, "wb") as w:
            w.setnchannels(total_ch)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(stacked.tobytes())
        return dst

    dst = os.path.join(out_dir, "mix.wv")
    ff = ffmpeg or _find_ffmpeg()
    cmd = [
        ff, "-v", "error", "-y",
        "-f", "s16le", "-ac", str(total_ch), "-ar", str(sr), "-i", "-",
        "-c:a", "wavpack", "-compression_level", "1" if pad_samples else "0", dst,
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, **_no_window())
    chunk = 65536
    try:
        if pad_samples > 0:
            zero_blk = np.zeros((min(sr, pad_samples), total_ch), dtype="<i2").tobytes()
            rem = pad_samples
            while rem >= sr:
                p.stdin.write(zero_blk)
                rem -= sr
            if rem > 0:
                p.stdin.write(np.zeros((rem, total_ch), dtype="<i2").tobytes())
        for off in range(0, length, chunk):
            p.stdin.write(stacked[off:off + chunk].tobytes())
        p.stdin.close()
    except BrokenPipeError:
        pass
    err = p.stderr.read()
    p.wait()
    if p.returncode != 0:
        raise RuntimeError("WavPack pack failed: " + err.decode(errors="replace")[-300:])
    return dst


# --------------------------------------------------------------------------- speaker alignment helpers
def _match_mixture_scale(est: np.ndarray, mix: np.ndarray) -> np.ndarray:
    """Scale-align separated sources est (K, L) to best reconstruct mix (L) via nonnegative LS."""
    k, _ = est.shape
    if float(np.sqrt(np.mean(mix ** 2))) < 1e-6:
        return est
    gram = est @ est.T + np.eye(k, dtype=np.float64) * 1e-8
    rhs = est @ mix.astype(np.float64)
    try:
        alpha = np.linalg.solve(gram.astype(np.float64), rhs)
    except np.linalg.LinAlgError:
        return est
    alpha = np.clip(alpha, 0.0, 4.0).astype(np.float32)
    return est * alpha[:, None]


def _spectral_profile(sig: np.ndarray, sr: int) -> np.ndarray | None:
    """Compact log-magnitude spectrum descriptor for active speech frames (silence-bridge cue)."""
    n_fft = 512 if sr <= 8000 else 1024
    hop = n_fft // 2
    if len(sig) < n_fft:
        return None
    n_frames = 1 + (len(sig) - n_fft) // hop
    if n_frames <= 0:
        return None
    win = np.hanning(n_fft).astype(np.float32)
    frames = np.lib.stride_tricks.as_strided(
        sig, shape=(n_frames, n_fft), strides=(sig.strides[0] * hop, sig.strides[0])
    )
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    thresh = max(1e-4, float(np.percentile(rms, 70)) * 0.35)
    active = frames[rms >= thresh]
    if len(active) == 0:
        return None
    mag = np.abs(np.fft.rfft(active * win[None, :], axis=1))
    # Pool into 32 frequency bins (focus on human vocal band)
    bins = np.array_split(np.log1p(mag.mean(axis=0) * 20.0), 32)
    vec = np.array([b.mean() for b in bins], dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else None


def _align_speaker_permutation(prev_ov: np.ndarray, curr_ov: np.ndarray,
                               curr_full: np.ndarray, profiles: list[np.ndarray | None],
                               sr: int) -> tuple[int, ...]:
    """Choose permutation of current chunk speakers maximizing continuity with previous chunks."""
    k = prev_ov.shape[0]
    perms = list(itertools.permutations(range(k)))
    # Primary cue: direct waveform dot product on overlap region
    ov_energy = float(np.sqrt(np.mean(prev_ov ** 2))) * float(np.sqrt(np.mean(curr_ov ** 2)))
    if ov_energy > 1e-7:
        # Compute similarity matrix: correlation + negative L2 error
        sim = np.zeros((k, k), dtype=np.float64)
        for i in range(k):
            for j in range(k):
                a, b = prev_ov[i], curr_ov[j]
                diff = a - b
                sim[i, j] = -float(np.mean(diff * diff))
        best = max(perms, key=lambda p: sum(sim[i, p[i]] for i in range(k)))
        return best

    # Silence-bridge fallback: match against accumulated spectral voiceprints
    curr_profs = [_spectral_profile(curr_full[j], sr) for j in range(k)]
    if any(p is not None for p in profiles) and any(p is not None for p in curr_profs):
        sim = np.zeros((k, k), dtype=np.float64)
        for i in range(k):
            for j in range(k):
                if profiles[i] is not None and curr_profs[j] is not None:
                    sim[i, j] = float(np.dot(profiles[i], curr_profs[j]))
        best = max(perms, key=lambda p: sum(sim[i, p[i]] for i in range(k)))
        return best
    return tuple(range(k))


# --------------------------------------------------------------------------- model loaders (cached)
def _load_tiger_speech(progress=None, log=print):
    with _CACHE_LOCK:
        if "tiger_speech" in _MODEL_CACHE:
            return _MODEL_CACHE["tiger_speech"]
    import torch
    import sepmodels
    path, url, label = _MODEL_URLS["tiger_speech"]
    sepmodels.download_file(url, path, label=label, progress=progress)
    log(f"   loading {label}...")
    model = sepmodels.TIGER(out_channels=128, in_channels=256, num_blocks=8, upsampling_depth=5,
                            att_n_head=4, att_hid_chan=4, win=640, stride=160, num_sources=2, sample_rate=16000)
    model.load_state_dict(sepmodels.load_safetensors(path), strict=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev).eval()
    with _CACHE_LOCK:
        _MODEL_CACHE["tiger_speech"] = (model, dev)
    return model, dev


def _load_tiger_dnr(progress=None, log=print):
    with _CACHE_LOCK:
        if "tiger_dnr" in _MODEL_CACHE:
            return _MODEL_CACHE["tiger_dnr"]
    import torch
    import sepmodels
    path, url, label = _MODEL_URLS["tiger_dnr"]
    sepmodels.download_file(url, path, label=label, progress=progress)
    log(f"   loading {label}...")
    model = sepmodels.TIGERDNR()
    model.load_state_dict(sepmodels.load_safetensors(path), strict=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev).eval()
    with _CACHE_LOCK:
        _MODEL_CACHE["tiger_dnr"] = (model, dev)
    return model, dev


def _load_sepformer3(progress=None, log=print):
    with _CACHE_LOCK:
        if "sepformer3" in _MODEL_CACHE:
            return _MODEL_CACHE["sepformer3"]
    import torch
    import sepmodels
    d = _MODEL_URLS["sepformer3_dir"]
    base = _MODEL_URLS["sepformer3_base"]
    paths = {}
    for fn in ("encoder.ckpt", "decoder.ckpt", "masknet.ckpt"):
        paths[fn] = sepmodels.download_file(base + fn, os.path.join(d, fn),
                                            label=f"SepFormer-3spk ({fn})", progress=progress)
    log("   loading SepFormer-3spk (8 kHz)...")
    model = sepmodels.SepFormer(num_spks=3, sample_rate=8000)
    model.load_speechbrain_ckpts(paths["encoder.ckpt"], paths["masknet.ckpt"], paths["decoder.ckpt"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev).eval()
    with _CACHE_LOCK:
        _MODEL_CACHE["sepformer3"] = (model, dev)
    return model, dev


def _load_demucs(model_name: str, progress=None, log=print):
    key = f"demucs_{model_name}"
    with _CACHE_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    import torch
    from demucs.pretrained import get_model
    if progress:
        progress(0.02, f"Loading Demucs ({model_name})...")
    log(f"   loading Demucs ({model_name})...")
    model = get_model(model_name).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    with _CACHE_LOCK:
        _MODEL_CACHE[key] = (model, dev)
    return model, dev


# --------------------------------------------------------------------------- core separation engines
def _run_tiger_dnr(audio44: np.ndarray, progress=None, log=print, cancel=None) -> list[tuple[str, np.ndarray]]:
    """Run TIGER-DnR on stereo (2, L) 44.1 kHz audio -> [(Speech, arr), (Music, arr), (SFX, arr)]."""
    import torch
    model, dev = _load_tiger_dnr(progress=progress, log=log)
    nch, total = audio44.shape
    sr = 44100
    win = int(12.0 * sr)
    hop = int(6.0 * sr)
    ov = win - hop

    if total <= win:
        starts = [0]
    else:
        starts = list(range(0, total - win, hop))
        if starts[-1] + win < total:
            starts.append(total - win)

    out_dialog = np.zeros((nch, total), dtype=np.float32)
    out_music = np.zeros((nch, total), dtype=np.float32)
    out_sfx = np.zeros((nch, total), dtype=np.float32)
    weights = np.zeros(total, dtype=np.float32)

    for idx, st in enumerate(starts):
        if cancel and cancel():
            raise CancelledError("Channel separation cancelled.")
        en = min(total, st + win)
        seg = audio44[:, st:en]
        seg_len = seg.shape[1]
        # Pad very short clips so STFT + UConvBlock (depth=5) have enough frames
        min_len = 8192
        pad_n = max(0, min_len - seg_len)
        if pad_n:
            seg = np.pad(seg, ((0, 0), (0, pad_n)))

        inp = torch.from_numpy(seg).unsqueeze(1)  # [2, 1, T]
        for attempt in range(2):
            try:
                with torch.inference_mode():
                    if dev == "cuda":
                        d_t, m_t, fx_t = model.forward_chunk(inp.to(dev))
                        d_np = d_t.cpu().numpy()[:, :seg_len]
                        m_np = m_t.cpu().numpy()[:, :seg_len]
                        fx_np = fx_t.cpu().numpy()[:, :seg_len]
                    else:
                        # Process channels sequentially on CPU to bound memory
                        outs = [model.forward_chunk(inp[c:c + 1]) for c in range(nch)]
                        d_np = np.stack([o[0][0].numpy()[:seg_len] for o in outs], axis=0)
                        m_np = np.stack([o[1][0].numpy()[:seg_len] for o in outs], axis=0)
                        fx_np = np.stack([o[2][0].numpy()[:seg_len] for o in outs], axis=0)
                break
            except torch.cuda.OutOfMemoryError:
                if dev == "cpu" or attempt:
                    raise
                log("   WARN: GPU OOM in TIGER-DnR - retrying on CPU")
                torch.cuda.empty_cache()
                dev = "cpu"
                model.to("cpu")

        # Symmetric triangular crossfade weights over overlap regions
        w = np.ones(seg_len, dtype=np.float32)
        if idx > 0:
            fade = min(ov, seg_len)
            w[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        if idx < len(starts) - 1:
            fade = min(ov, seg_len)
            w[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

        out_dialog[:, st:en] += d_np * w[None, :]
        out_music[:, st:en] += m_np * w[None, :]
        out_sfx[:, st:en] += fx_np * w[None, :]
        weights[st:en] += w

        if progress:
            frac = (idx + 1) / len(starts)
            progress(frac, f"Separating Speech / Music / SFX ({dev.upper()})  {int(frac * 100)}%")

    weights = np.maximum(weights, 1e-6)
    out_dialog = np.clip(out_dialog / weights[None, :], -1.0, 1.0)
    out_music = np.clip(out_music / weights[None, :], -1.0, 1.0)
    out_sfx = np.clip(out_sfx / weights[None, :], -1.0, 1.0)
    return [("Speech", out_dialog), ("Music", out_music), ("SFX", out_sfx)]


def _run_speaker_separator(audio44: np.ndarray, num_spks: int, ffmpeg: str,
                           progress=None, log=print, cancel=None) -> list[tuple[str, np.ndarray]]:
    """Split overlapping human voices into `num_spks` stereo 44.1 kHz tracks with permutation alignment."""
    import torch
    target_len44 = audio44.shape[1]
    mono44 = audio44.mean(axis=0, keepdims=True)
    if num_spks == 2:
        model, dev = _load_tiger_speech(progress=progress, log=log)
        sr = 16000
        win_sec, hop_sec = 10.0, 5.0
        scale_match = False
        label = "2 Speakers (TIGER)"
    else:
        model, dev = _load_sepformer3(progress=progress, log=log)
        sr = 8000
        win_sec, hop_sec = 8.0, 4.0
        scale_match = True
        label = "3 Speakers (SepFormer)"

    mono = resample_audio(mono44, OUT_SR, sr, ffmpeg=ffmpeg)[0]
    total = len(mono)
    win = int(win_sec * sr)
    hop = int(hop_sec * sr)
    ov = win - hop

    if total <= win:
        starts = [0]
    else:
        starts = list(range(0, total - win, hop))
        if starts[-1] + win < total:
            starts.append(total - win)

    out = np.zeros((num_spks, total), dtype=np.float32)
    weights = np.zeros(total, dtype=np.float32)
    profiles: list[np.ndarray | None] = [None] * num_spks

    for idx, st in enumerate(starts):
        if cancel and cancel():
            raise CancelledError("Speaker separation cancelled.")
        en = min(total, st + win)
        seg = mono[st:en]
        seg_len = len(seg)
        min_len = 4096
        pad_n = max(0, min_len - seg_len)
        seg_in = np.pad(seg, (0, pad_n)) if pad_n else seg

        for attempt in range(2):
            try:
                with torch.inference_mode():
                    if num_spks == 2:
                        t = torch.from_numpy(seg_in).view(1, 1, -1).to(dev)
                        est = model(t)[0, :, :seg_len].cpu().numpy()
                    else:
                        t = torch.from_numpy(seg_in).view(1, -1).to(dev)
                        est = model(t)[0, :, :seg_len].cpu().numpy()
                break
            except torch.cuda.OutOfMemoryError:
                if dev == "cpu" or attempt:
                    raise
                log(f"   WARN: GPU OOM in {label} - retrying on CPU")
                torch.cuda.empty_cache()
                dev = "cpu"
                model.to("cpu")

        if scale_match:
            est = _match_mixture_scale(est, seg)

        # Align speaker order with previously accumulated audio on overlap region
        if idx > 0:
            prev_end = starts[idx - 1] + min(win, total - starts[idx - 1])
            ov_len = max(0, prev_end - st)
            if ov_len > 64:
                prev_w = np.maximum(weights[st:st + ov_len], 1e-6)
                prev_ov = out[:, st:st + ov_len] / prev_w[None, :]
                curr_ov = est[:, :ov_len]
                perm = _align_speaker_permutation(prev_ov, curr_ov, est, profiles, sr)
                est = est[list(perm)]

        # Update running spectral voiceprints
        for s_i in range(num_spks):
            p = _spectral_profile(est[s_i], sr)
            if p is not None:
                if profiles[s_i] is None:
                    profiles[s_i] = p
                else:
                    blended = 0.7 * profiles[s_i] + 0.3 * p
                    nrm = float(np.linalg.norm(blended))
                    if nrm > 1e-8:
                        profiles[s_i] = blended / nrm

        w = np.ones(seg_len, dtype=np.float32)
        if idx > 0:
            fade = min(ov, seg_len)
            w[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        if idx < len(starts) - 1:
            fade = min(ov, seg_len)
            w[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

        out[:, st:en] += est * w[None, :]
        weights[st:en] += w

        if progress:
            frac = (idx + 1) / len(starts)
            progress(frac, f"Splitting {label} ({dev.upper()})  {int(frac * 100)}%")

    weights = np.maximum(weights, 1e-6)
    out = np.clip(out / weights[None, :], -1.0, 1.0)
    # Sort speakers by total speech energy (loudest / most active = Speaker 1)
    energies = [float(np.mean(out[i] ** 2)) for i in range(num_spks)]
    order = sorted(range(num_spks), key=lambda i: energies[i], reverse=True)
    out = out[order]

    # Resample each speaker cleanly back to 44.1 kHz stereo
    res_mono = resample_audio(out, sr, OUT_SR, target_len=target_len44, ffmpeg=ffmpeg)
    results: list[tuple[str, np.ndarray]] = []
    for i in range(num_spks):
        sp = np.clip(res_mono[i], -1.0, 1.0)
        stereo = np.stack([sp, sp], axis=0)
        results.append((f"Speaker {i + 1}", stereo))
    return results


def _run_demucs_stems(audio44: np.ndarray, model_name: str = "htdemucs",
                      progress=None, log=print, cancel=None) -> list[tuple[str, np.ndarray]]:
    """Run Demucs (htdemucs 4-stem or htdemucs_6s 6-stem) returning all stereo stems."""
    import torch
    from demucs.apply import apply_model
    model, dev = _load_demucs(model_name, progress=progress, log=log)
    sr = model.samplerate
    sources = list(model.sources)  # e.g. ['drums', 'bass', 'other', 'vocals']
    total = audio44.shape[1]
    block = 60 * sr
    margin = 6 * sr

    # Reorder so Vocals is first (matches UI expectation)
    preferred = ["vocals", "drums", "bass", "guitar", "piano", "other"]
    order = [sources.index(s) for s in preferred if s in sources]
    order += [i for i in range(len(sources)) if i not in order]
    names = [sources[i].capitalize() for i in order]

    out = [np.zeros((2, total), dtype=np.float32) for _ in order]
    n_blocks = max(1, math.ceil(total / block))

    for b_idx in range(n_blocks):
        if cancel and cancel():
            raise CancelledError("Demucs separation cancelled.")
        st = b_idx * block
        en = min(total, st + block)
        ctx_st = max(0, st - margin)
        ctx_en = min(total, en + margin)
        seg = np.ascontiguousarray(audio44[:, ctx_st:ctx_en])

        wav = torch.from_numpy(seg)
        ref = wav.mean(0)
        mean, std = ref.mean(), ref.std() + 1e-8
        mix = ((wav - mean) / std)[None]

        for attempt in range(2):
            try:
                with torch.inference_mode():
                    est = apply_model(model, mix, device=dev, shifts=1, split=True,
                                      overlap=0.25, progress=False)[0]
                break
            except torch.cuda.OutOfMemoryError:
                if dev == "cpu" or attempt:
                    raise
                log("   WARN: GPU OOM in Demucs - continuing on CPU")
                torch.cuda.empty_cache()
                dev = "cpu"
                model.to("cpu")

        est = (est * std + mean).clamp_(-1.0, 1.0).cpu().numpy()
        keep_st = st - ctx_st
        keep_en = keep_st + (en - st)
        for out_i, src_i in enumerate(order):
            out[out_i][:, st:en] = est[src_i, :, keep_st:keep_en]

        if progress:
            frac = (b_idx + 1) / n_blocks
            progress(frac, f"Separating {len(order)} Stems (Demucs, {dev.upper()})  {int(frac * 100)}%")

    return list(zip(names, out))


def _run_vocals2(audio44: np.ndarray, progress=None, log=print, cancel=None) -> list[tuple[str, np.ndarray]]:
    """2-stem Vocals + Instrumental using BS-RoFormer (audio-separator) if installed, else Demucs."""
    if not roformer_available():
        stems = _run_demucs_stems(audio44, "htdemucs", progress=progress, log=log, cancel=cancel)
        by_name = dict(stems)
        voc = by_name["Vocals"]
        inst = np.clip(sum(v for k, v in stems if k != "Vocals"), -1.0, 1.0)
        return [("Vocals", voc), ("Instrumental", inst)]

    import soundfile as sf
    import torch
    from audio_separator.separator import Separator

    roformer_ckpt = "model_bs_roformer_ep_368_sdr_12.9628.ckpt"
    tmp = tempfile.mkdtemp(prefix="ytubecatcher_v2_")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if progress:
        progress(0.05, f"Loading BS-RoFormer ({dev.upper()})...")
    sep = Separator(output_dir=tmp, model_file_dir=MODEL_DIR, output_format="WAV",
                    sample_rate=OUT_SR, normalization_threshold=1.0,
                    amplification_threshold=0.0, log_level=40)
    sep.load_model(roformer_ckpt)

    total = audio44.shape[1]
    block = 60 * OUT_SR
    margin = 6 * OUT_SR
    out_voc = np.zeros((2, total), dtype=np.float32)
    out_inst = np.zeros((2, total), dtype=np.float32)
    n_blocks = max(1, math.ceil(total / block))

    try:
        for b_idx in range(n_blocks):
            if cancel and cancel():
                raise CancelledError("Separation cancelled.")
            st = b_idx * block
            en = min(total, st + block)
            ctx_st = max(0, st - margin)
            ctx_en = min(total, en + margin)
            seg = audio44[:, ctx_st:ctx_en]
            blk_wav = os.path.join(tmp, "block.wav")
            sf.write(blk_wav, seg.T, OUT_SR, subtype="FLOAT")
            outs = sep.separate(blk_wav)
            voc_f = next((o for o in outs if "(vocals)" in o.lower()), outs[0])
            inst_f = next((o for o in outs if "(instrumental)" in o.lower()), None)
            y_voc, _ = sf.read(os.path.join(tmp, voc_f), dtype="float32", always_2d=True)
            y_voc = y_voc.T
            if inst_f:
                y_inst, _ = sf.read(os.path.join(tmp, inst_f), dtype="float32", always_2d=True)
                y_inst = y_inst.T
            else:
                y_inst = seg[:, :y_voc.shape[1]] - y_voc
            for o in outs:
                try:
                    os.remove(os.path.join(tmp, o))
                except OSError:
                    pass
            n_seg = seg.shape[1]
            if y_voc.shape[1] < n_seg:
                y_voc = np.pad(y_voc, ((0, 0), (0, n_seg - y_voc.shape[1])))
            if y_inst.shape[1] < n_seg:
                y_inst = np.pad(y_inst, ((0, 0), (0, n_seg - y_inst.shape[1])))
            keep_st = st - ctx_st
            keep_en = keep_st + (en - st)
            out_voc[:, st:en] = np.clip(y_voc[:, keep_st:keep_en], -1.0, 1.0)
            out_inst[:, st:en] = np.clip(y_inst[:, keep_st:keep_en], -1.0, 1.0)
            if progress:
                frac = (b_idx + 1) / n_blocks
                progress(frac, f"Separating Vocals / Instrumental (BS-RoFormer)  {int(frac * 100)}%")
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    return [("Vocals", out_voc), ("Instrumental", out_inst)]


def _separate_vocals_and_bg(audio44: np.ndarray, progress=None, log=print,
                            cancel=None) -> tuple[np.ndarray, np.ndarray]:
    """Separate human voices from Background Sound cleanly with near-zero vocal bleed.

    Prefers BS-RoFormer (if installed), then Demucs htdemucs (-45 dB voice rejection, 4x faster),
    falling back to TIGER-DnR (never adding phase-shifted denoiser subtraction residuals).
    """
    if roformer_available():
        pair = dict(_run_vocals2(audio44, progress=progress, log=log, cancel=cancel))
        return pair["Vocals"], pair["Instrumental"]
    if demucs_available():
        stems = dict(_run_demucs_stems(audio44, "htdemucs", progress=progress, log=log, cancel=cancel))
        bg = np.clip(stems["Drums"] + stems["Bass"] + stems["Other"], -1.0, 1.0)
        return stems["Vocals"], bg
    dnr = dict(_run_tiger_dnr(audio44, progress=progress, log=log, cancel=cancel))
    bg = np.clip(dnr["Music"] + dnr["SFX"], -1.0, 1.0)
    return dnr["Speech"], bg


# --------------------------------------------------------------------------- public separation entry point
def separate_audio(audio44: np.ndarray, preset: str = "persons", ffmpeg: str | None = None,
                   num_speakers: int | None = None,
                   progress=None, log=print, cancel=None) -> list[dict]:
    """Separate stereo 44.1 kHz float32 audio (2, L) into channel dicts [{name, audio, ...}]."""
    ok, reason = preset_available(preset)
    if not ok:
        raise RuntimeError(reason)
    ff = ffmpeg or _find_ffmpeg()
    eng = PRESETS[preset]["engine"]

    def _wrap(pairs: list[tuple[str, np.ndarray]]) -> list[dict]:
        return [{"name": nm, "audio": arr} for nm, arr in pairs]

    if eng == "diarize_raw":
        import diarize
        persons, _ = diarize.split_by_person(audio44, ffmpeg=ff, num_speakers=num_speakers,
                                             clean_sounds=True, progress=progress, log=log, cancel=cancel)
        return persons
    if eng == "diarize_bgm":
        import diarize
        def p1(f, txt):
            if progress:
                progress(f * 0.30, txt)
        def p2(f, txt):
            if progress:
                progress(0.30 + f * 0.70, txt)
        vocals, bg = _separate_vocals_and_bg(audio44, progress=p1, log=log, cancel=cancel)
        # Demucs / BS-RoFormer already isolate clean vocals without crushing far-field/shouting
        # camera voices; only run se_base_48k fallback when neither Demucs nor RoFormer is present.
        need_clean = not (roformer_available() or demucs_available())
        persons, _ = diarize.split_by_person(vocals, ffmpeg=ff, num_speakers=num_speakers,
                                             clean_sounds=need_clean, progress=p2, log=log, cancel=cancel)
        persons.append({"name": "Background Sound", "audio": bg, "is_person": False})
        return persons
    if eng == "tiger_dnr":
        return _wrap(_run_tiger_dnr(audio44, progress=progress, log=log, cancel=cancel))
    if eng == "tiger_speech":
        return _wrap(_run_speaker_separator(audio44, 2, ff, progress=progress, log=log, cancel=cancel))
    if eng == "sepformer3":
        return _wrap(_run_speaker_separator(audio44, 3, ff, progress=progress, log=log, cancel=cancel))
    if eng in ("tiger_all2", "tiger_all3"):
        n_spk = 2 if eng == "tiger_all2" else 3
        def p1(f, txt):
            if progress:
                progress(f * 0.55, txt)
        def p2(f, txt):
            if progress:
                progress(0.55 + f * 0.45, txt)
        dnr = dict(_run_tiger_dnr(audio44, progress=p1, log=log, cancel=cancel))
        spks = _run_speaker_separator(dnr["Speech"], n_spk, ff, progress=p2, log=log, cancel=cancel)
        return _wrap(spks + [("Music", dnr["Music"]), ("SFX", dnr["SFX"])])
    if eng == "demucs4":
        return _wrap(_run_demucs_stems(audio44, "htdemucs", progress=progress, log=log, cancel=cancel))
    if eng == "demucs6":
        return _wrap(_run_demucs_stems(audio44, "htdemucs_6s", progress=progress, log=log, cancel=cancel))
    if eng == "vocals2":
        return _wrap(_run_vocals2(audio44, progress=progress, log=log, cancel=cancel))
    raise RuntimeError(f"Unsupported preset engine: {eng}")


def _pack_stems_result(stems: list[dict], out_dir: str, preset: str, preset_label: str,
                       t0: float | None, t1: float | None, dur: float, src: str,
                       ffmpeg: str, progress=None) -> dict:
    if progress:
        progress(0.92, "Packing channels for live mixer...")
    ch_meta = []
    arrays = []
    for idx, item in enumerate(stems):
        name = item["name"]
        arr = item["audio"]
        safe = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or f"ch{idx}"
        wav_path = os.path.join(out_dir, f"ch_{idx}_{safe}.wav")
        write_wav_pcm16(wav_path, arr, sr=OUT_SR)
        rms = float(np.sqrt(np.mean(arr ** 2)))
        loud_rms = float(item.get("loudness_rms", 0.0))
        if loud_rms <= 0.0:
            # Active-frame loudness for non-person stems (Background Sound, Music, SFX, etc.)
            mono = arr.mean(axis=0)
            blk = max(1, OUT_SR // 20)
            nf = len(mono) // blk
            if nf > 0:
                frms = np.sqrt(np.mean(mono[:nf * blk].reshape(nf, blk) ** 2, axis=1))
                pk = float(np.percentile(frms, 95))
                act_f = frms[frms >= max(1e-4, pk * 0.15)]
                loud_rms = float(np.sqrt(np.mean(act_f ** 2))) if len(act_f) else rms
            else:
                loud_rms = rms
        loud_db = float(item["loudness_db"]) if "loudness_db" in item else round(float(20.0 * np.log10(max(loud_rms, 1e-6))), 1)
        meta = {
            "index": idx,
            "name": name,
            "color": channel_color(name),
            "wav": wav_path,
            "rms": rms,
            "loudness_rms": round(loud_rms, 6),
            "loudness_db": loud_db,
            "is_person": bool(item.get("is_person", False)),
        }
        if "speaking_sec" in item:
            meta["speaking_sec"] = item["speaking_sec"]
        if "segments" in item:
            meta["segments"] = item["segments"]
        if "best_time" in item:
            meta["best_time"] = item["best_time"]
        ch_meta.append(meta)
        arrays.append(arr)

    pad_start = float(t0) if (t0 and 0.02 < float(t0) <= 7200.0) else 0.0
    mix_file = pack_multichannel(arrays, out_dir, sr=OUT_SR, pad_start_sec=pad_start, ffmpeg=ffmpeg)
    if progress:
        progress(1.0, f"Ready - {len(ch_meta)} channels")
    return {
        "preset": preset,
        "preset_label": preset_label,
        "dir": out_dir,
        "mix_file": mix_file,
        "mix_padded": pad_start > 0.0,
        "channels": ch_meta,
        "t0": t0 or 0.0,
        "t1": t1 if t1 is not None else (t0 or 0.0) + dur,
        "clipped": t0 is not None or t1 is not None,
        "duration": dur,
        "sample_rate": OUT_SR,
        "src": src,
        "has_persons": any(c.get("is_person") for c in ch_meta),
    }


def separate_to_dir(src: str, out_dir: str, preset: str = "persons",
                    t0: float | None = None, t1: float | None = None,
                    num_speakers: int | None = None,
                    ffmpeg: str | None = None, headers: dict | None = None,
                    progress=None, log=print, cancel=None) -> dict:
    """Decode src (optional [t0, t1]), separate into channels, write per-channel WAVs + packed mix file."""
    os.makedirs(out_dir, exist_ok=True)
    ff = ffmpeg or _find_ffmpeg()
    if progress:
        progress(0.02, "Decoding audio...")
    audio44 = decode_audio(src, sr=OUT_SR, channels=2, t0=t0, t1=t1, ffmpeg=ff, headers=headers)
    dur = audio44.shape[1] / OUT_SR

    def p_sep(f, txt):
        if progress:
            progress(0.05 + f * 0.85, txt)

    stems = separate_audio(audio44, preset=preset, ffmpeg=ff, num_speakers=num_speakers,
                           progress=p_sep, log=log, cancel=cancel)
    return _pack_stems_result(stems, out_dir, preset, PRESETS[preset]["label"],
                              t0, t1, dur, src, ff, progress=progress)


def extract_person_from_clip(src: str, out_dir: str, enroll_t0: float, enroll_t1: float,
                             t0: float | None = None, t1: float | None = None,
                             target_name: str = "Locked Person",
                             ffmpeg: str | None = None, headers: dict | None = None,
                             progress=None, log=print, cancel=None) -> dict:
    """Enroll a person's voiceprint from [enroll_t0, enroll_t1] and extract ONLY that person across [t0, t1].

    Produces 3 channels: `<target_name>`, `Other Voices`, and `Sounds`.
    """
    import diarize

    os.makedirs(out_dir, exist_ok=True)
    ff = ffmpeg or _find_ffmpeg()
    if progress:
        progress(0.03, "Learning target person's voiceprint from selected clip...")
    ref44 = decode_audio(src, sr=OUT_SR, channels=2, t0=enroll_t0, t1=enroll_t1, ffmpeg=ff, headers=headers)
    # Strip BGM from enrollment clip first so the voiceprint is 100% pure
    ref_voc, _ = _separate_vocals_and_bg(ref44, log=log, cancel=cancel)
    target_emb = diarize.enroll_voiceprint(ref_voc, ffmpeg=ff, log=log)

    if progress:
        progress(0.12, "Decoding full audio...")
    audio44 = decode_audio(src, sr=OUT_SR, channels=2, t0=t0, t1=t1, ffmpeg=ff, headers=headers)
    dur = audio44.shape[1] / OUT_SR

    vocals, bg = _separate_vocals_and_bg(
        audio44, progress=lambda f, txt: progress(0.14 + f * 0.25, txt) if progress else None,
        log=log, cancel=cancel,
    )
    need_clean = not (roformer_available() or demucs_available())
    stems, _ = diarize.extract_locked_person(
        vocals, target_emb, ffmpeg=ff, target_name=target_name, clean_sounds=need_clean,
        progress=lambda f, txt: progress(0.39 + f * 0.51, txt) if progress else None,
        log=log, cancel=cancel,
    )
    stems.append({"name": "Background Sound", "audio": bg, "is_person": False})
    return _pack_stems_result(stems, out_dir, "voice_lock", f"Voice Lock ({target_name})",
                              t0, t1, dur, src, ff, progress=progress)


# --------------------------------------------------------------------------- mpv live mixer filter helper
def effective_gains(volumes: list[float], mutes: list[bool], solos: list[bool]) -> list[float]:
    """Compute linear gains in [0.0, 2.0] given percentages [0..200], mute flags, and solo flags."""
    any_solo = any(solos)
    gains = []
    for v, m, s in zip(volumes, mutes, solos):
        if any_solo:
            on = s and not m
        else:
            on = not m
        gains.append(max(0.0, min(2.0, float(v) / 100.0)) if on else 0.0)
    return gains


def build_mpv_pan_filter(gains: list[float]) -> str:
    """Build an mpv `@stemmix:lavfi=[pan=stereo|...]` filter string for N stereo stems (2N channels)."""
    l_terms = [f"{g:.4f}*c{2 * i}" for i, g in enumerate(gains) if g > 1e-4]
    r_terms = [f"{g:.4f}*c{2 * i + 1}" for i, g in enumerate(gains) if g > 1e-4]
    c0 = "+".join(l_terms) if l_terms else "0*c0"
    c1 = "+".join(r_terms) if r_terms else "0*c1"
    return f"@stemmix:lavfi=[pan=stereo|c0={c0}|c1={c1}]"


# --------------------------------------------------------------------------- export helpers
def _safe_filename(name: str, limit: int = 120) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    return (name or "audio")[:limit]


def _unique_path(path: str) -> str:
    if not os.path.exists(path):
        return path
    root, ext = os.path.splitext(path)
    i = 2
    while os.path.exists(f"{root} ({i}){ext}"):
        i += 1
    return f"{root} ({i}){ext}"


def _codec_args(fmt: str, bitrate: str) -> list[str]:
    if fmt == "mp3":
        return ["-c:a", "libmp3lame", "-b:a", f"{bitrate}k"]
    if fmt == "m4a":
        return ["-c:a", "aac", "-b:a", f"{bitrate}k"]
    if fmt == "opus":
        return ["-c:a", "libopus", "-b:a", f"{bitrate}k"]
    if fmt == "flac":
        return ["-c:a", "flac"]
    return ["-c:a", "pcm_s16le"]


def _soft_limit(x: np.ndarray, ceiling: float = 0.98) -> np.ndarray:
    """Transparent soft clipper above ceiling to prevent harsh digital clipping when boosting channels."""
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak <= ceiling:
        return x
    above = np.abs(x) > ceiling
    y = x.copy()
    excess = (np.abs(x[above]) - ceiling) / (1.0 - ceiling)
    y[above] = np.sign(x[above]) * (ceiling + (1.0 - ceiling) * np.tanh(excess))
    return np.clip(y, -1.0, 1.0)


def encode_wav_file(src_wav: str, dst: str, fmt: str, bitrate: str = "192",
                    ffmpeg: str | None = None, title: str = "", artist: str = "") -> str:
    ff = ffmpeg or _find_ffmpeg()
    meta: list[str] = []
    if fmt != "wav":
        if title:
            meta += ["-metadata", f"title={title}"]
        if artist:
            meta += ["-metadata", f"artist={artist}"]
    r = subprocess.run(
        [ff, "-v", "error", "-y", "-i", src_wav, *meta, *_codec_args(fmt, bitrate), dst],
        stdin=subprocess.DEVNULL, capture_output=True, **_no_window(),
    )
    if r.returncode != 0:
        raise RuntimeError("Encode failed: " + r.stderr.decode(errors="replace")[-400:])
    return dst


def export_single_channel(result: dict, ch_index: int, dst_dir: str, stem_title: str,
                          fmt: str = "mp3", bitrate: str = "192", tag: str = "",
                          ffmpeg: str | None = None, artist: str = "") -> str:
    """Export one separated channel WAV to dst_dir in the requested format."""
    os.makedirs(dst_dir, exist_ok=True)
    ch = result["channels"][ch_index]
    base = _safe_filename(stem_title)
    dst = _unique_path(os.path.join(dst_dir, f"{base}{tag} ({ch['name']}).{fmt}"))
    return encode_wav_file(ch["wav"], dst, fmt, bitrate, ffmpeg=ffmpeg,
                           title=f"{stem_title} ({ch['name']})", artist=artist)


def export_separate_channels(result: dict, dst_dir: str, stem_title: str,
                             fmt: str = "mp3", bitrate: str = "192", tag: str = "",
                             indices: list[int] | None = None, ffmpeg: str | None = None,
                             artist: str = "", progress=None) -> list[str]:
    """Export selected (or all) separated channels as individual audio files."""
    os.makedirs(dst_dir, exist_ok=True)
    idxs = indices if indices is not None else list(range(len(result["channels"])))
    outs: list[str] = []
    for k, i in enumerate(idxs):
        ch = result["channels"][i]
        if progress:
            progress((k + 0.5) / max(1, len(idxs)), f"Saving {ch['name']}...")
        outs.append(export_single_channel(result, i, dst_dir, stem_title, fmt, bitrate, tag,
                                          ffmpeg=ffmpeg, artist=artist))
    if progress:
        progress(1.0, f"Saved {len(outs)} channel files")
    return outs


def export_person_trimmed(result: dict, ch_index: int, dst_dir: str, stem_title: str,
                          fmt: str = "mp3", bitrate: str = "192", tag: str = "",
                          gap_sec: float = 0.25, ffmpeg: str | None = None, artist: str = "") -> str:
    """Export ONLY the speaking segments of one person joined with short pauses (no dead silence)."""
    os.makedirs(dst_dir, exist_ok=True)
    ch = result["channels"][ch_index]
    segs = ch.get("segments") or []
    if not segs:
        return export_single_channel(result, ch_index, dst_dir, stem_title, fmt, bitrate, tag,
                                     ffmpeg=ffmpeg, artist=artist)
    arr, sr = read_wav_float32(ch["wav"])
    total = arr.shape[1]
    fade_n = int(0.015 * sr)
    gap = np.zeros((arr.shape[0], max(1, int(gap_sec * sr))), dtype=np.float32)
    pieces: list[np.ndarray] = []
    for a, b in segs:
        sa = max(0, int(round(a * sr)))
        sb = min(total, int(round(b * sr)))
        if sb - sa < 64:
            continue
        seg = arr[:, sa:sb].copy()
        fn = min(fade_n, seg.shape[1] // 3)
        if fn > 1:
            ramp = np.linspace(0.0, 1.0, fn, dtype=np.float32)
            seg[:, :fn] *= ramp[None, :]
            seg[:, -fn:] *= ramp[::-1][None, :]
        if pieces:
            pieces.append(gap)
        pieces.append(seg)
    if not pieces:
        return export_single_channel(result, ch_index, dst_dir, stem_title, fmt, bitrate, tag,
                                     ffmpeg=ffmpeg, artist=artist)
    joined = np.concatenate(pieces, axis=1)
    tmp_wav = os.path.join(result["dir"], f"_trimmed_{ch_index}.wav")
    write_wav_pcm16(tmp_wav, joined, sr=sr)
    base = _safe_filename(stem_title)
    dst = _unique_path(os.path.join(dst_dir, f"{base}{tag} ({ch['name']} - speech only).{fmt}"))
    return encode_wav_file(tmp_wav, dst, fmt, bitrate, ffmpeg=ffmpeg,
                           title=f"{stem_title} ({ch['name']})", artist=artist)


def export_trimmed_channels(result: dict, dst_dir: str, stem_title: str,
                            fmt: str = "mp3", bitrate: str = "192", tag: str = "",
                            indices: list[int] | None = None, ffmpeg: str | None = None,
                            artist: str = "", progress=None) -> list[str]:
    """Export every selected person channel trimmed to their speaking parts only (silences removed)."""
    os.makedirs(dst_dir, exist_ok=True)
    if indices is None:
        idxs = [i for i, c in enumerate(result["channels"]) if c.get("is_person")]
        if not idxs:
            idxs = list(range(len(result["channels"])))
    else:
        idxs = [i for i in indices if result["channels"][i].get("is_person")] or list(indices)
    outs: list[str] = []
    for k, i in enumerate(idxs):
        ch = result["channels"][i]
        if progress:
            progress((k + 0.5) / max(1, len(idxs)), f"Trimming & saving {ch['name']}...")
        outs.append(export_person_trimmed(result, i, dst_dir, stem_title, fmt, bitrate, tag,
                                          ffmpeg=ffmpeg, artist=artist))
    if progress:
        progress(1.0, f"Saved {len(outs)} trimmed voice file(s)")
    return outs


def render_custom_mix_wav(result: dict, gains: list[float], dst_wav: str) -> str:
    """Render weighted sum of separated channels using mixer gains into a stereo 16-bit WAV."""
    acc: np.ndarray | None = None
    sr = result.get("sample_rate", OUT_SR)
    for ch, g in zip(result["channels"], gains):
        arr, sr = read_wav_float32(ch["wav"])
        if acc is None:
            acc = np.zeros_like(arr, dtype=np.float32)
        if g > 1e-4:
            n = min(acc.shape[1], arr.shape[1])
            acc[:, :n] += arr[:, :n] * float(g)
    if acc is None:
        raise RuntimeError("No channels available to mix.")
    acc = _soft_limit(acc)
    return write_wav_pcm16(dst_wav, acc, sr=sr)


def export_custom_mix(result: dict, gains: list[float], dst_dir: str, stem_title: str,
                      fmt: str = "mp3", bitrate: str = "192", tag: str = "",
                      ffmpeg: str | None = None, artist: str = "", progress=None) -> str:
    """Render current Solo/Mute/Volume balance into a single audio file."""
    os.makedirs(dst_dir, exist_ok=True)
    if progress:
        progress(0.3, "Mixing channels...")
    tmp_wav = os.path.join(result["dir"], "_custom_mix.wav")
    render_custom_mix_wav(result, gains, tmp_wav)
    if progress:
        progress(0.7, f"Encoding {fmt.upper()}...")
    base = _safe_filename(stem_title)
    dst = _unique_path(os.path.join(dst_dir, f"{base}{tag} (custom mix).{fmt}"))
    out = encode_wav_file(tmp_wav, dst, fmt, bitrate, ffmpeg=ffmpeg,
                          title=f"{stem_title} (custom mix)", artist=artist)
    if progress:
        progress(1.0, "Saved custom mix")
    return out


def export_video_with_mix(result: dict, gains: list[float], src_video: str, dst_dir: str,
                          stem_title: str, tag: str = "", ffmpeg: str | None = None,
                          headers: dict | None = None, progress=None) -> str:
    """Mux the custom channel audio mix back onto the video (trimmed to [t0, t1] if clip-scoped)."""
    os.makedirs(dst_dir, exist_ok=True)
    ff = ffmpeg or _find_ffmpeg()
    if progress:
        progress(0.2, "Rendering custom audio mix...")
    tmp_wav = os.path.join(result["dir"], "_custom_mix_vid.wav")
    render_custom_mix_wav(result, gains, tmp_wav)

    base = _safe_filename(stem_title)
    dst = _unique_path(os.path.join(dst_dir, f"{base}{tag} (custom mix).mp4"))
    t0 = result.get("t0", 0.0)
    t1 = result.get("t1")
    clipped = bool(result.get("clipped"))

    if progress:
        progress(0.5, "Muxing video with custom mix...")
    cmd = [ff, "-v", "error", "-y"]
    if headers and re.match(r"^https?://", src_video, re.I):
        hdr = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
        if hdr:
            cmd += ["-headers", hdr]
    if clipped and t0 > 0:
        cmd += ["-ss", f"{t0:.4f}"]
    cmd += ["-i", src_video, "-i", tmp_wav]
    if clipped and t1 is not None:
        cmd += ["-t", f"{max(0.05, t1 - t0):.4f}"]
    cmd += ["-map", "0:v:0", "-map", "1:a:0"]
    if clipped:
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]
    else:
        cmd += ["-c:v", "copy"]
    cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", dst]
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, **_no_window())
    if r.returncode != 0 and not clipped:
        # Fallback to re-encode if video codec (e.g., VP9/AV1) doesn't fit MP4 container directly
        cmd = [ff, "-v", "error", "-y"]
        if headers and re.match(r"^https?://", src_video, re.I):
            hdr = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
            if hdr:
                cmd += ["-headers", hdr]
        cmd += ["-i", src_video, "-i", tmp_wav, "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", dst]
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, **_no_window())
    if r.returncode != 0:
        raise RuntimeError("Video mux failed: " + r.stderr.decode(errors="replace")[-400:])
    if progress:
        progress(1.0, "Saved video with custom mix")
    return dst


def export_multitrack(result: dict, dst_dir: str, stem_title: str, tag: str = "",
                      bitrate: str = "192", ffmpeg: str | None = None, progress=None) -> str:
    """Pack all separated channels as individually named selectable stereo tracks in a single .mka file."""
    os.makedirs(dst_dir, exist_ok=True)
    ff = ffmpeg or _find_ffmpeg()
    base = _safe_filename(stem_title)
    dst = _unique_path(os.path.join(dst_dir, f"{base}{tag} (multi-track).mka"))
    if progress:
        progress(0.4, "Building multi-track .mka...")
    cmd = [ff, "-v", "error", "-y"]
    for ch in result["channels"]:
        cmd += ["-i", ch["wav"]]
    for i, ch in enumerate(result["channels"]):
        cmd += ["-map", f"{i}:a:0", f"-metadata:s:a:{i}", f"title={ch['name']}"]
    cmd += ["-c:a", "flac", dst]
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, **_no_window())
    if r.returncode != 0:
        raise RuntimeError("Multi-track export failed: " + r.stderr.decode(errors="replace")[-400:])
    if progress:
        progress(1.0, "Saved multi-track .mka")
    return dst


# --------------------------------------------------------------------------- CLI entry point
def main():
    import argparse
    ap = argparse.ArgumentParser(description="YtubeCatcher multi-channel sound source splitter")
    ap.add_argument("--src", required=True, help="Input audio/video file or URL")
    ap.add_argument("--out-dir", required=True, help="Output directory")
    ap.add_argument("--preset", default="persons", choices=PRESET_ORDER)
    ap.add_argument("--speakers", type=int, default=None, help="Exact number of people (default: auto-detect)")
    ap.add_argument("--trimmed", action="store_true", help="Trim silences and keep only each person's speaking parts")
    ap.add_argument("--fmt", default="wav", choices=["mp3", "m4a", "wav", "flac", "opus"])
    ap.add_argument("--bitrate", default="192")
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--multitrack", action="store_true")
    args = ap.parse_args()

    tmp = tempfile.mkdtemp(prefix="ytubecatcher_cli_")
    res = separate_to_dir(args.src, tmp, preset=args.preset, t0=args.t0, t1=args.t1,
                          num_speakers=args.speakers,
                          progress=lambda f, t: print(f"P {f:.4f} {t}", flush=True))
    stem = os.path.splitext(os.path.basename(args.src))[0]
    if args.multitrack:
        files = [export_multitrack(res, args.out_dir, stem)]
    elif args.trimmed:
        files = export_trimmed_channels(res, args.out_dir, stem, fmt=args.fmt, bitrate=args.bitrate)
    else:
        files = export_separate_channels(res, args.out_dir, stem, fmt=args.fmt, bitrate=args.bitrate)
    print(json.dumps({"channels": [c["name"] for c in res["channels"]], "files": files}), flush=True)


if __name__ == "__main__":
    main()
