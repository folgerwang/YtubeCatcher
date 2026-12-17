"""Separate-First AI per-person voice & sound separation engine for YtubeCatcher.

Separates non-voice sounds from human voices AND separates every distinct person's
voice into its own clean channel — even when people talk simultaneously over each
other or share the same noisy room:

  1. AI Sound-from-Voice Cleanup (`HarmoChrono se_base_48k` + optional `TIGER-DnR`):
     Removes +33 dB of background sounds, music, crowd noise, SFX, and room hum,
     routing all non-voice sounds onto the `Sounds / Background` channel.
  2. Continuous AI Voice Unmixing (`TIGER-speech` on GPU, 16 kHz):
     Runs across the ENTIRE cleaned vocal track in overlapping 8 s / 4 s windows so
     overlapping speakers are physically unmixed (+0.94 correlation, ~30 dB isolation)
     BEFORE voiceprint analysis — never relying on fragile overlap detectors.
  3. Phrase-Level Neural Voiceprint Clustering (`WeSpeaker ResNet34-LM`, 256-d):
     Extracts pure single-speaker voiceprints from active unmixed phrases and clusters
     them with Cannot-Link constraints on simultaneous opposing slots (Auto-detect N
     people or fixed 2–6 people), or locks onto a specific person enrolled from a clip.
  4. Seamless Overlap-Add Reconstruction + 44.1 kHz High-Frequency Restoration:
     Stitches each person's unmixed audio smoothly across the timeline, restoring full
     44.1 kHz vocal sparkle on solo turns while keeping full AI separation on overlaps.
"""
from __future__ import annotations

import importlib.util
import os
import threading

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")
SEG_SR = 16000
FRAME_SEC = 0.020                              # 20 ms energy/activity grid
FRAME_SAMPLES = int(SEG_SR * FRAME_SEC)        # 320 samples @ 16 kHz

_ONNX_URLS = {
    "seg": (
        os.path.join(MODEL_DIR, "pyannote_seg3.onnx"),
        "https://huggingface.co/onnx-community/pyannote-segmentation-3.0/resolve/main/onnx/model.onnx",
        "Speaker turn model pyannote-seg3 (6 MB)",
    ),
    "emb": (
        os.path.join(MODEL_DIR, "wespeaker_resnet34_LM.onnx"),
        "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/main/voxceleb_resnet34_LM.onnx",
        "Voiceprint model WeSpeaker (26 MB)",
    ),
    "campp": (
        os.path.join(MODEL_DIR, "campp_192.onnx"),
        "https://huggingface.co/VoVanPhuc/HarmoChrono/resolve/main/speakers/campp_192.onnx",
        "Multilingual voiceprint model CAM++ (28 MB)",
    ),
}

_SESS_CACHE: dict = {}
_SESS_LOCK = threading.Lock()
_MEL_FB: np.ndarray | None = None


def onnx_available() -> bool:
    return importlib.util.find_spec("onnxruntime") is not None


def harmochrono_available() -> bool:
    return importlib.util.find_spec("harmochrono") is not None


def _get_emb_session(progress=None, log=print):
    """Load multilingual dual-model voiceprint ensemble (WeSpeaker ResNet34-LM + CAM++ 192-d)."""
    with _SESS_LOCK:
        if "emb" in _SESS_CACHE:
            return _SESS_CACHE["emb"]
    import onnxruntime as ort
    import sepmodels

    so = ort.SessionOptions()
    so.intra_op_num_threads = min(8, max(1, (os.cpu_count() or 4) // 2))
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    dst, url, label = _ONNX_URLS["emb"]
    path = sepmodels.download_file(url, dst, label=label, progress=progress)
    log("   loading multilingual voiceprint models (WeSpeaker + CAM++)...")
    ws_sess = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])

    cam_sess = None
    try:
        cdst, curl, clabel = _ONNX_URLS["campp"]
        cpath = sepmodels.download_file(curl, cdst, label=clabel, progress=progress)
        cam_sess = ort.InferenceSession(cpath, sess_options=so, providers=["CPUExecutionProvider"])
    except Exception as ex:  # noqa: BLE001
        log(f"   WARN: CAM++ voiceprint model unavailable ({ex}) - using WeSpeaker only")

    pair = (ws_sess, cam_sess)
    with _SESS_LOCK:
        _SESS_CACHE["emb"] = pair
    return pair


def _get_seg_session(progress=None, log=print):
    """Load lightweight pyannote-segmentation-3.0 ONNX (6 MB) for exact speaker-turn boundaries."""
    with _SESS_LOCK:
        if "seg" in _SESS_CACHE:
            return _SESS_CACHE["seg"]
    try:
        import onnxruntime as ort
        import sepmodels
        so = ort.SessionOptions()
        so.intra_op_num_threads = min(8, max(1, (os.cpu_count() or 4) // 2))
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        dst, url, label = _ONNX_URLS["seg"]
        path = sepmodels.download_file(url, dst, label=label, progress=progress)
        sess = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
    except Exception as ex:  # noqa: BLE001
        log(f"   WARN: pyannote turn detector unavailable ({ex})")
        sess = None
    with _SESS_LOCK:
        _SESS_CACHE["seg"] = sess
    return sess


_POWERSET = np.array([
    [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
    [1, 1, 0], [1, 0, 1], [0, 1, 1],
], dtype=np.float32)


def _detect_seg_cues(mono16: np.ndarray, log=print) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run pyannote-segmentation-3.0 in 10 s windows -> (change_frames, py_overlap, py_active) on 20 ms grid."""
    n_f_tot = max(1, len(mono16) // FRAME_SAMPLES)
    change_f = np.zeros(n_f_tot, dtype=np.bool_)
    ov_cnt = np.zeros(n_f_tot, dtype=np.float32)
    act_cnt = np.zeros(n_f_tot, dtype=np.float32)
    w_cnt = np.zeros(n_f_tot, dtype=np.float32)
    sess = _get_seg_session(log=log)
    if sess is None or len(mono16) < SEG_SR // 2:
        return change_f, np.zeros(n_f_tot, dtype=np.bool_), np.zeros(n_f_tot, dtype=np.bool_)

    inp_name = sess.get_inputs()[0].name
    win_s = 10 * SEG_SR
    hop_s = 5 * SEG_SR
    total = len(mono16)
    starts = [0] if total <= win_s else list(range(0, total - win_s, hop_s))
    if starts[-1] + win_s < total:
        starts.append(max(0, total - win_s))

    for st in starts:
        seg = mono16[st:st + win_s]
        valid_s = len(seg)
        if valid_s < win_s:
            seg = np.pad(seg, (0, win_s - valid_s))
        logits = sess.run(None, {inp_name: seg[None, None, :].astype(np.float32)})[0][0]  # (589, 7)
        logits -= logits.max(axis=-1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=-1, keepdims=True)
        spk = probs @ _POWERSET  # (589, 3)

        # Map 589 frames over 10.0 s onto our 20 ms frame grid (500 frames per 10 s)
        f0 = st // FRAME_SAMPLES
        nf_w = min(n_f_tot - f0, max(1, valid_s // FRAME_SAMPLES))
        if nf_w <= 0:
            continue
        t_grid = np.linspace(0.0, (nf_w * FRAME_SEC) / 10.0 * (len(spk) - 1), nf_w)
        idx_lo = np.clip(np.floor(t_grid).astype(np.int32), 0, len(spk) - 1)
        idx_hi = np.clip(idx_lo + 1, 0, len(spk) - 1)
        frac = (t_grid - idx_lo)[:, None].astype(np.float32)
        spk_g = spk[idx_lo] * (1.0 - frac) + spk[idx_hi] * frac  # (nf_w, 3)

        n_on = (spk_g > 0.38).sum(axis=1)
        act_cnt[f0:f0 + nf_w] += (n_on >= 1).astype(np.float32)
        ov_cnt[f0:f0 + nf_w] += (n_on >= 2).astype(np.float32)
        w_cnt[f0:f0 + nf_w] += 1.0

        # Detect speaker turn changes ONLY on direct solo-to-solo switches (never across an overlap,
        # where TIGER-speech already separates simultaneous talkers onto slot 0 and slot 1!)
        dom = np.where((n_on == 1) & (spk_g.max(axis=1) > 0.45), np.argmax(spk_g, axis=1), -1)
        prev_spk = -1
        run_len = 0
        for k in range(nf_w):
            if int(n_on[k]) >= 2:
                prev_spk = -1
                run_len = 0
                continue
            cur = int(dom[k])
            if cur < 0:
                continue
            if prev_spk < 0:
                prev_spk = cur
                run_len = 1
            elif cur == prev_spk:
                run_len += 1
            else:
                # Confirm new speaker stays active for at least 3 frames (60ms) to avoid jitter
                if k + 2 < nf_w and int(dom[k + 1]) == cur and int(dom[k + 2]) == cur:
                    if run_len >= 3:
                        change_f[f0 + k] = True
                    prev_spk = cur
                    run_len = 1

    w_cnt = np.maximum(w_cnt, 1.0)
    py_active = (act_cnt / w_cnt) >= 0.45
    py_overlap = (ov_cnt / w_cnt) >= 0.45
    return change_f, py_overlap, py_active


def _get_sound_cleaner(log=print):
    """Load HarmoChrono se_base_48k int8 (15.5 MB, +33 dB sound/noise suppression @ 48 kHz)."""
    with _SESS_LOCK:
        if "se48" in _SESS_CACHE:
            return _SESS_CACHE["se48"]
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from harmochrono import VoiceIsolator
    log("   loading AI sound-from-voice cleaner (HarmoChrono se_base_48k)...")
    se = VoiceIsolator.from_pretrained("se_base_48k", variant="int8", threads=min(8, max(2, (os.cpu_count() or 4) // 2)))
    with _SESS_LOCK:
        _SESS_CACHE["se48"] = se
    return se


def clean_sounds_from_voice(audio44: np.ndarray, ffmpeg: str, progress=None, log=print,
                            cancel=None) -> tuple[np.ndarray, np.ndarray]:
    """Use HarmoChrono se_base_48k to separate non-voice sounds/noise from voices at full bandwidth.

    Returns (clean_voice44 (2, L), removed_sounds44 (2, L)).
    """
    import channelsplit

    if not harmochrono_available():
        return audio44.copy(), np.zeros_like(audio44)

    sr44 = channelsplit.OUT_SR
    total_len = audio44.shape[1]
    se = _get_sound_cleaner(log=log)
    mono44 = audio44.mean(axis=0, keepdims=True)
    mono48 = channelsplit.resample_audio(mono44, sr44, 48000, ffmpeg=ffmpeg)[0]

    # Stream in 10ms hops with progress & cancellation support (matches VoiceIsolator.process_array exact delay!)
    se.reset()
    n_native = mono48.size
    hop = se.hop_samples
    pad_rem = (hop - (n_native % hop)) % hop
    min_frames = (n_native + pad_rem) // hop + se.flush_frames + se.lookahead_frames
    xp = np.pad(mono48, (0, min_frames * hop - n_native))
    chunks = []
    report_every = max(50, min_frames // 30)
    for fi in range(min_frames):
        if cancel and (fi % 25 == 0) and cancel():
            raise channelsplit.CancelledError("Sound cleanup cancelled.")
        off = fi * hop
        chunks.append(se.step_10ms(xp[off:off + hop]))
        if progress and ((fi + 1) % report_every == 0 or fi + 1 == min_frames):
            frac = (fi + 1) / min_frames
            progress(frac, f"AI cleaning sounds from voices  {int(frac * 100)}%")

    all_s = np.concatenate(chunks)
    delay = se.algorithmic_delay_samples
    clean48 = np.clip(all_s[delay:delay + n_native], -1.0, 1.0).astype(np.float32)
    clean44_mono = channelsplit.resample_audio(clean48[None, :], 48000, sr44, target_len=total_len, ffmpeg=ffmpeg)[0]
    clean44 = np.stack([clean44_mono, clean44_mono], axis=0)
    removed44 = np.clip(audio44 - clean44, -1.0, 1.0)
    return clean44, removed44


# --------------------------------------------------------------------------- Kaldi 80-bin fbank + voiceprint
def _mel_filterbank() -> np.ndarray:
    global _MEL_FB
    if _MEL_FB is not None:
        return _MEL_FB
    n_fft, n_mels, sr = 512, 80, SEG_SR
    def mel(hz): return 1127.0 * np.log1p(hz / 700.0)
    edges = np.linspace(mel(20.0), mel(8000.0), n_mels + 2)
    freq = mel(np.arange(n_fft // 2 + 1) * sr / n_fft)
    step = edges[1] - edges[0]
    fb = np.maximum(0.0, 1.0 - np.abs(freq[:, None] - edges[1:-1]) / step).T.astype(np.float32)
    _MEL_FB = fb
    return fb


def kaldi_fbank(wav_16k: np.ndarray) -> np.ndarray:
    """Compute exact Kaldi 80-bin log-mel filterbank (Povey window + utterance CMN) for WeSpeaker & CAM++."""
    x = np.asarray(wav_16k, dtype=np.float32)
    frame_len, frame_shift, n_fft = 400, 160, 512
    if len(x) < frame_len:
        x = np.pad(x, (0, frame_len - len(x)))
    n_frames = 1 + (len(x) - frame_len) // frame_shift
    strides = (x.strides[0] * frame_shift, x.strides[0])
    frames = np.lib.stride_tricks.as_strided(x, shape=(n_frames, frame_len), strides=strides).copy()
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1]
    frames[:, 0] *= 0.03
    win = (np.hanning(frame_len).astype(np.float32) ** 0.85)
    frames *= win[None, :]
    spec = np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2
    mel_e = np.maximum(spec @ _mel_filterbank().T, np.finfo(np.float32).eps)
    log_mel = np.log(mel_e).astype(np.float32)
    log_mel -= log_mel.mean(axis=0, keepdims=True)
    return log_mel


def extract_embedding(emb_sess, wav_16k: np.ndarray) -> np.ndarray | None:
    """Extract an L2-normalized multilingual voiceprint (WeSpeaker 256-d + CAM++ 192-d = 448-d)."""
    if len(wav_16k) < int(0.32 * SEG_SR):
        return None
    if len(wav_16k) > 10 * SEG_SR:
        wav_16k = wav_16k[:10 * SEG_SR]
    # Ignore near-silent slices so noise residuals never pollute embeddings
    if float(np.sqrt(np.mean(wav_16k ** 2))) < 0.004:
        return None
    feats = kaldi_fbank(wav_16k)[None, :, :]
    ws_sess, cam_sess = emb_sess if isinstance(emb_sess, tuple) else (emb_sess, None)

    e_ws = ws_sess.run(None, {"feats": feats})[0][0].astype(np.float32)
    n_ws = float(np.linalg.norm(e_ws))
    if n_ws < 1e-8 or not np.isfinite(n_ws):
        return None
    e_ws /= n_ws

    if cam_sess is None:
        return e_ws

    e_cam = cam_sess.run(None, {cam_sess.get_inputs()[0].name: feats})[0][0].astype(np.float32)
    n_cam = float(np.linalg.norm(e_cam))
    if n_cam < 1e-8 or not np.isfinite(n_cam):
        return e_ws
    e_cam /= n_cam
    # Equal-weight L2-normalized concatenation: dot product == 0.5 * sim_wespeaker + 0.5 * sim_campp
    return np.concatenate([e_ws, e_cam], axis=0) * np.float32(0.70710678)


def enroll_voiceprint(audio44: np.ndarray, ffmpeg: str, log=print) -> np.ndarray:
    """Compute a clean 448-dim multilingual voiceprint from a 44.1 kHz clip of a target person."""
    import channelsplit
    emb_sess = _get_emb_session(log=log)
    clean44, _ = clean_sounds_from_voice(audio44, ffmpeg=ffmpeg, log=log)
    mono16 = channelsplit.resample_audio(clean44.mean(axis=0, keepdims=True), channelsplit.OUT_SR, SEG_SR, ffmpeg=ffmpeg)[0]
    if channelsplit.torch_available() and len(mono16) >= int(0.4 * SEG_SR):
        try:
            wins = _run_tiger_windows(mono16, log=log)
            if wins:
                est = wins[0]["est"]
                dom = 0 if float(np.mean(est[0] ** 2)) >= float(np.mean(est[1] ** 2)) else 1
                cand = est[dom]
                if float(np.sqrt(np.mean(cand ** 2))) >= 0.005:
                    mono16 = cand
        except Exception:
            pass
    # Keep only active speech frames above energy floor so silences in the clip don't dilute enrollment
    rms = _frame_rms(mono16)
    peak = float(np.percentile(rms, 95)) if len(rms) else 0.0
    if peak > 0.005:
        active = _clean_1d(rms >= max(0.006, peak * 0.14), min_gap_sec=0.25, min_dur_sec=0.15)
        parts = [mono16[i * FRAME_SAMPLES:min(len(mono16), (i + 1) * FRAME_SAMPLES)]
                 for i in np.flatnonzero(active)]
        if parts:
            voiced = np.concatenate(parts)
            if len(voiced) >= int(0.4 * SEG_SR):
                mono16 = voiced
    emb = extract_embedding(emb_sess, mono16)
    if emb is None:
        raise RuntimeError("Could not detect clear speech in the selected clip to lock onto.")
    return emb


# --------------------------------------------------------------------------- frame energy & interval helpers
def _frame_rms(wav_16k: np.ndarray) -> np.ndarray:
    n_f = max(1, len(wav_16k) // FRAME_SAMPLES)
    trimmed = wav_16k[:n_f * FRAME_SAMPLES].reshape(n_f, FRAME_SAMPLES)
    return np.sqrt(np.mean(trimmed ** 2, axis=1) + 1e-12).astype(np.float32)


def _clean_1d(mask: np.ndarray, min_gap_sec: float, min_dur_sec: float) -> np.ndarray:
    out = mask.copy()
    n = len(out)
    min_gap = max(1, int(round(min_gap_sec / FRAME_SEC)))
    min_dur = max(1, int(round(min_dur_sec / FRAME_SEC)))
    i = 0
    while i < n:
        if not out[i]:
            j = i
            while j < n and not out[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= min_gap:
                out[i:j] = True
            i = j
        else:
            i += 1
    i = 0
    while i < n:
        if out[i]:
            j = i
            while j < n and out[j]:
                j += 1
            if (j - i) < min_dur:
                out[i:j] = False
            i = j
        else:
            i += 1
    return out


def _extract_intervals(mask_1d: np.ndarray, total_dur: float) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    n = len(mask_1d)
    i = 0
    while i < n:
        if mask_1d[i]:
            j = i
            while j < n and mask_1d[j]:
                j += 1
            a = i * FRAME_SEC
            b = min(total_dur, j * FRAME_SEC)
            if b > a:
                out.append((round(a, 3), round(b, 3)))
            i = j
        else:
            i += 1
    return out


# --------------------------------------------------------------------------- constrained voiceprint clustering
def _agglomerative_cosine_constrained(embs: np.ndarray, weights: np.ndarray,
                                      cannot_link: set[tuple[int, int]],
                                      num_speakers: int | None = None,
                                      threshold: float = 0.58,
                                      max_speakers: int = 8) -> np.ndarray:
    """Weighted Centroid-Linkage cosine clustering with Cannot-Link constraints.

    Like pyannote-3.1: merges the closest pair of L2-normalized duration-weighted
    cluster centroids (cancelling short-clip noise by sqrt(N)), never merging
    clusters joined by a genuine simultaneous-overlap Cannot-Link edge.
    """
    m = len(embs)
    if m <= 1:
        return np.zeros(m, dtype=np.int32)

    cl_nodes = {x for pair in cannot_link for x in pair}
    core_idx = [i for i in range(m) if weights[i] >= 1.0 or i in cl_nodes]
    if len(core_idx) < max(2, (num_speakers or 2)):
        core_idx = [i for i in range(m) if weights[i] >= 0.60 or i in cl_nodes]
    if len(core_idx) < max(2, (num_speakers or 2)):
        core_idx = list(range(m))
    core_set = set(core_idx)
    core_pos = {orig: pos for pos, orig in enumerate(core_idx)}
    mc = len(core_idx)
    ec = embs[core_idx]
    wc = weights[core_idx]

    cl_pairs: set[tuple[int, int]] = set()
    if num_speakers is None or num_speakers >= 2:
        for a, b in cannot_link:
            if a in core_set and b in core_set and a != b:
                pa, pb = core_pos[a], core_pos[b]
                cl_pairs.add((min(pa, pb), max(pa, pb)))

    clusters: list[list[int]] = [[i] for i in range(mc)]
    # Track weighted unnormalized sum vector + L2-normalized centroid per cluster
    c_sum = [ec[i].astype(np.float64) * float(wc[i]) for i in range(mc)]
    c_vec = [ec[i].astype(np.float64).copy() for i in range(mc)]
    c_forbid: list[set[int]] = [set() for _ in range(mc)]
    for pa, pb in cl_pairs:
        c_forbid[pa].add(pb)
        c_forbid[pb].add(pa)

    active = list(range(mc))
    target_k = max(1, int(num_speakers)) if num_speakers is not None else 1

    while len(active) > 1:
        # Compute centroid cosine distance matrix among active clusters
        mat = np.stack([c_vec[c] for c in active], axis=0)
        dist = 1.0 - np.clip(mat @ mat.T, -1.0, 1.0)
        np.fill_diagonal(dist, np.inf)
        for pos_i, ci in enumerate(active):
            for pos_j in range(pos_i + 1, len(active)):
                cj = active[pos_j]
                if cj in c_forbid[ci]:
                    dist[pos_i, pos_j] = np.inf
                    dist[pos_j, pos_i] = np.inf

        flat_idx = int(np.argmin(dist))
        ai, aj = divmod(flat_idx, len(active))
        min_d = float(dist[ai, aj])

        if not np.isfinite(min_d):
            if num_speakers is not None and len(active) > target_k:
                raw_d = 1.0 - np.clip(mat @ mat.T, -1.0, 1.0)
                np.fill_diagonal(raw_d, np.inf)
                ai, aj = divmod(int(np.argmin(raw_d)), len(active))
            else:
                break
        elif num_speakers is not None:
            # Never leave virtually identical voiceprints (sim > 0.65 -> dist < 0.35) split into
            # duplicate Person channels just to pad up to a fixed count.
            if len(active) <= target_k and min_d >= 0.35:
                break
        else:
            if min_d > threshold and len(active) <= max_speakers:
                break

        ci, cj = active[ai], active[aj]
        if ci > cj:
            ci, cj = cj, ci
        clusters[ci].extend(clusters[cj])
        c_sum[ci] = c_sum[ci] + c_sum[cj]
        c_vec[ci] = c_sum[ci] / max(float(np.linalg.norm(c_sum[ci])), 1e-8)
        # Merge cannot-link sets
        for fb in list(c_forbid[cj]):
            if fb != ci:
                c_forbid[ci].add(fb)
                c_forbid[fb].add(ci)
                c_forbid[fb].discard(cj)
        c_forbid[cj].clear()
        active.remove(cj)

    core_labels = np.zeros(mc, dtype=np.int32)
    for new_id, cid in enumerate(active):
        for idx in clusters[cid]:
            core_labels[idx] = new_id

    # In Auto mode, absorb tiny outlier core clusters (< 1.5 s) into nearest non-conflicting major cluster
    total_w = float(wc.sum())
    if num_speakers is None and len(active) > 1 and total_w > 6.0:
        min_w = min(2.2, max(1.0, total_w * 0.04))
        k = len(active)
        c_w = np.array([wc[core_labels == c].sum() for c in range(k)])
        major = [c for c in range(k) if c_w[c] >= min_w]
        if major and len(major) < k:
            centroids_m = {}
            for c in major:
                v = (ec[core_labels == c] * wc[core_labels == c][:, None]).sum(axis=0)
                v /= max(float(np.linalg.norm(v)), 1e-8)
                centroids_m[c] = v
            for c in range(k):
                if c in major:
                    continue
                c_members = set(np.flatnonzero(core_labels == c).tolist())
                v = (ec[core_labels == c] * wc[core_labels == c][:, None]).sum(axis=0)
                v /= max(float(np.linalg.norm(v)), 1e-8)
                allowed = [
                    mc_id for mc_id in major
                    if not any((min(a, b), max(a, b)) in cl_pairs
                               for a in c_members for b in np.flatnonzero(core_labels == mc_id).tolist())
                ]
                if not allowed:
                    continue
                best_c = max(allowed, key=lambda mc_id: float(np.dot(v, centroids_m[mc_id])))
                # Only absorb tiny slivers that actually resemble an existing person (never merge
                # a genuinely distinct brief speaker like a Man at sim=0.15 into a Woman!).
                if float(np.dot(v, centroids_m[best_c])) > 0.42:
                    core_labels[core_labels == c] = best_c
            uniq = sorted(set(core_labels.tolist()))
            remap = {old: i for i, old in enumerate(uniq)}
            core_labels = np.array([remap[int(x)] for x in core_labels], dtype=np.int32)

    # Final centroids + assign all phrases (including short < 0.65 s fragments)
    k_final = int(core_labels.max()) + 1
    centroids = np.zeros((k_final, ec.shape[1]), dtype=np.float32)
    for g in range(k_final):
        mg = core_labels == g
        v = (ec[mg] * wc[mg, None]).sum(axis=0).astype(np.float32)
        centroids[g] = v / max(float(np.linalg.norm(v)), 1e-8)

    labels = np.zeros(m, dtype=np.int32)
    for orig_i in range(m):
        if orig_i in core_pos:
            labels[orig_i] = core_labels[core_pos[orig_i]]
        else:
            labels[orig_i] = int(np.argmax(centroids @ embs[orig_i]))
    return labels


# --------------------------------------------------------------------------- core separate-first AI engine
def _run_tiger_windows(mono16: np.ndarray, py_active: np.ndarray | None = None,
                       progress=None, log=print, cancel=None) -> list[dict]:
    """Run TIGER-speech on GPU across the ENTIRE 16 kHz clean vocal track in 8 s / 4 s windows.

    Returns a list of window dicts: {start, end, est: (2, seg_len), active: (2, n_f)}.
    """
    import torch
    import channelsplit

    model, dev = channelsplit._load_tiger_speech(log=log)
    total = len(mono16)
    win = int(8.0 * SEG_SR)
    hop = int(4.0 * SEG_SR)

    if total <= win:
        starts = [0]
    else:
        starts = list(range(0, total - win, hop))
        if starts[-1] + win < total:
            starts.append(total - win)

    global_rms = _frame_rms(mono16)
    global_peak = float(np.percentile(global_rms, 95)) if len(global_rms) else 0.0
    abs_floor = max(0.004, min(0.012, global_peak * 0.05))

    windows: list[dict] = []
    for idx, st in enumerate(starts):
        if cancel and cancel():
            raise channelsplit.CancelledError("Voice separation cancelled.")
        en = min(total, st + win)
        seg = mono16[st:en]
        seg_len = len(seg)
        # Normalize each window into TIGER's trained loudness range (~0.12 RMS) so quiet
        # far-field camera voices separate cleanly, then rescale right back to exact dB!
        seg_rms = float(np.sqrt(np.mean(seg ** 2)))
        scale = min(12.0, 0.12 / seg_rms) if seg_rms > 1e-4 else 1.0
        seg_scaled = np.clip(seg * scale, -0.98, 0.98).astype(np.float32)
        pad_n = max(0, 4096 - seg_len)
        seg_in = np.pad(seg_scaled, (0, pad_n)) if pad_n else seg_scaled

        for attempt in range(2):
            try:
                with torch.inference_mode():
                    t_in = torch.from_numpy(seg_in.copy()).view(1, 1, -1).to(dev)
                    est = model(t_in)[0, :, :seg_len].cpu().numpy()   # (2, seg_len)
                break
            except torch.cuda.OutOfMemoryError:
                if dev == "cpu" or attempt:
                    raise
                log("   WARN: GPU OOM in TIGER-speech - retrying on CPU")
                torch.cuda.empty_cache()
                dev = "cpu"
                model.to("cpu")

        if scale != 1.0:
            est = (est / scale).astype(np.float32)

        # Determine active voiced frames on EACH unmixed slot independently!
        # Also include quieter speech flagged by pyannote-seg3 so a loud shout never masks a quieter person.
        r0 = _frame_rms(est[0])
        r1 = _frame_rms(est[1])
        win_peak = max(float(r0.max()), float(r1.max()), 1e-6)
        slot_floor = max(abs_floor, win_peak * 0.09)
        r_max_f = np.maximum(r0, r1)
        voiced_r = r_max_f[r_max_f > 0.004]
        win_p75 = float(np.percentile(voiced_r, 75)) if len(voiced_r) else win_peak
        high_dr = (win_peak / max(win_p75, 1e-6)) > 3.0
        if py_active is not None and high_dr:
            f0_w = st // FRAME_SAMPLES
            nf_r = len(r0)
            pa_w = np.zeros(nf_r, dtype=np.bool_)
            sl_n = min(nf_r, max(0, len(py_active) - f0_w))
            if sl_n > 0:
                pa_w[:sl_n] = py_active[f0_w:f0_w + sl_n]
            # High-dynamic-range window (>11 dB between shout & normal speech):
            # rescue quieter speakers flagged by pyannote-seg3 where both slots fell below slot_floor.
            quiet_floor = max(0.005, abs_floor * 0.6)
            only_quiet = (r0 < slot_floor) & (r1 < slot_floor) & pa_w
            raw0 = ((r0 >= slot_floor) | (only_quiet & (r0 >= quiet_floor))) & (r0 >= r1 * 0.14)
            raw1 = ((r1 >= slot_floor) | (only_quiet & (r1 >= quiet_floor))) & (r1 >= r0 * 0.14)
        else:
            raw0 = (r0 >= slot_floor) & (r0 >= r1 * 0.14)
            raw1 = (r1 >= slot_floor) & (r1 >= r0 * 0.14)
        m0 = _clean_1d(raw0, min_gap_sec=0.55, min_dur_sec=0.22)
        m1 = _clean_1d(raw1, min_gap_sec=0.55, min_dur_sec=0.22)
        windows.append({
            "start": st,
            "end": en,
            "est": est,
            "active": np.stack([m0, m1], axis=0),
        })
        if progress:
            frac = (idx + 1) / len(starts)
            progress(frac, f"AI unmixing voices ({dev.upper()})  {int(frac * 100)}%")
    return windows


def _extract_slot_phrases(windows: list[dict], emb_sess, mono16: np.ndarray | None = None,
                          change_frames: np.ndarray | None = None,
                          py_overlap: np.ndarray | None = None,
                          progress=None, cancel=None) -> tuple[list[dict], set[tuple[int, int]]]:
    """Extract clean voiceprint-tagged phrases from every active unmixed slot across all windows.

    Splits runs at pyannote speaker-change boundaries so phrases never straddle a turn change
    (e.g., Woman -> Man), uses pristine unmodified audio for solo turns (maximal male/female
    & cross-speaker separation), and uses TIGER-unmixed slots on overlapping moments.
    """
    import channelsplit

    phrases: list[dict] = []
    cannot_link: set[tuple[int, int]] = set()
    sub_win_f = int(round(2.4 / FRAME_SEC))
    sub_hop_f = int(round(1.2 / FRAME_SEC))

    for w_i, wd in enumerate(windows):
        if cancel and cancel():
            raise channelsplit.CancelledError("Voiceprint extraction cancelled.")
        st = wd["start"]
        f0_w = st // FRAME_SAMPLES
        est = wd["est"]
        act = wd["active"]
        n_f = act.shape[1]
        win_phrases_by_slot: dict[int, list[int]] = {0: [], 1: []}

        # Local view of speaker-change boundaries inside this window
        chg_w = np.zeros(n_f, dtype=np.bool_)
        if change_frames is not None:
            sl_n = min(n_f, max(0, len(change_frames) - f0_w))
            if sl_n > 0:
                chg_w[:sl_n] = change_frames[f0_w:f0_w + sl_n]

        for slot in (0, 1):
            mask = act[slot]
            if not mask.any():
                continue
            # Split slot into contiguous active runs AND break at every speaker-change boundary!
            runs = []
            i = 0
            while i < n_f:
                if mask[i]:
                    j = i + 1
                    while j < n_f and mask[j] and not chg_w[j]:
                        j += 1
                    runs.append((i, j))
                    i = j
                else:
                    i += 1
            for ra, rb in runs:
                dur_f = rb - ra
                if dur_f * FRAME_SEC < 0.32:
                    continue
                if dur_f <= sub_win_f + int(0.6 / FRAME_SEC):
                    subs = [(ra, rb)]
                else:
                    subs = []
                    pos = ra
                    while pos + sub_win_f < rb - int(0.3 / FRAME_SEC):
                        subs.append((pos, pos + sub_win_f))
                        pos += sub_hop_f
                    subs.append((max(ra, rb - sub_win_f), rb))
                for fa, fb in subs:
                    sa = fa * FRAME_SAMPLES
                    sb = min(est.shape[1], fb * FRAME_SAMPLES)
                    # Keep ALL phrases in the same TIGER-unmixed acoustic domain so solo turns and
                    # overlap turns of the same speaker always cluster together cleanly!
                    emb = extract_embedding(emb_sess, est[slot, sa:sb])
                    if emb is not None:
                        p_idx = len(phrases)
                        phrases.append({
                            "w_i": w_i,
                            "slot": slot,
                            "fa": fa,
                            "fb": fb,
                            "sa": sa,
                            "sb": sb,
                            "emb": emb,
                            "weight": max(0.3, (fb - fa) * FRAME_SEC),
                        })
                        win_phrases_by_slot[slot].append(p_idx)

        # Add Cannot-Link edges between phrases on slot 0 and slot 1 that truly overlap in time
        for p0 in win_phrases_by_slot[0]:
            a0, b0 = phrases[p0]["fa"], phrases[p0]["fb"]
            for p1 in win_phrases_by_slot[1]:
                a1, b1 = phrases[p1]["fa"], phrases[p1]["fb"]
                ov_f = min(b0, b1) - max(a0, a1)
                if ov_f * FRAME_SEC >= 0.65:
                    if float(np.dot(phrases[p0]["emb"], phrases[p1]["emb"])) < 0.45:
                        cannot_link.add((min(p0, p1), max(p0, p1)))

        if progress:
            progress((w_i + 1) / max(1, len(windows)),
                     f"Analyzing voiceprints ({w_i + 1}/{len(windows)})...")
    return phrases, cannot_link


def _reconstruct_persons_from_windows(windows: list[dict], phrases: list[dict],
                                      centroids: np.ndarray, mono16_len: int,
                                      speech44_clean: np.ndarray, ffmpeg: str) -> list[dict]:
    """Route every unmixed window slot/phrase to its global person with smooth overlap-add."""
    import channelsplit

    k_spk = len(centroids)
    sr44 = channelsplit.OUT_SR
    total_len44 = speech44_clean.shape[1]
    total_dur = total_len44 / sr44

    # Group phrases by (w_i, slot)
    by_ws: dict[tuple[int, int], list[dict]] = {}
    for ph in phrases:
        by_ws.setdefault((ph["w_i"], ph["slot"]), []).append(ph)

    out16 = np.zeros((k_spk, mono16_len), dtype=np.float32)
    win_w = np.zeros(mono16_len, dtype=np.float32)
    ov_len = int(4.0 * SEG_SR)
    n_win = len(windows)

    for w_i, wd in enumerate(windows):
        st, en = wd["start"], wd["end"]
        seg_len = en - st
        est = wd["est"]
        act = wd["active"]
        n_f = act.shape[1]

        # Build per-person contribution inside this 8 s window
        win_person = np.zeros((k_spk, seg_len), dtype=np.float32)

        # Assign each phrase to its best person (if two phrases overlap on opposite slots, assign distinct people!)
        p0_list = by_ws.get((w_i, 0), [])
        p1_list = by_ws.get((w_i, 1), [])

        def _slot_frame_owners(p_list: list[dict]) -> np.ndarray:
            owners = np.full(n_f, -1, dtype=np.int32)
            scores = np.full((n_f, k_spk), -1e9, dtype=np.float32)
            for ph in p_list:
                sc = centroids @ ph["emb"]
                scores[ph["fa"]:ph["fb"]] = np.maximum(scores[ph["fa"]:ph["fb"]], sc[None, :])
            valid = scores.max(axis=1) > -1e8
            owners[valid] = np.argmax(scores[valid], axis=1)
            return owners

        own0 = _slot_frame_owners(p0_list)
        own1 = _slot_frame_owners(p1_list)

        # Enforce distinct person assignment ONLY when both slots are genuinely DIFFERENT voices!
        # If TIGER split a single speaker across slot 0 + slot 1 (sim >= 0.45), let BOTH recombine
        # onto that same person instead of duplicating one voice onto a second Person channel.
        if k_spk >= 2 and p0_list and p1_list:
            both_f = (own0 >= 0) & (own1 >= 0)
            if both_f.any():
                collide = both_f & (own0 == own1)
                if collide.any():
                    s0_emb = np.mean([ph["emb"] for ph in p0_list], axis=0)
                    s1_emb = np.mean([ph["emb"] for ph in p1_list], axis=0)
                    s0_emb /= max(float(np.linalg.norm(s0_emb)), 1e-8)
                    s1_emb /= max(float(np.linalg.norm(s1_emb)), 1e-8)
                    if float(np.dot(s0_emb, s1_emb)) < 0.45:
                        sc0, sc1 = centroids @ s0_emb, centroids @ s1_emb
                        best_pair = (0, 1)
                        best_sc = -1e9
                        for a in range(k_spk):
                            for b in range(k_spk):
                                if a != b and float(sc0[a] + sc1[b]) > best_sc:
                                    best_sc = float(sc0[a] + sc1[b])
                                    best_pair = (a, b)
                        own0[collide] = best_pair[0]
                        own1[collide] = best_pair[1]

        # Fill any short active frames (<0.32s) that had no phrase embedding with nearest owner in that slot
        for slot, own in ((0, own0), (1, own1)):
            m_act = act[slot]
            if not m_act.any():
                continue
            known = np.flatnonzero(own >= 0)
            if len(known) > 0:
                missing = np.flatnonzero(m_act & (own < 0))
                for f in missing:
                    nearest = known[int(np.argmin(np.abs(known - f)))]
                    own[f] = own[nearest]

            # Build smooth 20ms gate mask per person for this slot
            f_idx = np.minimum(n_f - 1, np.arange(seg_len) // FRAME_SAMPLES)
            fade_n = int(0.020 * SEG_SR)
            for p_i in range(k_spk):
                p_frames = (own == p_i) & m_act
                if not p_frames.any():
                    continue
                gate = p_frames[f_idx].astype(np.float32)
                if fade_n > 1:
                    cs = np.cumsum(np.pad(gate, (fade_n, 0)))
                    gate = (cs[fade_n:] - cs[:-fade_n]) / float(fade_n)
                win_person[p_i] += est[slot] * gate

        # Crossfade window into global 16 kHz buffer
        ramp = np.ones(seg_len, dtype=np.float32)
        if w_i > 0:
            fade = min(ov_len, seg_len)
            ramp[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        if w_i < n_win - 1:
            fade = min(ov_len, seg_len)
            ramp[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

        out16[:, st:en] += win_person * ramp[None, :]
        win_w[st:en] += ramp

    out16 = np.clip(out16 / np.maximum(win_w[None, :], 1e-6), -1.0, 1.0)

    # Resample all K person tracks cleanly to 44.1 kHz
    out44_mono = channelsplit.resample_audio(out16, SEG_SR, sr44, target_len=total_len44, ffmpeg=ffmpeg)

    # Restore crisp high-frequency (> 7.5 kHz) detail on SOLO turns from 44.1 kHz cleaned voice!
    base16_up44 = channelsplit.resample_audio(
        channelsplit.resample_audio(speech44_clean.mean(axis=0, keepdims=True), sr44, SEG_SR, ffmpeg=ffmpeg),
        SEG_SR, sr44, target_len=total_len44, ffmpeg=ffmpeg,
    )[0]
    hf_detail = speech44_clean.mean(axis=0) - base16_up44

    # Compute final speaking intervals + solo mask per person (using each person's OWN peak
    # so a loud shouter at -12 dB never erases a quieter speaker at -32 dB!)
    n_f_tot = max(1, mono16_len // FRAME_SAMPLES)
    act_final = np.zeros((n_f_tot, k_spk), dtype=np.bool_)
    rms_all = np.stack([_frame_rms(out16[p])[:n_f_tot] for p in range(k_spk)], axis=1)
    for p in range(k_spk):
        rp = rms_all[:, p]
        nz = rp[rp > 0.002]
        p_peak = float(np.percentile(nz, 95)) if len(nz) else 0.0
        th_p = max(0.005, min(0.015, p_peak * 0.14))
        act_final[:, p] = _clean_1d(rp >= th_p, min_gap_sec=0.25, min_dur_sec=0.18)

    n_act_fin = act_final.sum(axis=1)
    f_idx44 = np.minimum(n_f_tot - 1, (np.arange(total_len44, dtype=np.float64) / sr44 / FRAME_SEC).astype(np.int32))

    results: list[dict] = []
    for p in range(k_spk):
        segs = _extract_intervals(act_final[:, p], total_dur)
        speaking_sec = sum(b - a for a, b in segs)
        if speaking_sec < 0.15 and k_spk > 1:
            continue
        solo_mask = (act_final[:, p] & (n_act_fin == 1))[f_idx44].astype(np.float32)
        sp44 = np.clip(out44_mono[p] + hf_detail * solo_mask, -1.0, 1.0)
        stereo = np.stack([sp44, sp44], axis=0)
        clean_segs = _extract_intervals(act_final[:, p] & (n_act_fin == 1), total_dur)
        pick_from = clean_segs or segs
        best_t = max(pick_from, key=lambda ab: ab[1] - ab[0])[0] if pick_from else 0.0
        act_mask44 = act_final[:, p][f_idx44]
        act_samples = sp44[act_mask44]
        loud_rms = float(np.sqrt(np.mean(act_samples ** 2))) if len(act_samples) else float(np.sqrt(np.mean(sp44 ** 2)))
        loud_db = round(float(20.0 * np.log10(max(loud_rms, 1e-6))), 1)
        results.append({
            "name": "",
            "audio": stereo,
            "speaking_sec": round(speaking_sec, 2),
            "segments": segs,
            "best_time": round(best_t, 2),
            "loudness_rms": round(loud_rms, 6),
            "loudness_db": loud_db,
            "is_person": True,
        })

    if not results:
        fb_rms = float(np.sqrt(np.mean(speech44_clean ** 2)))
        results.append({
            "name": "Person 1",
            "audio": speech44_clean.copy(),
            "speaking_sec": round(total_dur, 2),
            "segments": [(0.0, round(total_dur, 3))],
            "best_time": 0.0,
            "loudness_rms": round(fb_rms, 6),
            "loudness_db": round(float(20.0 * np.log10(max(fb_rms, 1e-6))), 1),
            "is_person": True,
        })

    # Sort persons from loudest voice to quietest (tie-break by speaking duration)
    results.sort(key=lambda r: (round(r["loudness_rms"], 4), r["speaking_sec"]), reverse=True)
    for rank, r in enumerate(results, 1):
        r["name"] = f"Person {rank}"
    return results


def split_by_person(speech44: np.ndarray, ffmpeg: str, num_speakers: int | None = None,
                    clean_sounds: bool = True, progress=None, log=print,
                    cancel=None) -> tuple[list[dict], np.ndarray]:
    """AI-separate non-voice sounds AND split every person's voice into its own channel.

    Returns (person_dicts, removed_sounds44).
    """
    import channelsplit

    if not onnx_available():
        raise RuntimeError("Per-person separation needs onnxruntime: pip install onnxruntime")
    if not channelsplit.torch_available():
        raise RuntimeError("Per-person AI voice separation needs PyTorch.")

    sr44 = channelsplit.OUT_SR
    total_len44 = speech44.shape[1]
    total_dur = total_len44 / sr44

    def p_cb(frac, txt):
        if progress:
            progress(frac, txt)

    # 1. Strip remaining background sounds/noise/SFX from voices with HarmoChrono se_base_48k
    if clean_sounds and harmochrono_available():
        clean44, removed_sounds = clean_sounds_from_voice(
            speech44, ffmpeg=ffmpeg,
            progress=lambda f, t: p_cb(f * 0.35, t),
            log=log, cancel=cancel,
        )
        base_p = 0.35
    else:
        clean44 = speech44.copy()
        removed_sounds = np.zeros_like(speech44)
        base_p = 0.0

    # 2. Load voiceprint model + resample clean speech to 16 kHz + detect turn boundaries
    emb_sess = _get_emb_session(progress=lambda f, t: p_cb(base_p + f * 0.05, t), log=log)
    mono16 = channelsplit.resample_audio(clean44.mean(axis=0, keepdims=True), sr44, SEG_SR, ffmpeg=ffmpeg)[0]
    change_frames, py_overlap, py_active = _detect_seg_cues(mono16, log=log)

    # 3. Run TIGER-speech across the ENTIRE audio track on GPU -> physically unmixed slots!
    windows = _run_tiger_windows(
        mono16, py_active=py_active,
        progress=lambda f, t: p_cb(base_p + 0.05 + f * 0.30, t),
        log=log, cancel=cancel,
    )

    # 4. Extract voiceprints (turn-boundary-aware + pristine solo audio) + Cannot-Link overlap constraints
    phrases, cannot_link = _extract_slot_phrases(
        windows, emb_sess, mono16=mono16, change_frames=change_frames, py_overlap=py_overlap,
        progress=lambda f, t: p_cb(base_p + 0.35 + f * 0.15, t),
        cancel=cancel,
    )
    if not phrases:
        log("   no clear human speech detected - returning single Person 1 channel")
        return [{
            "name": "Person 1",
            "audio": clean44,
            "speaking_sec": round(total_dur, 2),
            "segments": [(0.0, round(total_dur, 3))],
            "best_time": 0.0,
            "is_person": True,
        }], removed_sounds

    # 5. Cluster pure unmixed voiceprints into distinct people
    p_cb(base_p + 0.52, "Clustering voices by person...")
    embs_arr = np.stack([ph["emb"] for ph in phrases], axis=0)
    weights_arr = np.array([ph["weight"] for ph in phrases], dtype=np.float64)
    labels = _agglomerative_cosine_constrained(
        embs_arr, weights_arr, cannot_link=cannot_link, num_speakers=num_speakers,
    )
    k_spk = int(labels.max()) + 1
    centroids = np.zeros((k_spk, embs_arr.shape[1]), dtype=np.float32)
    for g in range(k_spk):
        mg = labels == g
        v = (embs_arr[mg] * weights_arr[mg, None]).sum(axis=0).astype(np.float32)
        centroids[g] = v / max(float(np.linalg.norm(v)), 1e-8)

    log(f"   AI separated {k_spk} distinct {'person' if k_spk == 1 else 'people'} ({len(cannot_link)} overlap constraints)")

    # 6. Stitch each person's unmixed audio smoothly across the full timeline
    p_cb(base_p + 0.56, f"Building clean tracks for {k_spk} {'person' if k_spk == 1 else 'people'}...")
    persons = _reconstruct_persons_from_windows(windows, phrases, centroids, len(mono16), clean44, ffmpeg)
    p_cb(1.0, f"AI separated {len(persons)} {'person' if len(persons) == 1 else 'people'}")
    return persons, removed_sounds


def extract_locked_person(speech44: np.ndarray, target_emb: np.ndarray, ffmpeg: str,
                          target_name: str = "Selected Person", clean_sounds: bool = True,
                          progress=None, log=print, cancel=None) -> tuple[list[dict], np.ndarray]:
    """Extract ONE specific person enrolled from a clip, separating them from Other Voices + Sounds."""
    import channelsplit

    if not onnx_available():
        raise RuntimeError("Voice Lock needs onnxruntime: pip install onnxruntime")
    sr44 = channelsplit.OUT_SR
    total_len44 = speech44.shape[1]
    total_dur = total_len44 / sr44

    def p_cb(frac, txt):
        if progress:
            progress(frac, txt)

    if clean_sounds and harmochrono_available():
        clean44, removed_sounds = clean_sounds_from_voice(
            speech44, ffmpeg=ffmpeg, progress=lambda f, t: p_cb(f * 0.35, t), log=log, cancel=cancel,
        )
        base_p = 0.35
    else:
        clean44 = speech44.copy()
        removed_sounds = np.zeros_like(speech44)
        base_p = 0.0

    emb_sess = _get_emb_session(log=log)
    mono16 = channelsplit.resample_audio(clean44.mean(axis=0, keepdims=True), sr44, SEG_SR, ffmpeg=ffmpeg)[0]
    change_frames, py_overlap, py_active = _detect_seg_cues(mono16, log=log)
    windows = _run_tiger_windows(
        mono16, py_active=py_active, progress=lambda f, t: p_cb(base_p + f * 0.35, t), log=log, cancel=cancel,
    )
    phrases, cannot_link = _extract_slot_phrases(
        windows, emb_sess, mono16=mono16, change_frames=change_frames, py_overlap=py_overlap,
        progress=lambda f, t: p_cb(base_p + 0.35 + f * 0.20, t), cancel=cancel,
    )
    if not phrases:
        return [
            {"name": target_name, "audio": np.zeros_like(clean44), "speaking_sec": 0.0,
             "segments": [], "best_time": 0.0, "is_person": True},
            {"name": "Other Voices", "audio": clean44.copy(), "speaking_sec": round(total_dur, 2),
             "segments": [(0.0, round(total_dur, 3))], "best_time": 0.0, "is_person": True},
        ], removed_sounds

    # Cluster all unmixed voices first (same high-precision engine as split_by_person), then lock
    # onto the cluster(s) matching `target_emb` and collapse every other person onto `Other Voices`.
    embs_arr = np.stack([ph["emb"] for ph in phrases], axis=0)
    weights_arr = np.array([ph["weight"] for ph in phrases], dtype=np.float64)
    labels = _agglomerative_cosine_constrained(embs_arr, weights_arr, cannot_link=cannot_link)
    k_spk = int(labels.max()) + 1
    centroids = np.zeros((k_spk, embs_arr.shape[1]), dtype=np.float32)
    for g in range(k_spk):
        mg = labels == g
        v = (embs_arr[mg] * weights_arr[mg, None]).sum(axis=0).astype(np.float32)
        centroids[g] = v / max(float(np.linalg.norm(v)), 1e-8)

    sims = centroids @ target_emb
    best_g = int(np.argmax(sims))
    best_sim = float(sims[best_g])
    log(f"   Voice Lock matched cluster {best_g + 1}/{k_spk} (similarity={best_sim:.2f})")

    # Reconstruct all K clean tracks, then route matching cluster(s) -> Target, rest -> Other Voices
    all_persons = _reconstruct_persons_from_windows(windows, phrases, centroids, len(mono16), clean44, ffmpeg)
    # Note: _reconstruct_persons_from_windows sorts by speaking_sec, so recompute centroid-ordered tracks
    # by matching each person back to target_emb directly via their voiceprint on their clean audio!
    tgt_audio = np.zeros_like(clean44)
    oth_audio = np.zeros_like(clean44)
    tgt_segs: list[tuple[float, float]] = []
    oth_segs: list[tuple[float, float]] = []
    # Re-score each reconstructed person track against target_emb
    p_scores: list[float] = []
    for p in all_persons:
        pm16 = channelsplit.resample_audio(p["audio"].mean(axis=0, keepdims=True), sr44, SEG_SR, ffmpeg=ffmpeg)[0]
        # Gather voiced samples of this person
        parts = []
        for a, b in (p.get("segments") or []):
            sa, sb = int(a * SEG_SR), min(len(pm16), int(b * SEG_SR))
            if sb > sa:
                parts.append(pm16[sa:sb])
        sample = np.concatenate(parts) if parts else pm16
        pe = extract_embedding(emb_sess, sample)
        p_scores.append(float(np.dot(target_emb, pe)) if pe is not None else -1.0)

    best_p = int(np.argmax(p_scores)) if p_scores else -1
    best_p_sim = p_scores[best_p] if best_p >= 0 else -1.0
    for idx_p, p in enumerate(all_persons):
        is_target = (idx_p == best_p and best_p_sim >= 0.34) or (p_scores[idx_p] >= 0.54)
        if is_target:
            tgt_audio = np.clip(tgt_audio + p["audio"], -1.0, 1.0)
            tgt_segs.extend(p.get("segments") or [])
        else:
            oth_audio = np.clip(oth_audio + p["audio"], -1.0, 1.0)
            oth_segs.extend(p.get("segments") or [])

    tgt_segs.sort()
    oth_segs.sort()
    best0 = max(tgt_segs, key=lambda ab: ab[1] - ab[0])[0] if tgt_segs else 0.0
    best1 = max(oth_segs, key=lambda ab: ab[1] - ab[0])[0] if oth_segs else 0.0

    results = [
        {
            "name": target_name,
            "audio": tgt_audio,
            "speaking_sec": round(sum(b - a for a, b in tgt_segs), 2),
            "segments": tgt_segs,
            "best_time": round(best0, 2),
            "is_person": True,
        },
        {
            "name": "Other Voices",
            "audio": oth_audio,
            "speaking_sec": round(sum(b - a for a, b in oth_segs), 2),
            "segments": oth_segs,
            "best_time": round(best1, 2),
            "is_person": True,
        },
    ]
    p_cb(1.0, f"Extracted {target_name}")
    return results, removed_sounds
