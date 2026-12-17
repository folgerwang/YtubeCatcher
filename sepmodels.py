"""Pure-PyTorch audio separation models for YtubeCatcher Channel Splitter.

Self-contained inference definitions whose parameter names match the released
pretrained checkpoints directly (no look2hear or speechbrain packages required):
  - TIGER       : 2-speaker speech separation at 16 kHz (JusperLee/TIGER-speech, Apache-2.0)
  - TIGERDNR    : 3-stem cinematic separation (Speech / SFX / Music) at 44.1 kHz
                  (JusperLee/TIGER-DnR, Apache-2.0)
  - SepFormer   : 3-speaker speech separation at 8 kHz (speechbrain/sepformer-wsj03mix, Apache-2.0)
                  and 2-speaker reverberant separation at 16 kHz (speechbrain/sepformer-whamr16k)
"""
from __future__ import annotations

import copy
import json
import math
import os
import struct
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- safe weights + download
def load_safetensors(path: str) -> dict[str, torch.Tensor]:
    """Load a .safetensors checkpoint using safetensors if available, else pure Python."""
    try:
        from safetensors.torch import load_file
        return load_file(path, device="cpu")
    except ImportError:
        pass
    _DTYPES = {
        "F32": np.float32, "F16": np.float16, "F64": np.float64,
        "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8, "U8": np.uint8,
        "BOOL": np.bool_,
    }
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        raw = f.read()
    tensors: dict[str, torch.Tensor] = {}
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        start, end = meta["data_offsets"]
        shape = meta["shape"]
        dt = meta["dtype"]
        chunk = raw[start:end]
        if dt == "BF16":
            arr = np.frombuffer(chunk, dtype=np.uint16).copy()
            t = torch.from_numpy(arr).view(torch.bfloat16).reshape(shape)
        else:
            arr = np.frombuffer(chunk, dtype=_DTYPES[dt]).copy().reshape(shape)
            t = torch.from_numpy(arr)
        tensors[key] = t
    return tensors


def download_file(url: str, dst: str, label: str = "", progress=None) -> str:
    """Download url to dst atomically (.part -> rename) if not already present."""
    if os.path.isfile(dst) and os.path.getsize(dst) > 1024:
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    part = dst + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "YtubeCatcher"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(part, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        got = 0
        while True:
            buf = resp.read(262144)
            if not buf:
                break
            out.write(buf)
            got += len(buf)
            if progress and total:
                frac = min(1.0, got / total)
                mb = got / 1_048_576
                tot_mb = total / 1_048_576
                progress(frac, f"Downloading {label or os.path.basename(dst)}  {mb:.1f} / {tot_mb:.1f} MB")
    os.replace(part, dst)
    return dst


# --------------------------------------------------------------------------- TIGER (speech & DnR)
def _glob_ln(n_out: int) -> nn.GroupNorm:
    return nn.GroupNorm(1, n_out, eps=1e-8)


class _LayerNorm4D(nn.Module):
    def __init__(self, input_dimension: tuple[int, int], eps: float = 1e-5):
        super().__init__()
        param_size = [1, input_dimension[0], 1, input_dimension[1]]
        self.dim = (1, 3) if param_size[-1] > 1 else (1,)
        self.gamma = nn.Parameter(torch.ones(*param_size, dtype=torch.float32))
        self.beta = nn.Parameter(torch.zeros(*param_size, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=self.dim, keepdim=True)
        std = torch.sqrt(x.var(dim=self.dim, unbiased=False, keepdim=True) + self.eps)
        return ((x - mu) / std) * self.gamma + self.beta


class _ConvNormAct(nn.Module):
    def __init__(self, n_in: int, n_out: int, k_size: int, stride: int = 1, groups: int = 1):
        super().__init__()
        padding = (k_size - 1) // 2
        self.conv = nn.Conv1d(n_in, n_out, k_size, stride=stride, padding=padding, bias=True, groups=groups)
        self.norm = _glob_ln(n_out)
        self.act = nn.PReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class _ConvNorm(nn.Module):
    def __init__(self, n_in: int, n_out: int, k_size: int, stride: int = 1, groups: int = 1, bias: bool = True):
        super().__init__()
        padding = (k_size - 1) // 2
        self.conv = nn.Conv1d(n_in, n_out, k_size, stride=stride, padding=padding, bias=bias, groups=groups)
        self.norm = _glob_ln(n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.conv(x))


class _ATTConvActNorm(nn.Module):
    def __init__(self, in_chan: int, out_chan: int, kernel_size: int = 1, n_freqs: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_chan, out_chan, kernel_size=kernel_size, stride=1, padding="same", bias=True)
        self.act = nn.PReLU()
        self.norm = _LayerNorm4D((out_chan, n_freqs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.act(self.conv(x)))


class _DilatedConvNorm(nn.Module):
    def __init__(self, n_in: int, n_out: int, k_size: int, stride: int = 1, d: int = 1, groups: int = 1):
        super().__init__()
        self.conv = nn.Conv1d(n_in, n_out, k_size, stride=stride, dilation=d,
                              padding=((k_size - 1) // 2) * d, groups=groups)
        self.norm = _glob_ln(n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.conv(x))


class _Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_size: int, drop: float = 0.1):
        super().__init__()
        self.fc1 = _ConvNorm(in_features, hidden_size, 1, bias=False)
        self.dwconv = nn.Conv1d(hidden_size, hidden_size, 5, 1, 2, bias=True, groups=hidden_size)
        self.act = nn.ReLU()
        self.fc2 = _ConvNorm(hidden_size, in_features, 1, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.act(self.dwconv(self.fc1(x))))
        return self.drop(self.fc2(x))


class _InjectionMultiSum(nn.Module):
    def __init__(self, inp: int, oup: int, kernel: int = 1):
        super().__init__()
        groups = inp if inp == oup else 1
        self.local_embedding = _ConvNorm(inp, oup, kernel, groups=groups, bias=False)
        self.global_embedding = _ConvNorm(inp, oup, kernel, groups=groups, bias=False)
        self.global_act = _ConvNorm(inp, oup, kernel, groups=groups, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x_l: torch.Tensor, x_g: torch.Tensor) -> torch.Tensor:
        t = x_l.shape[2]
        local_feat = self.local_embedding(x_l)
        sig_act = F.interpolate(self.act(self.global_act(x_g)), size=t, mode="nearest")
        global_feat = F.interpolate(self.global_embedding(x_g), size=t, mode="nearest")
        return local_feat * sig_act + global_feat


class _UConvBlock(nn.Module):
    def __init__(self, out_channels: int = 128, in_channels: int = 512, upsampling_depth: int = 4):
        super().__init__()
        self.proj_1x1 = _ConvNormAct(out_channels, in_channels, 1, stride=1, groups=1)
        self.depth = upsampling_depth
        self.spp_dw = nn.ModuleList([
            _DilatedConvNorm(in_channels, in_channels, k_size=5, stride=1 if i == 0 else 2,
                             groups=in_channels, d=1)
            for i in range(upsampling_depth)
        ])
        self.loc_glo_fus = nn.ModuleList([_InjectionMultiSum(in_channels, in_channels) for _ in range(upsampling_depth)])
        self.res_conv = nn.Conv1d(in_channels, out_channels, 1)
        self.globalatt = _Mlp(in_channels, in_channels, drop=0.1)
        self.last_layer = nn.ModuleList([_InjectionMultiSum(in_channels, in_channels, 5)
                                         for _ in range(upsampling_depth - 1)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        output1 = self.proj_1x1(x)
        output = [self.spp_dw[0](output1)]
        for k in range(1, self.depth):
            output.append(self.spp_dw[k](output[-1]))
        target_len = output[-1].shape[-1]
        global_f = torch.zeros_like(output[-1])
        for fea in output:
            global_f = global_f + F.adaptive_avg_pool1d(fea, output_size=target_len)
        global_f = self.globalatt(global_f)
        x_fused = [self.loc_glo_fus[idx](output[idx], global_f) for idx in range(self.depth)]
        expanded = None
        for i in range(self.depth - 2, -1, -1):
            if i == self.depth - 2:
                expanded = self.last_layer[i](x_fused[i], x_fused[i - 1])
            else:
                expanded = self.last_layer[i](x_fused[i], expanded)
        return self.res_conv(expanded) + residual


class _MultiHeadSelfAttention2D(nn.Module):
    def __init__(self, in_chan: int, n_freqs: int, n_head: int = 4, hid_chan: int = 4, dim: int = 4):
        super().__init__()
        self.in_chan = in_chan
        self.n_head = n_head
        self.dim = dim
        self.Queries = nn.ModuleList([_ATTConvActNorm(in_chan, hid_chan, 1, n_freqs) for _ in range(n_head)])
        self.Keys = nn.ModuleList([_ATTConvActNorm(in_chan, hid_chan, 1, n_freqs) for _ in range(n_head)])
        self.Values = nn.ModuleList([_ATTConvActNorm(in_chan, in_chan // n_head, 1, n_freqs) for _ in range(n_head)])
        self.attn_concat_proj = _ATTConvActNorm(in_chan, in_chan, 1, n_freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dim == 4:
            x = x.transpose(-2, -1).contiguous()
        bsz, _, time, freq = x.size()
        residual = x
        q = torch.cat([m(x) for m in self.Queries], dim=0).transpose(1, 2).flatten(start_dim=2)
        k = torch.cat([m(x) for m in self.Keys], dim=0).transpose(1, 2).flatten(start_dim=2)
        v = torch.cat([m(x) for m in self.Values], dim=0).transpose(1, 2)
        old_shape = v.shape
        v = v.flatten(start_dim=2)
        emb_dim = q.shape[-1]
        attn = F.softmax(torch.matmul(q, k.transpose(1, 2)) / (emb_dim ** 0.5), dim=2)
        v = torch.matmul(attn, v).reshape(old_shape).transpose(1, 2)
        head_c = v.shape[1]
        out = v.view(self.n_head, bsz, head_c, time, freq).transpose(0, 1).contiguous()
        out = self.attn_concat_proj(out.view(bsz, self.n_head * head_c, time, freq)) + residual
        if self.dim == 4:
            out = out.transpose(-2, -1).contiguous()
        return out


class _Recurrent(nn.Module):
    def __init__(self, out_channels: int, in_channels: int, nband: int, upsampling_depth: int,
                 n_head: int, att_hid_chan: int, num_blocks: int):
        super().__init__()
        self.nband = nband
        self.freq_path = nn.ModuleList([
            _UConvBlock(out_channels, in_channels, upsampling_depth),
            _MultiHeadSelfAttention2D(out_channels, 1, n_head=n_head, hid_chan=att_hid_chan, dim=4),
            _LayerNorm4D((out_channels, 1)),
        ])
        self.frame_path = nn.ModuleList([
            _UConvBlock(out_channels, in_channels, upsampling_depth),
            _MultiHeadSelfAttention2D(out_channels, 1, n_head=n_head, hid_chan=att_hid_chan, dim=4),
            _LayerNorm4D((out_channels, 1)),
        ])
        self.iter = num_blocks
        self.concat_block = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1, 1, groups=out_channels),
            nn.PReLU(),
        )

    def _freq_time(self, x: torch.Tensor, bsz: int, nband: int, feat: int, frames: int) -> torch.Tensor:
        res1 = x
        f_in = x.permute(0, 3, 1, 2).contiguous().view(bsz * frames, feat, nband)
        freq_fea = self.freq_path[0](f_in).view(bsz, frames, feat, nband).permute(0, 2, 1, 3).contiguous()
        freq_fea = self.freq_path[2](self.freq_path[1](freq_fea)).permute(0, 1, 3, 2).contiguous()
        x = freq_fea + res1
        res2 = x
        t_in = x.permute(0, 2, 1, 3).contiguous().view(bsz * nband, feat, frames)
        frame_fea = self.frame_path[0](t_in).view(bsz, nband, feat, frames).permute(0, 2, 1, 3).contiguous()
        frame_fea = self.frame_path[2](self.frame_path[1](frame_fea))
        return frame_fea + res2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, nband, feat, frames = x.shape
        x = x.permute(0, 2, 1, 3).contiguous()
        mixture = x
        for i in range(self.iter):
            inp = x if i == 0 else self.concat_block(mixture + x)
            x = self._freq_time(inp, bsz, nband, feat, frames)
        return x.permute(0, 2, 1, 3).contiguous()


class TIGER(nn.Module):
    """TIGER band-split time-frequency separator (speech or DnR sub-head)."""

    def __init__(self, out_channels=128, in_channels=256, num_blocks=8, upsampling_depth=5,
                 att_n_head=4, att_hid_chan=4, win=640, stride=160, num_sources=2,
                 sample_rate=16000, dnr_bands=False):
        super().__init__()
        self.sample_rate = sample_rate
        self.win = win
        self.stride = stride
        self.enc_dim = win // 2 + 1
        self.feature_dim = out_channels
        self.num_output = num_sources
        self.eps = torch.finfo(torch.float32).eps

        nyq = sample_rate / 2.0
        if dnr_bands:
            bw = ([int(math.floor(50 / nyq * self.enc_dim))] * 20
                  + [int(math.floor(100 / nyq * self.enc_dim))] * 10
                  + [int(math.floor(250 / nyq * self.enc_dim))] * 8
                  + [int(math.floor(500 / nyq * self.enc_dim))] * 8
                  + [int(math.floor(1000 / nyq * self.enc_dim))] * 8
                  + [int(math.floor(2000 / nyq * self.enc_dim))] * 2)
        else:
            bw = ([int(math.floor(25 / nyq * self.enc_dim))] * 40
                  + [int(math.floor(100 / nyq * self.enc_dim))] * 10
                  + [int(math.floor(250 / nyq * self.enc_dim))] * 8
                  + [int(math.floor(500 / nyq * self.enc_dim))] * 8)
        bw.append(self.enc_dim - sum(bw))
        self.band_width = bw
        self.nband = len(bw)

        self.BN = nn.ModuleList([
            nn.Sequential(nn.GroupNorm(1, b * 2, self.eps), nn.Conv1d(b * 2, out_channels, 1))
            for b in self.band_width
        ])
        self.separator = _Recurrent(out_channels, in_channels, self.nband, upsampling_depth,
                                    att_n_head, att_hid_chan, num_blocks)
        self.mask = nn.ModuleList([
            nn.Sequential(nn.PReLU(), nn.Conv1d(out_channels, b * 4 * num_sources, 1, groups=num_sources))
            for b in self.band_width
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.view(1, 1, -1)
        elif x.ndim == 2:
            x = x.unsqueeze(1)
        bsz, nch, nsample = x.shape
        flat = x.reshape(bsz * nch, nsample)
        window = torch.hann_window(self.win, device=flat.device, dtype=flat.dtype)
        spec = torch.stft(flat, n_fft=self.win, hop_length=self.stride, window=window, return_complex=True)
        spec_ri = torch.stack([spec.real, spec.imag], 1)

        sub_feats = []
        sub_specs = []
        idx = 0
        for i, bw in enumerate(self.band_width):
            seg_ri = spec_ri[:, :, idx:idx + bw].contiguous()
            sub_specs.append(spec[:, idx:idx + bw])
            sub_feats.append(self.BN[i](seg_ri.view(bsz * nch, bw * 2, -1)))
            idx += bw
        subband_feature = torch.stack(sub_feats, 1)
        sep_out = self.separator(subband_feature)

        sep_specs = []
        for i, bw in enumerate(self.band_width):
            m = self.mask[i](sep_out[:, i]).view(bsz * nch, 2, 2, self.num_output, bw, -1)
            mask = m[:, 0] * torch.sigmoid(m[:, 1])
            mr, mi = mask[:, 0], mask[:, 1]
            mr = mr - (mr.sum(1, keepdim=True) - 1.0) / self.num_output
            mi = mi - mi.sum(1, keepdim=True) / self.num_output
            sr = sub_specs[i].real.unsqueeze(1)
            si = sub_specs[i].imag.unsqueeze(1)
            sep_specs.append(torch.complex(sr * mr - si * mi, sr * mi + si * mr))

        full_spec = torch.cat(sep_specs, 2).view(bsz * nch * self.num_output, self.enc_dim, -1)
        out = torch.istft(full_spec, n_fft=self.win, hop_length=self.stride, window=window, length=nsample)
        return out.view(bsz * nch, self.num_output, nsample)


class TIGERDNR(nn.Module):
    """TIGER-DnR: separates 44.1 kHz audio into Speech (dialog), SFX (effect), and Music."""

    def __init__(self, out_channels=132, in_channels=256, num_blocks=8, upsampling_depth=5,
                 att_n_head=4, att_hid_chan=4, win=2048, stride=512, num_sources=3, sample_rate=44100):
        super().__init__()
        self.sr = sample_rate
        kw = dict(out_channels=out_channels, in_channels=in_channels, num_blocks=num_blocks,
                  upsampling_depth=upsampling_depth, att_n_head=att_n_head, att_hid_chan=att_hid_chan,
                  win=win, stride=stride, num_sources=num_sources, sample_rate=sample_rate, dnr_bands=True)
        self.dialog = TIGER(**kw)
        self.effect = TIGER(**kw)
        self.music = TIGER(**kw)

    def forward_chunk(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Separate a single chunk x: [B, 1, T] -> (dialog, music, effect), each [B, T]."""
        dialog = self.dialog(x)[:, 2]
        effect = self.effect(x)[:, 1]
        music = self.music(x)[:, 0]
        return dialog, music, effect


# --------------------------------------------------------------------------- SepFormer (SpeechBrain compatible)
class _SBLayerNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)


class _SBMultiheadAttention(nn.Module):
    def __init__(self, nhead: int, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.att = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = x.permute(1, 0, 2)
        out, _ = self.att(q, q, q, need_weights=False)
        return out.permute(1, 0, 2)


class _SBPositionalwiseFFN(nn.Module):
    def __init__(self, d_ffn: int, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffn, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ffn(x)


class _SBTransformerEncoderLayer(nn.Module):
    def __init__(self, d_ffn: int, nhead: int, d_model: int, dropout: float = 0.0, normalize_before: bool = True):
        super().__init__()
        self.self_att = _SBMultiheadAttention(nhead, d_model, dropout=dropout)
        self.pos_ffn = _SBPositionalwiseFFN(d_ffn, d_model, dropout=dropout)
        self.norm1 = _SBLayerNorm(d_model, eps=1e-6)
        self.norm2 = _SBLayerNorm(d_model, eps=1e-6)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.normalize_before = normalize_before

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        s1 = self.norm1(src) if self.normalize_before else src
        src = src + self.dropout1(self.self_att(s1))
        if not self.normalize_before:
            src = self.norm1(src)
        s2 = self.norm2(src) if self.normalize_before else src
        out = src + self.dropout2(self.pos_ffn(s2))
        if not self.normalize_before:
            out = self.norm2(out)
        return out


class _SBTransformerEncoder(nn.Module):
    def __init__(self, num_layers: int, nhead: int, d_ffn: int, d_model: int, normalize_before: bool = True):
        super().__init__()
        self.layers = nn.ModuleList([
            _SBTransformerEncoderLayer(d_ffn, nhead, d_model, dropout=0.0, normalize_before=normalize_before)
            for _ in range(num_layers)
        ])
        self.norm = _SBLayerNorm(d_model, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class _SBPositionalEncoding(nn.Module):
    def __init__(self, input_size: int, max_len: int = 2500):
        super().__init__()
        pe = torch.zeros(max_len, input_size)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, input_size, 2).float() * -(math.log(10000.0) / input_size))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.size(1)
        if n <= self.pe.size(1):
            return self.pe[:, :n]
        pos = torch.arange(0, n, device=x.device, dtype=x.dtype).unsqueeze(1)
        d = self.pe.size(2)
        div = torch.exp(torch.arange(0, d, 2, device=x.device, dtype=x.dtype) * -(math.log(10000.0) / d))
        pe = torch.zeros(1, n, d, device=x.device, dtype=x.dtype)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        return pe


class _SBTransformerBlock(nn.Module):
    def __init__(self, num_layers=8, d_model=256, nhead=8, d_ffn=1024, norm_before=True):
        super().__init__()
        self.mdl = _SBTransformerEncoder(num_layers, nhead, d_ffn, d_model, normalize_before=norm_before)
        self.pos_enc = _SBPositionalEncoding(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mdl(x + self.pos_enc(x))


class _DualComputationBlock(nn.Module):
    def __init__(self, intra_mdl: nn.Module, inter_mdl: nn.Module, out_channels: int):
        super().__init__()
        self.intra_mdl = intra_mdl
        self.inter_mdl = inter_mdl
        self.intra_norm = nn.GroupNorm(1, out_channels, eps=1e-8)
        self.inter_norm = nn.GroupNorm(1, out_channels, eps=1e-8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, ch, k, s = x.shape
        intra = self.intra_mdl(x.permute(0, 3, 2, 1).contiguous().view(bsz * s, k, ch))
        intra = self.intra_norm(intra.view(bsz, s, k, ch).permute(0, 3, 2, 1).contiguous()) + x
        inter = self.inter_mdl(intra.permute(0, 2, 3, 1).contiguous().view(bsz * k, s, ch))
        inter = self.inter_norm(inter.view(bsz, k, s, ch).permute(0, 3, 1, 2).contiguous())
        return inter + intra


class _SepFormerEncoder(nn.Module):
    def __init__(self, kernel_size=16, out_channels=256):
        super().__init__()
        self.conv1d = nn.Conv1d(1, out_channels, kernel_size=kernel_size, stride=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        return F.relu(self.conv1d(x))


class _SepFormerMaskNet(nn.Module):
    def __init__(self, num_spks=3, in_channels=256, out_channels=256, num_layers=2, K=250):
        super().__init__()
        self.K = K
        self.num_spks = num_spks
        self.norm = nn.GroupNorm(1, in_channels, eps=1e-8)
        self.conv1d = nn.Conv1d(in_channels, out_channels, 1, bias=False)
        intra = _SBTransformerBlock(8, out_channels, 8, 1024, norm_before=True)
        inter = _SBTransformerBlock(8, out_channels, 8, 1024, norm_before=True)
        self.dual_mdl = nn.ModuleList([
            copy.deepcopy(_DualComputationBlock(intra, inter, out_channels))
            for _ in range(num_layers)
        ])
        self.conv2d = nn.Conv2d(out_channels, out_channels * num_spks, kernel_size=1)
        self.end_conv1x1 = nn.Conv1d(out_channels, in_channels, 1, bias=False)
        self.prelu = nn.PReLU()
        self.activation = nn.ReLU()
        self.output = nn.Sequential(nn.Conv1d(out_channels, out_channels, 1), nn.Tanh())
        self.output_gate = nn.Sequential(nn.Conv1d(out_channels, out_channels, 1), nn.Sigmoid())

    def _segment(self, x: torch.Tensor) -> tuple[torch.Tensor, int]:
        bsz, ch, length = x.shape
        k = self.K
        p = k // 2
        gap = k - (p + length % k) % k
        if gap > 0:
            x = F.pad(x, (0, gap))
        x = F.pad(x, (p, p))
        x1 = x[:, :, :-p].contiguous().view(bsz, ch, -1, k)
        x2 = x[:, :, p:].contiguous().view(bsz, ch, -1, k)
        return torch.cat([x1, x2], dim=3).view(bsz, ch, -1, k).transpose(2, 3).contiguous(), gap

    def _over_add(self, x: torch.Tensor, gap: int) -> torch.Tensor:
        bsz, ch, k, _ = x.shape
        p = k // 2
        x = x.transpose(2, 3).contiguous().view(bsz, ch, -1, k * 2)
        out = x[:, :, :, :k].contiguous().view(bsz, ch, -1)[:, :, p:] + x[:, :, :, k:].contiguous().view(bsz, ch, -1)[:, :, :-p]
        return out[:, :, :-gap] if gap > 0 else out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1d(self.norm(x))
        x, gap = self._segment(x)
        for blk in self.dual_mdl:
            x = blk(x)
        x = self.conv2d(self.prelu(x))
        bsz, _, k, s = x.shape
        x = self._over_add(x.view(bsz * self.num_spks, -1, k, s), gap)
        x = self.end_conv1x1(self.output(x) * self.output_gate(x))
        _, ch, length = x.shape
        return self.activation(x.view(bsz, self.num_spks, ch, length)).transpose(0, 1)


class SepFormer(nn.Module):
    """SpeechBrain-compatible SepFormer (2-speaker or 3-speaker speech separation)."""

    def __init__(self, num_spks: int = 3, sample_rate: int = 8000):
        super().__init__()
        self.num_spks = num_spks
        self.sample_rate = sample_rate
        self.encoder = _SepFormerEncoder(kernel_size=16, out_channels=256)
        self.masknet = _SepFormerMaskNet(num_spks=num_spks, in_channels=256, out_channels=256, num_layers=2, K=250)
        self.decoder = nn.ConvTranspose1d(256, 1, kernel_size=16, stride=8, bias=False)

    def load_speechbrain_ckpts(self, enc_path: str, mask_path: str, dec_path: str):
        self.encoder.load_state_dict(torch.load(enc_path, map_location="cpu", weights_only=True), strict=True)
        self.masknet.load_state_dict(torch.load(mask_path, map_location="cpu", weights_only=True), strict=True)
        self.decoder.load_state_dict(torch.load(dec_path, map_location="cpu", weights_only=True), strict=True)

    def forward(self, mix: torch.Tensor) -> torch.Tensor:
        """mix: [B, T] -> [B, num_spks, T]."""
        if mix.ndim == 1:
            mix = mix.unsqueeze(0)
        orig_len = mix.shape[-1]
        mix_w = self.encoder(mix)
        est_mask = self.masknet(mix_w)
        sep_h = mix_w.unsqueeze(0) * est_mask
        outs = []
        for s in range(self.num_spks):
            y = self.decoder(sep_h[s]).squeeze(1)
            if y.shape[-1] < orig_len:
                y = F.pad(y, (0, orig_len - y.shape[-1]))
            outs.append(y[:, :orig_len])
        return torch.stack(outs, dim=1)
