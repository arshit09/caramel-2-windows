"""Caramel-2: text to speech with PyTorch, on NVIDIA GPUs (CUDA) or, slowly, on a CPU.

Ported from the original Apple Silicon (MLX) version of caramel.py. The model, the weights, the
sampling and the audio post-processing are unchanged; only the MLX parts were rewritten in PyTorch.
"""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load as load_safetensors
from scipy import ndimage, signal
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT if (ROOT / "model.safetensors").exists() else ROOT / "weights"
OUT_DIR = ROOT / "generations"
VOICES = ("caramel-2-female", "caramel-2-male")
STYLES = {
    "normal": "",
    "thinking": "thoughtful and warm, speaking clearly with little pauses",
    "happy": "warm, smiling, cheerful tone",
    "excited": "joyful, warm and animated, speaking clearly at an easy pace",
    "serious": "serious, lower pitched, slow and restrained",
    "shout": "shouting loudly, projecting the voice over a long distance",
}
SCHEDULES = {
    "cosine125_180": ("cosine", 1.25, 1.80),
    "cosine130_185": ("cosine", 1.30, 1.85),
    "linear120_185": ("linear", 1.20, 1.85),
    "flat125": ("flat", 1.25, 1.25),
}
SAMPLE_RATE = 48000

BOS_ID = 1
AUDIO_START_ID = 101
PAUSE_TOKENS = {"<p:200>": 73442, "<p:500>": 73443, "<p:900>": 73444}
PAUSE_RE = re.compile("(" + "|".join(map(re.escape, PAUSE_TOKENS)) + ")")


def _read_safetensors(path: Path) -> Dict[str, torch.Tensor]:
    """Read a .safetensors file front to back. Memory-mapping it reads in small random pieces,
    which takes minutes on a hard drive; one plain read takes seconds."""
    with open(path, "rb") as f:
        return load_safetensors(f.read())


def default_device() -> torch.device:
    """CUDA when there is an NVIDIA GPU, else the CPU. CARAMEL_DEVICE overrides it."""
    name = os.environ.get("CARAMEL_DEVICE")
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        # A GPU can run code built for its own generation (same major number) and an older minor.
        built = [a.split("_")[1] for a in torch.cuda.get_arch_list() if a.startswith("sm_")]
        if any(int(a[:-1]) == major and int(a[-1]) <= minor for a in built):
            return torch.device("cuda")
        print(f"This PyTorch build doesn't support {torch.cuda.get_device_name()} (compute {major}.{minor}; "
              "it needs a GTX 16 series or newer), so Caramel-2 runs on the CPU, slowly.", flush=True)
    elif shutil.which("nvidia-smi"):
        print("There is an NVIDIA GPU, but PyTorch can't use it, so Caramel-2 runs on the CPU, slowly. "
              "Updating the NVIDIA driver usually fixes this.", flush=True)
    return torch.device("cpu")


def default_dtypes(device: torch.device) -> Tuple[torch.dtype, torch.dtype]:
    """(dtype of the language model, dtype of the patch encoder and flow decoder).

    The weights are stored in bfloat16, and the original runs everything in bfloat16. NVIDIA GPUs from
    the RTX 30 series on do that natively. Older ones (GTX 16, RTX 20) only emulate bfloat16 and are
    slow at float16 without tensor cores, but bfloat16 is fast there for one token at a time, which is
    how the language model runs. So there the language model stays in bfloat16 and the encoder and
    flow decoder, which run many tokens at once, use float32. A CPU uses float32.
    CARAMEL_DTYPE (for example float32) sets both.
    """
    name = os.environ.get("CARAMEL_DTYPE")
    if name:
        return getattr(torch, name), getattr(torch, name)
    if device.type == "cuda":
        if torch.cuda.get_device_capability(device)[0] >= 8:
            return torch.bfloat16, torch.bfloat16
        return torch.bfloat16, torch.float32
    return torch.float32, torch.float32


# Parts of the model that run many tokens at once (they use the second dtype above)
FLOW_PARTS = ("feat_encoder.", "estimator.", "lm_to_dit_proj.", "res_to_dit_proj.")


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

class CaramelTokenizer:
    def __init__(self, path: Path):
        self._tok = Tokenizer.from_file(str(path))

    def encode(self, text: str) -> List[int]:
        text = re.sub(r"\s+", " ", text.strip())
        if not text:
            raise ValueError("Input text cannot be empty.")
        ids = [BOS_ID]
        for chunk in PAUSE_RE.split(text):
            if chunk in PAUSE_TOKENS:
                ids.append(PAUSE_TOKENS[chunk])
            elif chunk.strip():
                ids.extend(self._tok.encode(chunk.strip(), add_special_tokens=False).ids)
        return ids


# ---------------------------------------------------------------------------
# Caramel-2 Transformer Backbone
# ---------------------------------------------------------------------------

def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    dtype = q.dtype
    qf, kf = q.float(), k.float()
    return ((qf * cos) + (_rotate_half(qf) * sin)).to(dtype), ((kf * cos) + (_rotate_half(kf) * sin)).to(dtype)


def _attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float,
               mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Grouped-query attention with the softmax in float32. q: (B, H, L, D), k/v: (B, KVH, S, D).
    mask is a boolean (L, S) array, True where a query may look at a key."""
    B, H, L, D = q.shape
    kvh, S = k.shape[1], k.shape[2]
    g = H // kvh
    scores = torch.matmul(q.float().reshape(B, kvh, g * L, D), k.float().transpose(-1, -2)) * scale
    if mask is not None:
        scores = scores.view(B, kvh, g, L, S).masked_fill(~mask, float("-inf")).view(B, kvh, g * L, S)
    out = torch.matmul(scores.softmax(dim=-1), v.float())
    return out.view(B, H, L, D).to(q.dtype)


def _causal_mask(L: int, S: int, device) -> torch.Tensor:
    # Like MLX's "causal" mask: the last query sees every key, so cached keys come first.
    q_idx = torch.arange(L, device=device)[:, None] + (S - L)
    return q_idx >= torch.arange(S, device=device)[None, :]


class RotaryTable:
    def __init__(self, head_dim: int, theta: float, max_pos: int, orig_max_pos: int,
                 short_factor: List[float], long_factor: List[float], cache_len: int, device):
        scale = max_pos / orig_max_pos
        factor = math.sqrt(1.0 + math.log(scale) / math.log(orig_max_pos))
        inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
        ext = np.array(long_factor if max_pos > orig_max_pos else short_factor, dtype=np.float32)
        freqs = np.outer(np.arange(cache_len, dtype=np.float32), 1.0 / ext) * inv_freq
        angles = np.concatenate([freqs, freqs], axis=-1)
        self.cos = torch.tensor(np.cos(angles) * factor, dtype=torch.float32, device=device)
        self.sin = torch.tensor(np.sin(angles) * factor, dtype=torch.float32, device=device)

    def slice(self, length: int, offset: int = 0):
        return self.cos[offset:offset + length], self.sin[offset:offset + length]

    def at(self, pos: torch.Tensor):
        i = pos.reshape(1)
        return self.cos.index_select(0, i).view(1, 1, 1, -1), self.sin.index_select(0, i).view(1, 1, 1, -1)


class Linear(nn.Linear):
    """nn.Linear that can keep its weight transposed. On GPUs without tensor cores (GTX 16 series)
    a float32 product with a few dozen rows runs up to twice as fast that way."""

    weight_t: Optional[torch.Tensor] = None

    def use_transposed(self) -> None:
        wt = self.weight.detach().t().contiguous()
        self.weight_t = wt
        self.weight = nn.Parameter(wt.t(), requires_grad=False)  # same memory, no copy

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight_t is None:
            return F.linear(x, self.weight, self.bias)
        flat = x.reshape(-1, x.shape[-1])
        y = torch.mm(flat, self.weight_t) if self.bias is None else torch.addmm(self.bias, flat, self.weight_t)
        return y.view(*x.shape[:-1], y.shape[-1])


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, hidden: int, heads: int, kv_heads: int, head_dim: int):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.q_dim = heads * head_dim
        self.kv_dim = kv_heads * head_dim
        self.scale = head_dim ** -0.5
        self.qkv_proj = Linear(hidden, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj = Linear(self.q_dim, hidden, bias=False)

    def _qkv(self, x: torch.Tensor):
        B, L, _ = x.shape
        q, k, v = self.qkv_proj(x).split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q.reshape(B, L, self.heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, L, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, L, self.kv_heads, self.head_dim).transpose(1, 2)
        return q, k, v

    def forward(self, x: torch.Tensor, rope, causal: bool, past_kv=None):
        B, L, _ = x.shape
        q, k, v = self._qkv(x)
        if rope is not None:
            q, k = _apply_rope(q, k, *rope)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        mask = _causal_mask(L, k.shape[2], x.device) if (causal and (L > 1 or past_kv is not None)) else None
        out = _attention(q, k, v, self.scale, mask)
        return self.o_proj(out.transpose(1, 2).reshape(B, L, self.q_dim)), (k, v)

    def step(self, x: torch.Tensor, rope, kc: torch.Tensor, vc: torch.Tensor, pos: torch.Tensor,
             mask: torch.Tensor) -> torch.Tensor:
        """One new token. The key/value caches kc and vc are updated in place at pos."""
        B = x.shape[0]
        q, k, v = self._qkv(x)
        if rope is not None:
            q, k = _apply_rope(q, k, *rope)
        kc.index_copy_(2, pos.reshape(1), k)
        vc.index_copy_(2, pos.reshape(1), v)
        out = _attention(q, kc, vc, self.scale, mask)
        return self.o_proj(out.transpose(1, 2).reshape(B, 1, self.q_dim))


class SwiGLU(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.intermediate = intermediate
        self.gate_up_proj = Linear(hidden, 2 * intermediate, bias=False)
        self.down_proj = Linear(intermediate, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.gate_up_proj(x).split(self.intermediate, dim=-1)
        return self.down_proj(F.silu(g) * u)


class TransformerBlock(nn.Module):
    def __init__(self, hidden: int, intermediate: int, heads: int, kv_heads: int, head_dim: int, eps: float):
        super().__init__()
        self.self_attn = Attention(hidden, heads, kv_heads, head_dim)
        self.mlp = SwiGLU(hidden, intermediate)
        self.input_layernorm = RMSNorm(hidden, eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps)

    def forward(self, x: torch.Tensor, rope, causal: bool, past_kv=None):
        h, kv = self.self_attn(self.input_layernorm(x), rope, causal, past_kv)
        x = x + h
        return x + self.mlp(self.post_attention_layernorm(x)), kv

    def step(self, x, rope, kc, vc, pos, mask):
        x = x + self.self_attn.step(self.input_layernorm(x), rope, kc, vc, pos, mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class TransformerStack(nn.Module):
    def __init__(self, hidden: int, intermediate: int, layers: int, heads: int, kv_heads: int,
                 head_dim: int, eps: float, vocab_size: int = 0, rope: Optional[RotaryTable] = None):
        super().__init__()
        if vocab_size > 0:
            self.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.layers = nn.ModuleList(
            [TransformerBlock(hidden, intermediate, heads, kv_heads, head_dim, eps) for _ in range(layers)])
        self.norm = RMSNorm(hidden, eps)
        self._rope = rope

    def forward(self, x: torch.Tensor, causal: bool = True, past_kvs=None, pos_offset: int = 0):
        rope = self._rope.slice(x.shape[1], pos_offset) if self._rope is not None else None
        kvs = []
        for i, layer in enumerate(self.layers):
            past = (past_kvs[0][i], past_kvs[1][i]) if past_kvs is not None else None
            x, kv = layer(x, rope, causal, past)
            kvs.append(kv)
        return self.norm(x), kvs

    def step(self, x, kcs, vcs, pos: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        rope = self._rope.at(pos) if self._rope is not None else None
        for i, layer in enumerate(self.layers):
            x = layer.step(x, rope, kcs[i], vcs[i], pos, mask)
        return self.norm(x)


class BottleneckQuantizer(nn.Module):
    def __init__(self, dim: int, latent_dim: int, scale: int):
        super().__init__()
        self.scale = float(scale)
        self.in_proj = Linear(dim, latent_dim, bias=True)
        self.out_proj = Linear(latent_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.in_proj(x))
        return self.out_proj(torch.round(h * self.scale) / self.scale)


class PatchEncoder(nn.Module):
    def __init__(self, cfg: dict, kv_heads: int, eps: float, rope: RotaryTable, feat_dim: int):
        super().__init__()
        h = cfg["hidden_size"]
        self.special_token = nn.Parameter(torch.zeros((1, 1, 1, h)))
        self.in_proj = Linear(feat_dim, h, bias=True)
        self.encoder = TransformerStack(h, cfg["intermediate_size"], cfg["num_layers"],
                                        cfg["num_heads"], kv_heads, cfg["head_dim"], eps, rope=rope)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, P, _ = x.shape
        h = self.in_proj(x.to(self.in_proj.weight.dtype))
        cls = self.special_token.to(h.dtype).expand(B, T, 1, h.shape[-1])
        out, _ = self.encoder(torch.cat([cls, h], dim=2).reshape(B * T, P + 1, h.shape[-1]), causal=False)
        return out[:, 0, :].reshape(B, T, -1)


class TimeMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear_1 = Linear(dim, dim, bias=True)
        self.linear_2 = Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.silu(self.linear_1(x)))


class FlowEstimator(nn.Module):
    def __init__(self, cfg: dict, kv_heads: int, eps: float, rope: RotaryTable, feat_dim: int):
        super().__init__()
        h = cfg["hidden_size"]
        self.hidden = h
        self.in_proj = Linear(feat_dim, h, bias=True)
        self.cond_proj = Linear(feat_dim, h, bias=True)
        self.out_proj = Linear(h, feat_dim, bias=True)
        self.time_mlp = TimeMLP(h)
        self.delta_time_mlp = TimeMLP(h)
        self.decoder = TransformerStack(h, cfg["intermediate_size"], cfg["num_layers"],
                                        cfg["num_heads"], kv_heads, cfg["head_dim"], eps, rope=rope)

    def _sin_emb(self, val: float) -> torch.Tensor:
        half = self.hidden // 2
        freq = np.exp(np.arange(half, dtype=np.float32) * -(math.log(10000.0) / (half - 1)))
        ang = 1000.0 * float(val) * freq
        w = self.in_proj.weight
        return torch.tensor(np.concatenate([np.sin(ang), np.cos(ang)])[None, :], dtype=w.dtype, device=w.device)

    def time_table(self, t_span: np.ndarray) -> torch.Tensor:
        dt0 = self.delta_time_mlp(self._sin_emb(0.0))
        return torch.stack([self.time_mlp(self._sin_emb(float(t))) + dt0 for t in t_span[:-1]], dim=0)[:, :, None, :]

    def velocity(self, x: torch.Tensor, both_mu: torch.Tensor, t_emb: torch.Tensor,
                 both_cond: torch.Tensor) -> torch.Tensor:
        xp = self.in_proj(x.to(both_mu.dtype))
        seq = torch.cat([both_mu, t_emb.expand(both_mu.shape[0], 1, self.hidden), both_cond,
                         torch.cat([xp, xp], dim=0)], dim=1)
        hidden, _ = self.decoder(seq, causal=False)
        return self.out_proj(hidden[:, both_cond.shape[1] + both_mu.shape[1] + 1:, :])


class CaramelAcousticModel(nn.Module):
    def __init__(self, cfg: dict, device):
        super().__init__()
        b = cfg["backbone"]
        lm_rope = RotaryTable(b["head_dim"], b["rope_theta"], b["max_pos"], b["rope_orig_max_pos"],
                              b["rope_short_factor"], b["rope_long_factor"], cfg["max_length"], device)
        local_rope = RotaryTable(cfg["flow"]["head_dim"], b["rope_theta"], b["max_pos"], b["rope_orig_max_pos"],
                                 b["rope_short_factor"], b["rope_long_factor"], 64, device)
        self.base_lm = TransformerStack(b["hidden_size"], b["intermediate_size"], b["num_layers"],
                                        b["num_heads"], b["num_kv_heads"], b["head_dim"], b["rms_eps"],
                                        vocab_size=b["vocab_size"], rope=lm_rope)
        self.residual_lm = TransformerStack(b["hidden_size"], b["intermediate_size"], b["residual_layers"],
                                            b["num_heads"], b["num_kv_heads"], b["head_dim"], b["rms_eps"],
                                            rope=None if b["residual_no_rope"] else lm_rope)
        self.feat_encoder = PatchEncoder(cfg["encoder"], b["num_kv_heads"], b["rms_eps"], local_rope, cfg["feat_dim"])
        self.estimator = FlowEstimator(cfg["flow"], b["num_kv_heads"], b["rms_eps"], local_rope, cfg["feat_dim"])
        self.fsq_layer = BottleneckQuantizer(b["hidden_size"], cfg["fsq_dim"], cfg["fsq_scale"])
        self.enc_to_lm_proj = Linear(cfg["encoder"]["hidden_size"], b["hidden_size"], bias=True)
        self.lm_to_dit_proj = Linear(b["hidden_size"], cfg["flow"]["hidden_size"], bias=True)
        self.res_to_dit_proj = Linear(b["hidden_size"], cfg["flow"]["hidden_size"], bias=True)
        self.fusion_concat_proj = Linear(b["hidden_size"] * 2, b["hidden_size"], bias=True)
        self.stop_proj = Linear(b["hidden_size"], b["hidden_size"], bias=True)
        self.stop_head = Linear(b["hidden_size"], 2, bias=False)

    @staticmethod
    def build(cfg: dict, path: Path, device, dtype, flow_dtype) -> "CaramelAcousticModel":
        """Make the model straight from the checkpoint, without allocating random weights first."""
        with torch.device("meta"):
            model = CaramelAcousticModel(cfg, device)
        raw = _read_safetensors(path)
        renamed = {(k[len("feat_decoder."):] if k.startswith("feat_decoder.estimator.") else k): v
                   for k, v in raw.items()}
        # Fuse the q/k/v and gate/up projections, as the original does
        fused = {}
        consumed = set()
        for k in list(renamed.keys()):
            if k in consumed:
                continue
            if k.endswith(".self_attn.q_proj.weight"):
                pre = k[:-len("q_proj.weight")]
                parts = (pre + "q_proj.weight", pre + "k_proj.weight", pre + "v_proj.weight")
                fused[pre + "qkv_proj.weight"] = torch.cat([renamed[p] for p in parts], dim=0)
                consumed.update(parts)
            elif k.endswith(".mlp.gate_proj.weight"):
                pre = k[:-len("gate_proj.weight")]
                parts = (pre + "gate_proj.weight", pre + "up_proj.weight")
                fused[pre + "gate_up_proj.weight"] = torch.cat([renamed[p] for p in parts], dim=0)
                consumed.update(parts)
            elif not k.endswith((".self_attn.k_proj.weight", ".self_attn.v_proj.weight", ".mlp.up_proj.weight")):
                fused[k] = renamed[k]
        del raw, renamed
        state = {}
        for k in list(fused):
            # Round to bfloat16 first, like the original, then to the dtype this device runs.
            to = flow_dtype if k.startswith(FLOW_PARTS) else dtype
            state[k] = fused.pop(k).to(torch.bfloat16).to(device=device, dtype=to)
        model.load_state_dict(state, strict=True, assign=True)
        model.eval().requires_grad_(False)
        if torch.device(device).type == "cuda":
            for mod in model.modules():
                if isinstance(mod, Linear) and mod.weight.dtype == torch.float32:
                    mod.use_transposed()
        return model


# ---------------------------------------------------------------------------
# Caramel-2 Audio Vocoder
# ---------------------------------------------------------------------------

def _snake(x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    s = torch.sin(a * x)
    return x + (1.0 / (a + 1e-9)) * (s * s)


def _cconv(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, pad: int, dil: int = 1, groups: int = 1):
    if pad > 0:
        x = F.pad(x, (pad, 0))
    return F.conv1d(x, w, b, stride=1, padding=0, dilation=dil, groups=groups)


class CaramelVocoder:
    """Works in PyTorch's (batch, channels, time) layout; the weights are stored in MLX's layout."""

    def __init__(self, path: Path, rates: List[int], device):
        sd = {k: v.to(device=device, dtype=torch.float32) for k, v in _read_safetensors(path).items()}
        conv = lambda w: w.permute(0, 2, 1).contiguous()   # MLX (out, k, in) -> PyTorch (out, in, k)
        convt = lambda w: w.permute(2, 0, 1).contiguous()  # MLX (out, k, in) -> PyTorch (in, out, k)
        chan = lambda a: a.reshape(1, -1, 1)
        vec = lambda b: b.reshape(-1)
        self.device = device
        self.rates = rates
        self.in0_w, self.in0_b, self.in0_g = conv(sd["in0.w"]), vec(sd["in0.b"]), int(sd["in0.w"].shape[0])
        self.in1_w, self.in1_b = conv(sd["in1.w"]), vec(sd["in1.b"])
        self.blocks = []
        for bi, stride in enumerate(rates):
            bp = f"b{bi}"
            pad = math.ceil(stride / 2)
            rus = []
            for ri, dil in enumerate((1, 3, 9)):
                rp = f"{bp}.r{ri}"
                rus.append((chan(sd[f"{rp}.a0"]), conv(sd[f"{rp}.w1"]), vec(sd[f"{rp}.b1"]), int(sd[f"{rp}.w1"].shape[0]),
                            dil, 6 * dil, chan(sd[f"{rp}.a2"]), conv(sd[f"{rp}.w3"]), vec(sd[f"{rp}.b3"])))
            self.blocks.append((chan(sd[f"{bp}.sr_scale"]), chan(sd[f"{bp}.sr_bias"]), chan(sd[f"{bp}.up_a"]),
                                convt(sd[f"{bp}.up_w"]), chan(sd[f"{bp}.up_b"]), stride, pad * 2 - (stride % 2), rus))
        self.out_a, self.out_w, self.out_b = chan(sd["out.a"]), conv(sd["out.w"]), vec(sd["out.b"])

    @torch.inference_mode()
    def decode(self, latents: torch.Tensor, state: Optional[dict] = None) -> np.ndarray:
        """Decode a full utterance or carry convolution history between live chunks.
        latents: (1, frames, feat_dim)."""
        def causal(key, x, w, b, pad, groups=1, dil=1):
            if state is not None:
                # The next chunk needs exactly the inputs covered by left padding.
                if key in state:
                    x = torch.cat([state[key], x], dim=2)
                else:
                    x = F.pad(x, (pad, 0))
                state[key] = x[:, :, -pad:]
                pad = 0
            return _cconv(x, w, b, pad=pad, dil=dil, groups=groups)

        x = latents.to(device=self.device, dtype=torch.float32).transpose(1, 2)
        x = causal("in", x, self.in0_w, self.in0_b, 6, self.in0_g)
        x = _cconv(x, self.in1_w, self.in1_b, pad=0)
        for i, (sr_s, sr_b, up_a, up_w, up_b, stride, trim, rus) in enumerate(self.blocks):
            x = _snake(x * sr_s + sr_b, up_a)
            x = F.conv_transpose1d(x, up_w, stride=stride, padding=0)
            if state is not None and trim:
                # A transposed convolution overlaps the next block by one stride.
                # Accumulate that tail before bias or the nonlinear residual layers.
                tail = x[:, :, -trim:]
                x = x[:, :, :-trim]
                if i in state:
                    x = torch.cat([x[:, :, :trim] + state[i], x[:, :, trim:]], dim=2)
                state[i] = tail
            elif trim:
                x = x[:, :, :-trim]
            x = x + up_b
            for j, (a0, w1, b1, g1, dil, pad, a2, w3, b3) in enumerate(rus):
                y = causal((i, j), _snake(x, a0), w1, b1, pad, g1, dil)
                x = x + _cconv(_snake(y, a2), w3, b3, pad=0)
        x = torch.tanh(causal("out", _snake(x, self.out_a), self.out_w, self.out_b, 6))
        return x[0, 0, :].float().cpu().numpy()


# ---------------------------------------------------------------------------
# Output Voice Conditioning & Loudness Mastering
# ---------------------------------------------------------------------------

def _find_ffmpeg() -> Optional[str]:
    """ffmpeg on the PATH, else the copy that comes with the imageio-ffmpeg package."""
    found = shutil.which("ffmpeg") or ("/opt/homebrew/bin/ffmpeg" if Path("/opt/homebrew/bin/ffmpeg").exists() else None)
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _master_audio(audio: np.ndarray, rate: int = SAMPLE_RATE, target_lufs: float = -16.0) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float64)
    if np.max(np.abs(x)) < 0.001:
        return x.astype(np.float32)

    # Clean voice high-pass at 72 Hz + subtle +1 dB presence at 2.7 kHz (Q = 0.8)
    sos = signal.butter(2, 72, btype="highpass", fs=rate, output="sos")
    y = signal.sosfilt(sos, x)
    w = 2.0 * math.pi * 2700.0 / rate
    a = 10.0 ** (1.0 / 40.0)
    alpha = math.sin(w) / 1.6
    mid = -2.0 * math.cos(w)
    y = signal.lfilter([1.0 + alpha * a, mid, 1.0 - alpha * a],
                       [1.0 + alpha / a, mid, 1.0 - alpha / a], y)

    # Output voice conditioning
    ffmpeg = _find_ffmpeg()
    if ffmpeg:
        scale = min(1.0, 0.80 / max(float(np.max(np.abs(y))), 1e-9))
        fmt = ["-f", "f32le", "-ar", str(rate), "-ac", "1"]
        ff = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"]
        hide = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        try:
            enc = subprocess.check_output(
                ff + fmt + ["-i", "-", "-c:a", "libopus", "-application", "voip", "-b:a", "48k",
                            "-frame_duration", "20", "-vbr", "on", "-f", "ogg", "-"],
                input=(y * scale).astype("<f4").tobytes(), **hide,
            )
            dec = subprocess.check_output(ff + ["-f", "ogg", "-c:a", "libopus", "-i", "-"] + fmt + ["-"],
                                          input=enc, **hide)
            y = np.frombuffer(dec, "<f4").astype(np.float64)[:len(y)] / scale
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"Skipping ffmpeg voice conditioning: {exc}", flush=True)

    # Single-gain -16 LUFS normalization with smooth transient true-peak limiter (preserves natural dynamics)
    padded = np.pad(y, (0, max(0, round(rate * 0.4) - len(y))))
    with np.errstate(divide="ignore", invalid="ignore"):
        before = float(pyln.Meter(rate).integrated_loudness(padded))
    gain = min(24.0, target_lufs - before) if (np.isfinite(before) and before > -55.0) else 0.0
    size = rate // 1000
    peaks = np.maximum.reduceat(np.abs(y), np.arange(0, len(y), size))
    ceiling = 10.0 ** (-1.35 / 20.0)
    for _ in range(3):
        factor = 10.0 ** (gain / 20.0)
        trim = np.minimum(0.0, 20.0 * np.log10(ceiling / np.maximum(peaks * factor, 1e-9)))
        if trim.min() < 0.0:
            held = ndimage.minimum_filter1d(trim, 45, origin=10, mode="nearest")
            smooth = ndimage.gaussian_filter1d(held, 4, truncate=2.5, mode="nearest")
            env = np.interp(np.arange(len(y)) / size, np.arange(len(smooth)), smooth)
            out = y * (10.0 ** ((gain + env) / 20.0))
        else:
            out = y * factor
        out_pad = np.pad(out, (0, max(0, round(rate * 0.4) - len(out))))
        with np.errstate(divide="ignore", invalid="ignore"):
            after = float(pyln.Meter(rate).integrated_loudness(out_pad))
        if not np.isfinite(after) or not np.isfinite(before) or before <= -55.0 or gain >= 24.0 or (target_lufs - after) < 0.06:
            break
        gain = min(24.0, gain + target_lufs - after)
    peak = float(np.max(np.abs(out)))
    if peak > ceiling:
        out = out * (ceiling / peak)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# High-Level Caramel-2 Engine
# ---------------------------------------------------------------------------

def _guidance_schedule(n_steps: int, name: str = "cosine125_180") -> Tuple[np.ndarray, np.ndarray, int]:
    kind, lo, hi = SCHEDULES[name]
    t = np.linspace(1.0, 0.0, n_steps + 1, dtype=np.float32)
    t = t + (np.cos(math.pi / 2.0 * t) - 1.0 + t)
    zero = max(1, int((n_steps + 1) * 0.04))
    w = [0.0] * zero
    for i in range(n_steps - zero):
        u = i / max(1, n_steps - zero - 1)
        if kind == "cosine":
            u = (1.0 - math.cos(math.pi * u)) / 2.0
        elif kind == "flat":
            u = 0.0
        w.append(lo + (hi - lo) * u)
    return t, np.array(w, dtype=np.float32), zero


def _score_candidates(candidates: list, ref_feat: np.ndarray, sr: int = SAMPLE_RATE) -> int:
    """Rank batched candidates by single-voice clarity, clean pauses, speaker match, and pace consensus."""
    if len(candidates) == 1:
        return 0

    if ref_feat.ndim == 1:
        ref_vec = ref_feat.astype(np.float32)
    else:
        ref_flat = ref_feat.reshape(-1, ref_feat.shape[-1]).astype(np.float32)
        ref_norms = np.linalg.norm(ref_flat, axis=1)
        ref_vec = ref_flat[ref_norms >= np.percentile(ref_norms, 25)].mean(axis=0)
    ref_vec = ref_vec / (np.linalg.norm(ref_vec) + 1e-8)

    sos_voice = signal.butter(3, [80.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    sos_mid = signal.butter(3, [150.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    win, hop, nfft = int(0.030 * sr), int(0.010 * sr), 4096
    lag_lo, lag_hi, fry_lag = int(sr / 400), int(sr / 65), int(sr / 79)

    clean_durs = [len(w) / sr for _, w, stopped in candidates if stopped]
    all_durs = [len(w) / sr for _, w, _ in candidates]
    med_dur = float(np.median(clean_durs if clean_durs else all_durs))

    best_idx, best_score = 0, -1e9
    for idx, (patches_np, wav, stopped) in enumerate(candidates):
        dur = len(wav) / sr
        if len(wav) < win * 4:
            continue

        # 1. Single-voice harmonic clarity (HNR) & demonic/creaky vocal fry penalty
        band = signal.sosfilt(sos_voice, wav).astype(np.float32)
        n_f = (len(band) - win) // hop + 1
        strides = (band.strides[0] * hop, band.strides[0])
        frames = np.lib.stride_tricks.as_strided(band, shape=(n_f, win), strides=strides)
        frms = np.sqrt(np.mean(frames * frames, axis=1))
        p90 = float(np.percentile(frms, 90)) + 1e-8
        voiced = frames[frms > max(0.012, 0.25 * p90)]
        if len(voiced) >= 4:
            v = voiced - voiced.mean(axis=1, keepdims=True)
            spec = np.fft.rfft(v, n=nfft, axis=1)
            ac = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=nfft, axis=1)
            e0 = ac[:, 0:1] + 1e-8
            r_win = ac[:, lag_lo:lag_hi] / e0
            peaks = r_win.max(axis=1)
            peak_lags = r_win.argmax(axis=1) + lag_lo
            hnr = float(np.median(peaks))
            fry_frac = float(np.mean(peak_lags > fry_lag))
        else:
            hnr, fry_frac = 0.0, 1.0

        # 2. Pause-gap crosstalk / background murmur penalty
        mid = signal.sosfilt(sos_mid, wav).astype(np.float32)
        m_frames = np.lib.stride_tricks.as_strided(mid, shape=(n_f, win), strides=(mid.strides[0] * hop, mid.strides[0]))
        mrms = np.sqrt(np.mean(m_frames * m_frames, axis=1))
        inner = mrms[15:-15] if len(mrms) > 40 else mrms
        mp90 = float(np.percentile(inner, 90)) + 1e-8
        quiet = inner[inner <= np.percentile(inner, 35)]
        bleed = float(np.percentile(quiet, 75)) / mp90 if len(quiet) else 0.0
        bleed_pen = max(0.0, bleed - 0.03)

        # 3. Speaker timbre fidelity in latent patch space
        flat = patches_np.reshape(-1, patches_np.shape[-1]).astype(np.float32)
        norms = np.linalg.norm(flat, axis=1)
        active = flat[norms >= np.percentile(norms, 25)] if len(flat) > 4 else flat
        cand_vec = active.mean(axis=0)
        sim = float(np.dot(cand_vec, ref_vec) / (np.linalg.norm(cand_vec) + 1e-8))

        # 4. Batch duration consensus & clean stop
        dur_dev = abs(dur - med_dur) / max(med_dur, 1.0)
        stop_pen = 0.0 if stopped else 3.5

        score = 2.6 * hnr - 2.2 * fry_frac - 3.5 * bleed_pen + 1.6 * sim - 2.2 * dur_dev - stop_pen
        if score > best_score:
            best_score, best_idx = score, idx

    return best_idx


class _CudaGraph:
    """A step function recorded once as a CUDA graph, then replayed.

    Each step is thousands of small GPU kernels; launching them one by one from Python is slower than
    the GPU runs them. Inputs are copied into fixed buffers, outputs are copied out, and outputs that
    are inputs updated in place (the attention caches) stay in the graph's own buffers.
    """

    def __init__(self, fn, args):
        self.inputs = tuple(a.clone() for a in args)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            fn(*self.inputs)  # warm up cuBLAS and the allocator outside the recording
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            out = fn(*self.inputs)
        self.single = isinstance(out, torch.Tensor)
        self.outputs = (out,) if self.single else tuple(out)
        ids = {id(t) for t in self.inputs}
        self.in_place = [id(o) in ids for o in self.outputs]

    def __call__(self, *args):
        for dst, src in zip(self.inputs, args):
            if dst is not src:
                dst.copy_(src)
        self.graph.replay()
        outs = tuple(o if keep else o.clone() for o, keep in zip(self.outputs, self.in_place))
        return outs[0] if self.single else outs


class CaramelEngine:
    def __init__(self, weights_dir: Path = WEIGHTS, device=None, dtype: Optional[torch.dtype] = None,
                 cuda_graphs: Optional[bool] = None):
        self.device = torch.device(device) if device is not None else default_device()
        self.dtype, self.flow_dtype = (dtype, dtype) if dtype is not None else default_dtypes(self.device)
        if cuda_graphs is None:
            cuda_graphs = os.environ.get("CARAMEL_CUDA_GRAPHS", "1") != "0"
        self.cuda_graphs = bool(cuda_graphs) and self.device.type == "cuda"
        if self.device.type == "cuda":
            # Keep float16 matrix sums in float32
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        self.cfg = json.loads((weights_dir / "config.json").read_text())
        self.patch_size = int(self.cfg["patch_size"])
        self.feat_dim = int(self.cfg["feat_dim"])
        self.max_length = int(self.cfg["max_length"])

        self.tokenizer = CaramelTokenizer(weights_dir / "tokenizer.json")
        raw_voices = _read_safetensors(weights_dir / "voices.safetensors")
        as_model = lambda t: t.to(torch.bfloat16).to(device=self.device, dtype=self.dtype)
        self.voices: Dict[str, Dict[str, object]] = {
            v: {
                "bk": as_model(raw_voices[f"{v}.bk"]),
                "bv": as_model(raw_voices[f"{v}.bv"]),
                "rk": as_model(raw_voices[f"{v}.rk"]),
                "rv": as_model(raw_voices[f"{v}.rv"]),
                "vec": raw_voices[f"{v}.vec"].float().numpy(),
            }
            for v in VOICES
            if f"{v}.bk" in raw_voices
        }
        self.model = CaramelAcousticModel.build(self.cfg, weights_dir / "model.safetensors", self.device,
                                                self.dtype, self.flow_dtype)
        self.vocoder = CaramelVocoder(weights_dir / "vocoder.safetensors", self.cfg["vocoder_rates"], self.device)

        self._flow_steps: Dict[int, object] = {}
        self._ar_steps: Dict[Tuple[int, int], object] = {}
        self._sched_cache: Dict[Tuple[int, str], tuple] = {}
        self._flow_graphs: Dict[tuple, _CudaGraph] = {}
        self._ar_graphs: Dict[Tuple[int, int], _CudaGraph] = {}
        self._ar_graphs_busy = set()

    def _get_schedule(self, n_steps: int, schedule: str = "cosine125_180"):
        key = (n_steps, schedule)
        if key not in self._sched_cache:
            t_span, w_np, zero = _guidance_schedule(n_steps, schedule)
            dts = torch.tensor(t_span[:-1] - t_span[1:], dtype=torch.float32, device=self.device)
            ws = torch.tensor(w_np, dtype=torch.float32, device=self.device)
            with torch.inference_mode():
                t_embs = self.model.estimator.time_table(t_span)
            self._sched_cache[key] = (dts, ws, t_embs, zero)
        return self._sched_cache[key]

    def _get_flow_step(self, batch_size: int = 1):
        if batch_size not in self._flow_steps:
            est = self.model.estimator
            b = int(batch_size)

            def step(x, both_mu, t_emb, both_cond, w_s, dt_s):
                # x stays in float32 between steps; the network runs in the model dtype.
                vel = est.velocity(x, both_mu, t_emb, both_cond).float()
                pos_v, neg_v = vel[:b], vel[b:]
                pf, nf = pos_v.reshape(b, -1), neg_v.reshape(b, -1)
                st = (pf * nf).sum(dim=1, keepdim=True) / ((nf * nf).sum(dim=1, keepdim=True) + 1e-8)
                base = neg_v * st.view(b, 1, 1)
                guided = base + w_s * (pos_v - base)
                return x - dt_s * guided

            self._flow_steps[batch_size] = step
        return self._flow_steps[batch_size]

    def _get_ar_step(self, cache_len: int, batch_size: int = 1):
        key = (cache_len, batch_size)
        if key not in self._ar_steps:
            m = self.model
            nb, nr = len(m.base_lm.layers), len(m.residual_lm.layers)
            idx = torch.arange(cache_len, device=self.device)

            def step(lm_h, pred_feat, pos, *caches):
                bk, bv = caches[:nb], caches[nb:2 * nb]
                rk, rv = caches[2 * nb:2 * nb + nr], caches[2 * nb + nr:]
                stop = torch.argmax(m.stop_head(F.silu(m.stop_proj(lm_h))), dim=-1)
                emb = m.enc_to_lm_proj(m.feat_encoder(pred_feat[:, None, :, :]).to(self.dtype))
                mask = (idx <= pos).view(1, cache_len)
                nlm = m.base_lm.step(emb, bk, bv, pos, mask)
                nlm_q = m.fsq_layer(nlm)
                rin = m.fusion_concat_proj(torch.cat([nlm_q, emb], dim=-1))
                nres = m.residual_lm.step(rin, rk, rv, pos, mask)
                # The caches were updated in place.
                return (stop, nlm_q[:, 0, :], nres[:, 0, :], *caches)

            self._ar_steps[key] = step
        return self._ar_steps[key]

    def _pos(self, value: int) -> torch.Tensor:
        return torch.tensor(value, dtype=torch.long, device=self.device)

    def _noise(self, seed: int, cap: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(int(seed))
        noise = torch.randn((cap, 1, self.patch_size, self.feat_dim), generator=g)
        # Rounded to bfloat16 like the original's noise
        return noise.to(torch.bfloat16).to(device=self.device, dtype=torch.float32)

    def _prepare_prefix(self, text: str, voice: str, style: str, schedule: str):
        if voice not in self.voices:
            raise ValueError(f"Unknown voice {voice!r}. Choose from: {', '.join(VOICES)}")
        if style not in STYLES:
            raise ValueError(f"Unknown tone {style!r}. Choose from: {', '.join(STYLES)}")
        if schedule not in SCHEDULES:
            raise ValueError(f"Unknown schedule {schedule!r}. Choose from: {', '.join(SCHEDULES)}")

        prompt_text = f"({STYLES[style]}){text}" if STYLES[style] else text
        text_ids = self.tokenizer.encode(prompt_text) + [AUDIO_START_ID]
        v = self.voices[voice]
        ref_prefix_len = int(v["bk"].shape[3])

        prefix_len = ref_prefix_len + len(text_ids)
        cap = min(4096, 6 * (len(text_ids) - 1) + 10)
        cache_len = 512
        while cache_len < prefix_len + cap + 4:
            cache_len *= 2
        cache_len = min(cache_len, self.max_length)
        cap = min(cap, max(1, cache_len - prefix_len - 1))

        m = self.model
        tok = torch.tensor([text_ids], dtype=torch.long, device=self.device)
        text_emb = m.base_lm.embed_tokens(tok)
        enc_out, base_kvs = m.base_lm(text_emb, causal=True, past_kvs=(v["bk"], v["bv"]), pos_offset=ref_prefix_len)
        lm_h = enc_out[:, -1, :]

        res_in = m.fusion_concat_proj(torch.cat([enc_out, torch.zeros_like(enc_out)], dim=-1))
        res_out, res_kvs = m.residual_lm(res_in, causal=True, past_kvs=(v["rk"], v["rv"]), pos_offset=ref_prefix_len)
        res_h = res_out[:, -1, :]

        pad = cache_len - prefix_len
        caches = (
            *[F.pad(kv[0], (0, 0, 0, pad)) for kv in base_kvs],
            *[F.pad(kv[1], (0, 0, 0, pad)) for kv in base_kvs],
            *[F.pad(kv[0], (0, 0, 0, pad)) for kv in res_kvs],
            *[F.pad(kv[1], (0, 0, 0, pad)) for kv in res_kvs],
        )
        prefix_cond = torch.zeros((1, self.patch_size, self.feat_dim), dtype=torch.float32, device=self.device)
        return lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len

    def _flow(self, noise_i, lm_h, res_h, prefix_cond, steps, schedule, b):
        """Turn one patch of noise into one patch of audio latents (b candidates at once)."""
        if not self.cuda_graphs:
            return self._flow_eager(noise_i, lm_h, res_h, prefix_cond, steps, schedule, b)
        key = (b, steps, schedule)
        if key not in self._flow_graphs:
            self._get_schedule(steps, schedule)
            self._flow_graphs[key] = _CudaGraph(
                lambda *a: self._flow_eager(*a, steps, schedule, b), (noise_i, lm_h, res_h, prefix_cond))
        return self._flow_graphs[key](noise_i, lm_h, res_h, prefix_cond)

    def _acquire_ar_step(self, cache_len: int, b: int, example_args):
        """The AR step for one generation, and a function to call when the generation ends.
        A recorded graph keeps its attention caches inside, so two generations running at the same
        time (two open streams) can't share one: the second one runs without a graph."""
        key = (cache_len, b)
        step = self._get_ar_step(cache_len, b)
        if not self.cuda_graphs or key in self._ar_graphs_busy:
            return step, lambda: None
        if key not in self._ar_graphs:
            self._ar_graphs[key] = _CudaGraph(step, example_args)
        self._ar_graphs_busy.add(key)
        return self._ar_graphs[key], lambda: self._ar_graphs_busy.discard(key)

    def _flow_eager(self, noise_i, lm_h, res_h, prefix_cond, steps, schedule, b):
        m = self.model
        dts, ws, t_embs, zero = self._get_schedule(steps, schedule)
        flow_step = self._get_flow_step(b)
        fd = self.flow_dtype
        mu = torch.cat([m.lm_to_dit_proj(lm_h.to(fd)), m.res_to_dit_proj(res_h.to(fd))], dim=-1).reshape(b, 2, -1)
        both_mu = torch.cat([mu, torch.zeros_like(mu)], dim=0)
        cp = m.estimator.cond_proj(prefix_cond.to(fd))
        both_cond = torch.cat([cp, cp], dim=0)
        x = noise_i
        for j in range(zero, steps):
            x = flow_step(x, both_mu, t_embs[j], both_cond, ws[j], dts[j])
        return x

    @torch.inference_mode()
    def _patches(self, text: str, voice: str, seed: int, steps: int, style: str,
                 schedule: str) -> Iterator[torch.Tensor]:
        lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len = self._prepare_prefix(
            text, voice, style, schedule
        )
        noise = self._noise(seed, cap)
        ar_step, release = self._acquire_ar_step(
            cache_len, 1, (lm_h, noise[0], self._pos(prefix_len), *caches))
        try:
            for i in range(cap):
                pred = self._flow(noise[i], lm_h, res_h, prefix_cond, steps, schedule, 1)
                out = ar_step(lm_h, pred, self._pos(prefix_len + i), *caches)
                stop, lm_h, res_h, caches = out[0], out[1], out[2], out[3:]
                prefix_cond = pred
                yield pred
                if i > 2 and int(stop[0].item()) == 1:
                    break
        finally:
            release()

    @torch.inference_mode()
    def _patches_batch(self, text: str, voice: str, seed: int, steps: int, style: str,
                       schedule: str, batch_size: int) -> list:
        """Generate `batch_size` seeds in parallel using one shared prefix prefill."""
        b = max(1, min(4, int(batch_size)))
        if b == 1:
            seq = list(self._patches(text, voice, seed, steps, style, schedule))
            return [(torch.cat(seq, dim=1), True)]

        lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len = self._prepare_prefix(
            text, voice, style, schedule
        )
        lm_h = lm_h.repeat(b, 1)
        res_h = res_h.repeat(b, 1)
        prefix_cond = prefix_cond.repeat(b, 1, 1)
        caches = tuple(c.repeat(b, 1, 1, 1) for c in caches)
        noise = torch.cat([self._noise(int(seed) + k, cap) for k in range(b)], dim=1)
        ar_step, release = self._acquire_ar_step(
            cache_len, b, (lm_h, noise[0], self._pos(prefix_len), *caches))

        seqs = [[] for _ in range(b)]
        done = [False] * b
        finish_lens = []
        runaway_cap = cap

        try:
            for i in range(cap):
                pred = self._flow(noise[i], lm_h, res_h, prefix_cond, steps, schedule, b)
                out = ar_step(lm_h, pred, self._pos(prefix_len + i), *caches)
                stop, lm_h, res_h, caches = out[0], out[1], out[2], out[3:]
                prefix_cond = pred

                stops = stop.tolist()
                for k in range(b):
                    if not done[k]:
                        seqs[k].append(pred[k:k + 1])
                        if i > 2 and int(stops[k]) == 1:
                            done[k] = True
                            finish_lens.append(i + 1)

                if all(done):
                    break
                if len(finish_lens) >= (b + 1) // 2:
                    runaway_cap = min(cap, int(np.median(finish_lens) * 1.35) + 4)
                if i + 1 >= runaway_cap:
                    break
        finally:
            release()

        return [(torch.cat(seqs[k], dim=1), done[k]) for k in range(b)]

    def stream(self, text: str, voice: str = VOICES[0], style: str = "normal", seed: int = 697,
               steps: int = 7) -> Iterator[np.ndarray]:
        """Yield contiguous mono samples as the model speaks, without writing a file."""
        state = {}
        pending = []
        for patch in self._patches(text, voice, seed, steps, style, "cosine125_180"):
            pending.append(patch)
            if len(pending) == 2:  # 320 ms of audio
                yield self.vocoder.decode(torch.cat(pending, dim=1), state)
                pending.clear()
        if pending:
            yield self.vocoder.decode(pending[0], state)

    def generate(self, text: str, voice: str = "caramel-2-female", seed: int = 697,
                 steps: int = 16, style: str = "normal", schedule: str = "cosine125_180",
                 output: Optional[Path] = None, best_of: int = 4) -> Tuple[Path, float, float]:
        if steps < 2:
            raise ValueError("steps must be at least 2.")
        t0 = time.perf_counter()
        raw_cands = self._patches_batch(text, voice, seed, steps, style, schedule, best_of)
        decoded = []
        for patches, stopped in raw_cands:
            wav = self.vocoder.decode(patches)
            decoded.append((patches.float().cpu().numpy(), wav, stopped))
        best_idx = _score_candidates(decoded, self.voices[voice]["vec"], SAMPLE_RATE)
        wav = _master_audio(decoded[best_idx][1], SAMPLE_RATE)

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        if output is None:
            name = f"{voice}_{time.strftime('%Y%m%d_%H%M%S')}"
            out_path, take = OUT_DIR / f"{name}.wav", 2
            while out_path.exists():
                out_path, take = OUT_DIR / f"{name}_{take}.wav", take + 1
        else:
            output = Path(output)
            if output.suffix.lower() != ".wav":
                output = output.with_name(output.name + ".wav")
            out_path = output if output.is_absolute() else OUT_DIR / output.name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), wav, SAMPLE_RATE, subtype="PCM_24")

        elapsed = time.perf_counter() - t0
        duration = len(wav) / SAMPLE_RATE
        return out_path, duration, elapsed


def main():
    parser = argparse.ArgumentParser(description="Caramel-2 speech synthesis with PyTorch (NVIDIA GPU or CPU).")
    parser.add_argument("text", help="Text to speak (supports natural punctuation, um/uh, and <p:200>/<p:500>/<p:900>).")
    parser.add_argument("-v", "--voice", choices=VOICES, default="caramel-2-female", help="Voice (default: caramel-2-female).")
    parser.add_argument("--tone", choices=tuple(STYLES), default="normal", help="Delivery tone (default: normal).")
    parser.add_argument("--schedule", choices=tuple(SCHEDULES), default="cosine125_180", help="Guidance schedule.")
    parser.add_argument("-o", "--output", type=Path, help="Output file name, saved inside generations/ (or a full path).")
    parser.add_argument("--seed", type=int, default=697, help="Random seed (default: 697).")
    parser.add_argument("--steps", type=int, default=16, help="Flow steps (default: 16; 10 is faster).")
    parser.add_argument("--best-of", type=int, default=4, choices=(1, 2, 3, 4),
                        help="Parallel candidates to generate and auto-select from (default: 4).")
    parser.add_argument("--device", help="cuda or cpu (default: cuda when there is an NVIDIA GPU).")
    args = parser.parse_args()

    if not args.text.strip():
        parser.error("there is no text to speak")
    if args.steps < 2:
        parser.error("--steps must be at least 2")
    if not (WEIGHTS / "model.safetensors").exists():
        parser.error(f"the model isn't in {WEIGHTS}. README.md has the download command.")

    engine = CaramelEngine(device=args.device)
    path, duration, elapsed = engine.generate(args.text, voice=args.voice, seed=args.seed, steps=args.steps,
                                              style=args.tone, schedule=args.schedule, output=args.output,
                                              best_of=args.best_of)
    print(f"Saved {path} ({duration:.2f}s audio in {elapsed:.2f}s)")


if __name__ == "__main__":
    main()
