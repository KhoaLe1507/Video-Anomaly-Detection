"""SG-SlotSSM run from VAD-JEPA's own code (https://github.com/Anshler/vad-jepa, GPL v2), no pretrained weights.

Their model.py is imported, not copied:
  git clone https://github.com/Anshler/vad-jepa third_party/ext_vad_jepa && git -C third_party/ext_vad_jepa checkout d08fa7a
Theirs: slots, cross-attention, gate, recurrence, self-attention, initialization. `forward_window` is their pure PyTorch path with
gradients through the whole chain (their option `--mamba_step_grad --bptt_horizon window`; their published runs cut the gradient per frame).
Ours: a Mamba2 parameter container when mamba_ssm is missing (that path uses only its parameters), the readout layers rebuilt from
their ClsVJEPA.__init__ (it cannot be built without their encoder), and carrying the state without modifying it in place.
"""
import importlib.util
import math
import os
import sys
import types

import torch
import torch.nn as nn

REPO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "ext_vad_jepa")
_lib = None


class _GatedRMSNorm(nn.Module):
    """mamba_ssm's RMSNormGated with norm_before_gate=False."""

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(dim)), eps

    def forward(self, x, z):
        with torch.autocast(x.device.type, enabled=False):
            x = x.float() * nn.functional.silu(z.float())
            return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight


class Mamba2(nn.Module):
    """Parameters and initialization of mamba_ssm.Mamba2 with its defaults. The computation is in their _mamba2_scan_grad."""

    def __init__(self, d_model, d_state=128, d_conv=4, expand=2, headdim=64, layer_idx=None):
        super().__init__()
        self.d_model, self.d_state, self.d_conv, self.headdim, self.layer_idx = d_model, d_state, d_conv, headdim, layer_idx
        self.d_inner = self.d_ssm = expand * d_model
        self.nheads, self.ngroups, self.D_has_hdim, self.rmsnorm = self.d_ssm // headdim, 1, False, True
        c = self.d_ssm + 2 * d_state
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner + 2 * d_state + self.nheads, bias=False)
        self.conv1d = nn.Conv1d(c, c, d_conv, groups=c, padding=d_conv - 1)
        self.act = nn.SiLU()
        dt = torch.exp(torch.rand(self.nheads) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.empty(self.nheads).uniform_(1, 16).log())
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.norm = _GatedRMSNorm(self.d_ssm)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)


def library():
    """Their model.py. Its encoder imports are replaced by empty modules: the encoder here is ours."""
    global _lib
    if _lib is None:
        path = os.path.join(REPO, "model.py")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} is missing, clone it first:\n{__doc__}")
        fake = {"vjepa_encoder": ("VJEPA2Encoder", "build_vjepa2_encoder"), "swin_encoder": ("SwinEncoder", "build_swin_encoder"),
                "slot_pred": ("cell_means",)}
        saved = {k: sys.modules.get(k) for k in fake}
        try:
            for k, names in fake.items():
                sys.modules[k] = types.ModuleType(k)
                for n in names:
                    setattr(sys.modules[k], n, None)
            spec = importlib.util.spec_from_file_location("vad_jepa_model", path)
            lib = importlib.util.module_from_spec(spec)
            sys.modules["vad_jepa_model"] = lib                              # their dataclass looks its module up
            spec.loader.exec_module(lib)
        finally:
            for k, m in saved.items():
                sys.modules.pop(k) if m is None else sys.modules.__setitem__(k, m)
        if not lib._HAS_MAMBA_SSM:
            lib.Mamba2, lib._HAS_MAMBA_SSM = Mamba2, True
        lib._HAS_FLASH_ATTN = False                                          # same modules on every machine
        _lib = lib
    return _lib


class OriginalSlotMemory(nn.Module):
    """Tokens [B,T,N,C] -> logits [B,T,2], state. Defaults: their cfgs/vjepa_sparse_slotssm_topk_4.yaml."""

    def __init__(self, in_dim, num_slots=32, slot_dim=512, blocks=4, top_k=4, heads=4, d_state=128, eps_random=0.05,
                 pool_hidden=128, latent=1024, dropout=0.3):
        super().__init__()
        lib = library()
        self.temporal = lib.SlotSSMTemporalModel(num_slots=num_slots, slot_dim=slot_dim, input_dim=in_dim, num_blocks=blocks, top_k=top_k,
                                                 mamba_d_state=d_state, num_heads=heads, eps_random=eps_random)
        for b in self.temporal.blocks:
            b.mamba_step_grad = True
        assert self.temporal.window_unsupported() is None
        self.slot_pool_norm = nn.LayerNorm(slot_dim)
        self.slot_pool_V, self.slot_pool_U = nn.Linear(slot_dim, pool_hidden), nn.Linear(slot_dim, pool_hidden)
        self.slot_pool_w = nn.Linear(pool_hidden, 1)
        self.head = nn.Sequential(nn.LayerNorm(slot_dim), nn.Linear(slot_dim, latent), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(latent, latent), nn.ReLU(), nn.Dropout(dropout), nn.Linear(latent, 2))
        self.apply(lib._weights_init)

    def forward(self, ref, state=None, chunk=64):
        """state: {block: (conv state, SSM state)}. Without gradients, long videos go in pieces (their scan needs T x T memory)."""
        if not torch.is_grad_enabled() and ref.shape[1] > chunk:
            out = []
            for x in ref.split(chunk, 1):
                y, state = self.forward(x, state)
                out.append(y)
            return torch.cat(out, 1), state
        cache = library().MambaCache(key_value_memory_dict=dict(state or {}))
        s, cache = self.temporal.forward_window(ref, cache)
        h = self.slot_pool_norm(s)
        a = self.slot_pool_w(torch.tanh(self.slot_pool_V(h)) * torch.sigmoid(self.slot_pool_U(h))).softmax(2)
        return self.head((a * s).sum(2)), cache.key_value_memory_dict
