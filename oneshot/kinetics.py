"""CONTROL EXPERIMENT ONLY: Kinetics-400 weights for the trunk of the R(2+1)D-18 variant (r2plus1d.py). The project's models are trained from
random weights; this file exists to measure what pre-training adds to the same network, data and recipe (config key: control_init: kinetics400).

Weights: torchvision r2plus1d_18, KINETICS400_V1 (supervised action recognition, 16 frames, 112 px). Every trunk tensor has a counterpart of the same
shape, and src/data.py normalizes images with the same mean and std. Heads stay random. Differences that remain with the network the weights were trained in: temporal convolutions pad the past only, and time is
halved once instead of three times. No public weights fit the Conv-Swin trunk, so the control is made on R(2+1)D-18.
Checkpoints of such runs carry another origin (train.py), so the code of the from-scratch models refuses them.
"""
import re

NAMES = [(r"^layer(\d)\.(\d)\.conv(\d)\.0\.", r"l\1.\2.c\3."), (r"^layer(\d)\.(\d)\.conv(\d)\.1\.", r"l\1.\2.b\3."), (r"^layer(\d)\.(\d)\.downsample\.", r"l\1.\2.down.")]


def rename(k):
    for a, b in NAMES:
        k = re.sub(a, b, k)
    return k


def load_kinetics(model, state=None):
    """Copies the trunk weights into the model, in place. -> number of tensors copied."""
    if state is None:
        from torchvision.models.video import R2Plus1D_18_Weights
        state = R2Plus1D_18_Weights.KINETICS400_V1.get_state_dict(progress=False, check_hash=True)
    new = {rename(k): v.clone() for k, v in state.items() if not k.startswith("fc.")}
    own = model.state_dict(); trunk = {k for k in own if re.match(r"(stem|l[1-4])\.", k)}
    assert set(new) == trunk, sorted(set(new) ^ trunk)[:5]
    assert all(own[k].shape == v.shape for k, v in new.items())
    model.load_state_dict(new, strict=False)
    return len(new)
