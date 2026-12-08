"""Sanity checks for ``emg2qwerty.transforms.RandomChannelDropout``.

Run::

    python part_c/test_random_channel_dropout.py
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from emg2qwerty.transforms import RandomChannelDropout


def test_p0_is_noop():
    torch.manual_seed(0)
    x = torch.randn(50, 2, 16)
    out = RandomChannelDropout(p=0.0)(x)
    assert out.shape == (50, 2, 16)
    assert torch.equal(out, x)


def test_p_drops_some_channels_and_keeps_shape():
    torch.manual_seed(0)
    x = torch.randn(50, 2, 16)
    # High p so we almost surely drop something across a few calls.
    transform = RandomChannelDropout(p=0.5)
    saw_drop = False
    for _ in range(20):
        out = transform(x)
        assert out.shape == (50, 2, 16)
        dropped = (out.abs().sum(dim=(0, 1)) == 0)
        kept = ~dropped
        assert bool(kept.any()), "all channels dropped"
        if bool(dropped.any()):
            saw_drop = True
            # Dropped channels are strictly zero; kept match input.
            assert torch.all(out[:, :, dropped] == 0.0)
            assert torch.equal(out[:, :, kept], x[:, :, kept])
    assert saw_drop, "expected at least one dropout event at p=0.5"


def test_invalid_p_raises():
    try:
        RandomChannelDropout(p=1.0)
    except ValueError:
        return
    raise AssertionError("p=1.0 should raise ValueError")


if __name__ == "__main__":
    test_p0_is_noop()
    print("PASS p=0.0: no-op, shape preserved")
    test_p_drops_some_channels_and_keeps_shape()
    print("PASS p=0.5: shape (T,2,16), dropped==0, kept unchanged")
    test_invalid_p_raises()
    print("PASS invalid p raises")
    print("All RandomChannelDropout sanity checks passed.")
