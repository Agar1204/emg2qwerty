"""Sanity checks for ``emg2qwerty.transforms.ChannelAblation``.

Run directly::

    python part_c/test_channel_ablation.py

or under pytest::

    pytest part_c/test_channel_ablation.py

For 16 / 8 / 4 / 2 kept channels this verifies that:
  * the output shape stays (T, 2, 16), so ``TDSConvCTCModule``
    (``in_features=528``) works unchanged,
  * kept channels are bit-identical to the input,
  * dropped channels are strictly 0.0,
  * the input tensor is not mutated in place,
  * ``keep_channels=None`` is a no-op.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from emg2qwerty.transforms import ChannelAblation

# (keep_channels, expected number kept) -- evenly spaced electrodes.
CASES = [
    (list(range(16)), 16),
    ([0, 2, 4, 6, 8, 10, 12, 14], 8),
    ([0, 4, 8, 12], 4),
    ([0, 8], 2),
]


def _check(keep_channels, n_keep):
    torch.manual_seed(0)
    x = torch.randn(100, 2, 16)  # (T, bands, channels)
    x_before = x.clone()

    out = ChannelAblation(keep_channels=keep_channels)(x)

    # Shape preserved: (T, 2, 16)
    assert out.shape == (100, 2, 16), f"shape changed: {tuple(out.shape)}"
    assert out.shape == x.shape

    # Input not mutated in place
    assert torch.equal(x, x_before), "input tensor was mutated"

    kept = list(keep_channels)
    dropped = [c for c in range(16) if c not in kept]
    assert len(kept) == n_keep and len(dropped) == 16 - n_keep

    # Kept channels unchanged
    assert torch.equal(out[:, :, kept], x_before[:, :, kept]), (
        f"kept channels changed for keep_channels={kept}"
    )

    # Dropped channels strictly 0.0
    if dropped:
        dropped_vals = out[:, :, dropped]
        assert torch.all(dropped_vals == 0.0), (
            f"dropped channels not all 0.0 for keep_channels={kept}: "
            f"max abs = {dropped_vals.abs().max().item()}"
        )


def test_channel_ablation_keeps_shape_and_zeroes_dropped():
    for keep_channels, n_keep in CASES:
        _check(keep_channels, n_keep)


def test_channel_ablation_none_is_noop():
    torch.manual_seed(0)
    x = torch.randn(100, 2, 16)
    out = ChannelAblation(keep_channels=None)(x)
    assert out.shape == x.shape
    assert torch.equal(out, x)


def test_channel_ablation_all_16_is_identity():
    torch.manual_seed(0)
    x = torch.randn(100, 2, 16)
    out = ChannelAblation(keep_channels=list(range(16)))(x)
    assert torch.equal(out, x)


if __name__ == "__main__":
    for keep_channels, n_keep in CASES:
        _check(keep_channels, n_keep)
        print(
            f"PASS keep={n_keep:2d} channels {keep_channels}: "
            "shape (100, 2, 16), kept unchanged, dropped == 0.0"
        )
    test_channel_ablation_none_is_noop()
    print("PASS keep=None: no-op")
    print("All ChannelAblation sanity checks passed.")
