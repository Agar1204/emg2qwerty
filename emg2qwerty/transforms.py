# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np
import torch
import torchaudio


TTransformIn = TypeVar("TTransformIn")
TTransformOut = TypeVar("TTransformOut")
Transform = Callable[[TTransformIn], TTransformOut]


@dataclass
class ToTensor:
    """Extracts the specified ``fields`` from a numpy structured array
    and stacks them into a ``torch.Tensor``.

    Following TNC convention as a default, the returned tensor is of shape
    (time, field/batch, electrode_channel).

    Args:
        fields (list): List of field names to be extracted from the passed in
            structured numpy ndarray.
        stack_dim (int): The new dimension to insert while stacking
            ``fields``. (default: 1)
    """

    fields: Sequence[str] = ("emg_left", "emg_right")
    stack_dim: int = 1

    def __call__(self, data: np.ndarray) -> torch.Tensor:
        return torch.stack(
            [torch.as_tensor(data[f]) for f in self.fields], dim=self.stack_dim
        )


@dataclass
class Lambda:
    """Applies a custom lambda function as a transform.

    Args:
        lambd (lambda): Lambda to wrap within.
    """

    lambd: Transform[Any, Any]

    def __call__(self, data: Any) -> Any:
        return self.lambd(data)


@dataclass
class ForEach:
    """Applies the provided ``transform`` over each item of a batch
    independently. By default, assumes the input is of shape (T, N, ...).

    Args:
        transform (Callable): The transform to apply to each batch item of
            the input tensor.
        batch_dim (int): The bach dimension, i.e., the dim along which to
            unstack/unbind the input tensor prior to mapping over
            ``transform`` and restacking. (default: 1)
    """

    transform: Transform[torch.Tensor, torch.Tensor]
    batch_dim: int = 1

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [self.transform(t) for t in tensor.unbind(self.batch_dim)],
            dim=self.batch_dim,
        )


@dataclass
class Compose:
    """Compose a chain of transforms.

    Args:
        transforms (list): List of transforms to compose.
    """

    transforms: Sequence[Transform[Any, Any]]

    def __call__(self, data: Any) -> Any:
        for transform in self.transforms:
            data = transform(data)
        return data


@dataclass
class RandomBandRotation:
    """Applies band rotation augmentation by shifting the electrode channels
    by an offset value randomly chosen from ``offsets``. By default, assumes
    the input is of shape (..., C).

    NOTE: If the input is 3D with batch dim (TNC), then this transform
    applies band rotation for all items in the batch with the same offset.
    To apply different rotations each batch item, use the ``ForEach`` wrapper.

    Args:
        offsets (list): List of integers denoting the offsets by which the
            electrodes are allowed to be shift. A random offset from this
            list is chosen for each application of the transform.
        channel_dim (int): The electrode channel dimension. (default: -1)
    """

    offsets: Sequence[int] = (-1, 0, 1)
    channel_dim: int = -1

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        offset = np.random.choice(self.offsets) if len(self.offsets) > 0 else 0
        return tensor.roll(offset, dims=self.channel_dim)


@dataclass
class TemporalAlignmentJitter:
    """Applies a temporal jittering augmentation that randomly jitters the
    alignment of left and right EMG data by up to ``max_offset`` timesteps.
    The input must be of shape (T, ...).

    Args:
        max_offset (int): The maximum amount of alignment jittering in terms
            of number of timesteps.
        stack_dim (int): The dimension along which the left and right data
            are stacked. See ``ToTensor()``. (default: 1)
    """

    max_offset: int
    stack_dim: int = 1

    def __post_init__(self) -> None:
        assert self.max_offset >= 0

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        assert tensor.shape[self.stack_dim] == 2
        left, right = tensor.unbind(self.stack_dim)

        offset = np.random.randint(-self.max_offset, self.max_offset + 1)
        if offset > 0:
            left = left[offset:]
            right = right[:-offset]
        if offset < 0:
            left = left[:offset]
            right = right[-offset:]

        return torch.stack([left, right], dim=self.stack_dim)


@dataclass
class EMGDownsample:
    """Downsample raw EMG along time.

    ``factor: 2`` takes 2 kHz EMG to 1 kHz. ``subsample`` keeps every
    ``factor``-th sample. ``filtered`` low-pass resamples with torchaudio
    to limit aliasing.

    Args:
        factor (int): Integer downsample factor. ``1`` is a no-op.
            (default: ``1``)
        method (str): ``"subsample"`` or ``"filtered"``. (default: ``"filtered"``)
    """

    factor: int = 1
    method: str = "filtered"

    def __post_init__(self):
        assert self.factor >= 1
        assert self.method in ["filtered", "subsample"]

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.factor == 1:
            return tensor

        if self.method == "subsample":
            return tensor[::self.factor]

        # Input shape: (T, ..., C)
        # Move time to the final dimension for torchaudio.
        x = tensor.movedim(0, -1)

        resampler = torchaudio.transforms.Resample(
            orig_freq=2000,
            new_freq=2000 // self.factor,
        )

        x = resampler(x)
        return x.movedim(-1, 0)


@dataclass
class ChannelAblation:
    """Zeroes out (ablates) electrode channels not in ``keep_channels``.

    Operates on the raw EMG tensor of shape (T, 2, 16) -- i.e. after
    ``ToTensor`` and before ``LogSpectrogram`` -- and preserves the input
    shape so downstream modules (e.g. ``TDSConvCTCModule`` with
    ``in_features=272`` on the downsample pipeline, or ``528`` on the
    commented Part C pipeline) work unchanged: dropped channels become a constant
    zero signal (a constant ``log10(1e-6)`` after ``LogSpectrogram``)
    instead of being removed.

    Ordering vs ``RandomBandRotation``: this transform must run *after*
    any channel-roll augmentation. If it ran before ``RandomBandRotation``,
    the roll would shift kept channels into masked indices (and zeros into
    kept indices), so the masked indices would no longer be zero. Placed
    after rotation, the indices in ``keep_channels`` are exactly the ones
    that survive. Note, however, that rotation *before* ablation can roll
    a neighbouring (nominally dropped) channel into a kept index; for a
    strict physical-electrode ablation, disable ``RandomBandRotation``
    for ablated runs (e.g. ``band_rotation.transform.offsets=[0]``).

    Args:
        keep_channels (list or None): Electrode channel indices (along the
            last axis) to keep. All other channels are set to 0.0. If
            ``None``, all channels are kept and this is a no-op.
            (default: ``None``)
        channel_dim (int): The electrode channel dimension. (default: -1)
    """

    keep_channels: Sequence[int] | None = None
    channel_dim: int = -1

    def __post_init__(self) -> None:
        if self.keep_channels is None:
            return
        keep = tuple(int(channel) for channel in self.keep_channels)
        if len(keep) == 0:
            raise ValueError("keep_channels must be non-empty or None")
        if len(set(keep)) != len(keep):
            raise ValueError(f"keep_channels has duplicates: {keep}")
        if any(channel < 0 for channel in keep):
            raise ValueError(f"keep_channels must be >= 0, got: {keep}")
        # Normalise (e.g. Hydra ListConfig / list) to a plain tuple.
        self.keep_channels = keep

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.keep_channels is None:
            return tensor

        channel_dim = self.channel_dim
        if channel_dim < 0:
            channel_dim += tensor.ndim
        num_channels = tensor.shape[channel_dim]
        if max(self.keep_channels) >= num_channels:
            raise ValueError(
                f"keep_channels {self.keep_channels} out of range for "
                f"tensor with {num_channels} channels on dim "
                f"{self.channel_dim}"
            )

        mask = torch.zeros(
            num_channels, dtype=tensor.dtype, device=tensor.device
        )
        mask[list(self.keep_channels)] = 1.0
        mask_shape = [1] * tensor.ndim
        mask_shape[channel_dim] = num_channels
        # Multiplication (not in-place) so the caller's tensor is untouched.
        return tensor * mask.reshape(mask_shape)


@dataclass
class RandomChannelDropout:
    """Stochastic electrode dropout for spatial regularization.

    Operates on the raw EMG tensor of shape (T, 2, 16) -- i.e. after
    ``ToTensor`` / ``ChannelAblation`` and before ``LogSpectrogram`` --
    and preserves the input shape. Each electrode index along
    ``channel_dim`` is zeroed independently with probability ``p``
    (same mask applied to both wrist bands). No inverted-dropout
    rescaling is applied, so dropped channels match the zero-mask
    semantics of ``ChannelAblation``.

    Wire this into the *train* transform pipeline only. Val/test should
    omit it so evaluation sees a deterministic channel set. Default
    ``p=0`` is a no-op so Part C ablation sweeps are unaffected unless
    you override e.g. ``random_channel_dropout.p=0.1``.

    Args:
        p (float): Per-channel drop probability in ``[0, 1)``.
            (default: ``0.0``, no-op)
        channel_dim (int): The electrode channel dimension. (default: -1)
    """

    p: float = 0.0
    channel_dim: int = -1

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.p) < 1.0):
            raise ValueError(f"p must be in [0, 1), got: {self.p}")
        self.p = float(self.p)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.p <= 0.0:
            return tensor

        channel_dim = self.channel_dim
        if channel_dim < 0:
            channel_dim += tensor.ndim
        num_channels = tensor.shape[channel_dim]

        # One Bernoulli decision per electrode index, shared across bands.
        keep = torch.rand(num_channels, device=tensor.device) >= self.p
        if not bool(keep.any()):
            # Avoid wiping the entire input on an unlucky draw.
            keep[int(torch.randint(num_channels, (1,)).item())] = True

        mask_shape = [1] * tensor.ndim
        mask_shape[channel_dim] = num_channels
        mask = keep.to(dtype=tensor.dtype).reshape(mask_shape)
        return tensor * mask


@dataclass
class LogSpectrogram:
    """Creates log10-scaled spectrogram from an EMG signal. In the case of
    multi-channeled signal, the channels are treated independently.
    The input must be of shape (T, ...) and the returned spectrogram
    is of shape (T, ..., freq).

    Args:
        n_fft (int): Size of FFT, creates n_fft // 2 + 1 frequency bins.
            (default: 64)
        hop_length (int): Number of samples to stride between consecutive
            STFT windows. (default: 16)
    """

    n_fft: int = 64
    hop_length: int = 16

    def __post_init__(self) -> None:
        self.spectrogram = torchaudio.transforms.Spectrogram(
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            normalized=True,
            # Disable centering of FFT windows to avoid padding inconsistencies
            # between train and test (due to differing window lengths), as well
            # as to be more faithful to real-time/streaming execution.
            center=False,
        )

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        x = tensor.movedim(0, -1)  # (T, ..., C) -> (..., C, T)
        spec = self.spectrogram(x)  # (..., C, freq, T)
        logspec = torch.log10(spec + 1e-6)  # (..., C, freq, T)
        return logspec.movedim(-1, 0)  # (T, ..., C, freq)


@dataclass
class SpecAugment:
    """Applies time and frequency masking as per the paper
    "SpecAugment: A Simple Data Augmentation Method for Automatic Speech
    Recognition, Park et al" (https://arxiv.org/abs/1904.08779).

    Args:
        n_time_masks (int): Maximum number of time masks to apply,
            uniformly sampled from 0. (default: 0)
        time_mask_param (int): Maximum length of each time mask,
            uniformly sampled from 0. (default: 0)
        iid_time_masks (int): Whether to apply different time masks to
            each band/channel (default: True)
        n_freq_masks (int): Maximum number of frequency masks to apply,
            uniformly sampled from 0. (default: 0)
        freq_mask_param (int): Maximum length of each frequency mask,
            uniformly sampled from 0. (default: 0)
        iid_freq_masks (int): Whether to apply different frequency masks to
            each band/channel (default: True)
        mask_value (float): Value to assign to the masked columns (default: 0.)
    """

    n_time_masks: int = 0
    time_mask_param: int = 0
    iid_time_masks: bool = True
    n_freq_masks: int = 0
    freq_mask_param: int = 0
    iid_freq_masks: bool = True
    mask_value: float = 0.0

    def __post_init__(self) -> None:
        self.time_mask = torchaudio.transforms.TimeMasking(
            self.time_mask_param, iid_masks=self.iid_time_masks
        )
        self.freq_mask = torchaudio.transforms.FrequencyMasking(
            self.freq_mask_param, iid_masks=self.iid_freq_masks
        )

    def __call__(self, specgram: torch.Tensor) -> torch.Tensor:
        # (T, ..., C, freq) -> (..., C, freq, T)
        x = specgram.movedim(0, -1)

        # Time masks
        n_t_masks = np.random.randint(self.n_time_masks + 1)
        for _ in range(n_t_masks):
            x = self.time_mask(x, mask_value=self.mask_value)

        # Frequency masks
        n_f_masks = np.random.randint(self.n_freq_masks + 1)
        for _ in range(n_f_masks):
            x = self.freq_mask(x, mask_value=self.mask_value)

        # (..., C, freq, T) -> (T, ..., C, freq)
        return x.movedim(-1, 0)


@dataclass
class TimeStretch:
    # Time stretch: speeds up / slows down the spectrogram to mimic different
    # typing speeds. Only the time axis gets resampled so the frequencies stay
    # the same. rate > 1 = slower typing, rate < 1 = faster. Train only.
    rate_range: Sequence[float] = (0.8, 1.2)

    def __call__(self, specgram: torch.Tensor) -> torch.Tensor:
        rate = np.random.uniform(*self.rate_range)
        T = specgram.shape[0]
        new_T = max(1, round(T * rate))
        if new_T == T:
            return specgram

        # interpolate needs (batch, channels, time)
        x = specgram.reshape(T, -1).T.unsqueeze(0)
        x = torch.nn.functional.interpolate(
            x, size=new_T, mode="linear", align_corners=True
        )
        return x.squeeze(0).T.reshape(new_T, *specgram.shape[1:])