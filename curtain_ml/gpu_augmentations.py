"""Batched tensor augmentations for CUDA and ROCm training devices."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy
import torch
import torch.nn.functional as functional

from curtain_ml.training import IMAGENET_MEAN, IMAGENET_STD


SUBTITLES = (
    "I'm not going anywhere.", "What are you doing here?", "We have to go. Now.",
    "- Where is he?\n- I don't know.", "[DOOR CLOSES]", "You don't understand.",
    "It was never about the money.", "Tell me what happened.", "[THUNDER RUMBLING]",
    "Don't look at me like that.", "I'll be right back.", "He said he'd call.",
    "That's not what I meant.", "Get in the car!", "No one has to know.",
    "- Somewhere over the rainbow -", "Is that clear?", "Why would I lie?",
    "Merci beaucoup.", "Leave it. Let's go.", "Where were you last night?",
    "Keep your voice down.", "We've been here before.", "It's late. Go home.",
)


def _text_bank(size: int, count: int = 96, seed: int = 7) -> torch.Tensor:
    """[count, 4, size, size] RGBA overlays: subtitle lines (white or yellow,
    outlined) near the bottom, and faint corner logos/watermarks."""
    import random

    from PIL import Image, ImageDraw, ImageFont

    rng = random.Random(seed)
    bank = []
    for index in range(count):
        canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(canvas)
        text = rng.choice(SUBTITLES)
        if index % 4 == 3:  # a logo or watermark in a corner
            font = ImageFont.load_default(size=rng.randint(size // 16, size // 9))
            word = rng.choice(("HBO", "NETFLIX", "BBC", "4K", "CC", "TCM", "@clips", "MUBI"))
            box = draw.textbbox((0, 0), word, font=font)
            x = rng.choice((4, size - (box[2] - box[0]) - 4))
            y = rng.choice((4, size - (box[3] - box[1]) - 6))
            draw.text((x, y), word, font=font, fill=(255, 255, 255, rng.randint(90, 200)))
        else:
            font = ImageFont.load_default(size=rng.randint(size // 18, size // 10))
            box = draw.multiline_textbbox((0, 0), text, font=font, align="center")
            width, height = box[2] - box[0], box[3] - box[1]
            x = max(0, (size - width) // 2 + rng.randint(-size // 20, size // 20))
            y = size - height - rng.randint(size // 20, size // 6)
            colour = (255, 255, 255, 255) if rng.random() < 0.8 else (255, 230, 60, 255)
            draw.multiline_text((x, y), text, font=font, fill=colour, align="center",
                                stroke_width=max(1, size // 96), stroke_fill=(0, 0, 0, 255))
        bank.append(torch.from_numpy(numpy.array(canvas)).permute(2, 0, 1))
    return torch.stack(bank).float().div_(255)


class PaddedFrames(NamedTuple):
    """Frames of mixed sizes in one zero-padded uint8 [N, 3, H, W] tensor
    (each at the top left) and their [N, 2] (height, width). Built on the CPU
    (in DataLoader workers: see pad_frames), it is pinned and copied to the
    GPU in one transfer instead of one blocking copy per frame."""
    pixels: torch.Tensor
    sizes: torch.Tensor


def pad_frames(images: list[torch.Tensor]) -> PaddedFrames:
    if not images:
        raise ValueError("Cannot augment an empty image batch")
    if any(image.ndim != 3 or image.shape[0] != 3 for image in images):
        raise ValueError("Expected RGB tensors shaped [3, height, width]")
    sizes = torch.tensor([image.shape[1:] for image in images], dtype=torch.int32)
    height, width = sizes.amax(dim=0).tolist()
    pixels = torch.zeros((len(images), 3, height, width), dtype=torch.uint8)
    for index, image in enumerate(images):
        pixels[index, :, : image.shape[1], : image.shape[2]] = image
    return PaddedFrames(pixels, sizes)


class GpuCombinedAugmenter:
    """Create global and local positive pairs entirely on an accelerator.

    hard=True (the all-films recipe) adds, on top of the original views:
    local positives of other sizes and shapes (0.6-1.4x a tile, aspect 0.7-1.4,
    for tight crops and slivers), subtitles/logos/UI bars on the query-side
    views (global crop and shifted tile), and film grain and sharpening.
    tight=True (with hard) makes those reshaped positives three quarters of
    them and smaller and thinner: 0.4-1.4x a tile, aspect 0.5-2. A tight crop
    (20-35% of the frame) or its 60% corner pieces is 0.5-1.4 of an index tile;
    with 0.6-1.4 tight crops found the exact frame 22 of 40 times.
    paired=True: the batch is (frame, neighbour) pairs; both get the same tile.
    web_colour=True: half the damaged query-side views also get a web regrade
    (see _web_grade), far outside the lighting changes above.
    """

    def __init__(self, image_size: int = 192, grid_size: int = 4, hard: bool = False,
                 tight: bool = False, web_colour: bool = False):
        if image_size < 1:
            raise ValueError("Image size must be positive")
        if grid_size < 2:
            raise ValueError("Grid size must be at least two")
        self.image_size = image_size
        self.grid_size = grid_size
        self.hard = hard
        self.tight = tight
        self.web_colour = web_colour
        self.bank = _text_bank(image_size) if hard else None
        self._bank_device: torch.Tensor | None = None  # bank on the training device, made once

    def compile(self) -> None:
        """torch.compile _appearance, the long chain of per-pixel steps on the
        192 px views: they fuse into a few kernels instead of dozens of passes
        over every view. Shapes are fixed per run (view count, image size)."""
        self._appearance = torch.compile(self._appearance, dynamic=False)

    @staticmethod
    def _uniform(
        count: int,
        low: float,
        high: float,
        device: torch.device,
    ) -> torch.Tensor:
        return torch.empty(count, device=device).uniform_(low, high)

    def _padded_batch(
        self, frames: PaddedFrames, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Asynchronous when the loader pinned the pixels; if already staged on
        # `device` (e.g. via a prefetch copy stream), skip the H2D transfer.
        batch = frames.pixels if frames.pixels.device == device else frames.pixels.to(device, non_blocking=True)
        sizes = frames.sizes.to(device=device, dtype=torch.float32, non_blocking=True)
        heights, widths = sizes.unbind(dim=1)
        working_dtype = torch.float16 if device.type == "cuda" else torch.float32
        return batch.to(working_dtype), heights, widths

    @staticmethod
    def _full_boxes(heights: torch.Tensor, widths: torch.Tensor) -> torch.Tensor:
        zeros = torch.zeros_like(widths)
        return torch.stack((zeros, zeros, widths, heights), dim=1)

    def _global_boxes(
        self, heights: torch.Tensor, widths: torch.Tensor
    ) -> torch.Tensor:
        """Mix full, mild-center, off-center, and strong global crops."""
        device = heights.device
        count = len(heights)
        draw = torch.rand(count, device=device)
        mild = (draw >= 0.20) & (draw < 0.45)
        off_center = (draw >= 0.45) & (draw < 0.75)
        strong = draw >= 0.75
        # Each family's range by elementwise selection (no counts or boolean
        # indexing: those wait for the GPU): full 1, mild 0.85-1, off-center
        # 0.70-0.90, strong 0.60-0.70.
        low = torch.where(mild, 0.85, torch.where(off_center, 0.70, torch.where(strong, 0.60, 1.0)))
        high = torch.where(mild, 1.0, torch.where(off_center, 0.90, torch.where(strong, 0.70, 1.0)))
        fractions = low + (high - low) * torch.rand(count, device=device)

        crop_widths = widths * fractions
        crop_heights = heights * fractions
        available_x = widths - crop_widths
        available_y = heights - crop_heights
        random_x = torch.rand(count, device=device)
        random_y = torch.rand(count, device=device)
        left = available_x * random_x
        top = available_y * random_y

        # Mild crops stay near the center; other crop families cover the frame.
        center_jitter_x = self._uniform(count, -0.10, 0.10, device) * available_x
        center_jitter_y = self._uniform(count, -0.10, 0.10, device) * available_y
        centered_left = (available_x * 0.5 + center_jitter_x).clamp(min=0)
        centered_top = (available_y * 0.5 + center_jitter_y).clamp(min=0)
        centered_left = torch.minimum(centered_left, available_x)
        centered_top = torch.minimum(centered_top, available_y)
        left = torch.where(mild, centered_left, left)
        top = torch.where(mild, centered_top, top)
        return torch.stack(
            (left, top, left + crop_widths, top + crop_heights), dim=1
        )

    def _tile_boxes(
        self, heights: torch.Tensor, widths: torch.Tensor, paired: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return exact grid cells and same-sized crops shifted by half a tile
        (with hard, half of them also rescaled and reshaped)."""
        device = heights.device
        count = len(heights)
        if paired:  # a frame and its neighbour: the same cell of each
            tile = torch.randint(self.grid_size * self.grid_size, (count // 2,), device=device)
            tile = tile.repeat_interleave(2)
        else:
            tile = torch.randint(self.grid_size * self.grid_size, (count,), device=device)
        rows = torch.div(tile, self.grid_size, rounding_mode="floor")
        columns = tile.remainder(self.grid_size)
        tile_widths = widths / self.grid_size
        tile_heights = heights / self.grid_size
        left = columns * tile_widths
        top = rows * tile_heights
        exact = torch.stack(
            (left, top, left + tile_widths, top + tile_heights), dim=1
        )

        delta_x = self._uniform(count, -0.5, 0.5, device) * tile_widths
        delta_y = self._uniform(count, -0.5, 0.5, device) * tile_heights
        crop_widths, crop_heights = tile_widths, tile_heights
        if self.hard:
            # A tight crop or a sliver's strip is rarely exactly a tile: half
            # the positives are 0.6-1.4x a tile, with aspect 0.7-1.4.
            share, smallest, (thinnest, widest) = (0.75, 0.4, (0.5, 2.0)) if self.tight else (0.5, 0.6, (0.7, 1.4))
            reshape = torch.rand(count, device=device) < share
            scale = torch.where(reshape, self._uniform(count, smallest, 1.4, device), 1.0)
            # Aspect drawn in log space, so tall and wide strips are as likely.
            aspect = self._uniform(count, numpy.log(thinnest), numpy.log(widest), device).exp()
            aspect = torch.where(reshape, aspect.sqrt(), 1.0)
            crop_widths = (tile_widths * scale * aspect).minimum(widths)
            crop_heights = (tile_heights * scale / aspect).minimum(heights)
        # Same centre as the cell, then shifted.
        centre_x = left + tile_widths / 2 + delta_x
        centre_y = top + tile_heights / 2 + delta_y
        shifted_left = (centre_x - crop_widths / 2).clamp(min=0)
        shifted_top = (centre_y - crop_heights / 2).clamp(min=0)
        shifted_left = torch.minimum(shifted_left, widths - crop_widths)
        shifted_top = torch.minimum(shifted_top, heights - crop_heights)
        shifted = torch.stack(
            (
                shifted_left,
                shifted_top,
                shifted_left + crop_widths,
                shifted_top + crop_heights,
            ),
            dim=1,
        )
        return exact, shifted

    def _crop_resize(self, images: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        """Fuse arbitrary rectangular crops and resize through grid sampling."""
        count, _channels, padded_height, padded_width = images.shape
        device = images.device
        dtype = images.dtype
        coordinates = torch.linspace(
            0, 1, self.image_size, device=device, dtype=dtype
        )
        x0, y0, x1, y1 = boxes.to(dtype).unbind(dim=1)
        x = x0[:, None, None] + (x1 - x0 - 1)[:, None, None] * coordinates[
            None, None, :
        ]
        y = y0[:, None, None] + (y1 - y0 - 1)[:, None, None] * coordinates[
            None, :, None
        ]
        x = x.expand(count, self.image_size, self.image_size)
        y = y.expand(count, self.image_size, self.image_size)
        normalized_x = x.mul(2 / max(1, padded_width - 1)).sub(1)
        normalized_y = y.mul(2 / max(1, padded_height - 1)).sub(1)
        grid = torch.stack((normalized_x, normalized_y), dim=-1)
        return functional.grid_sample(
            images,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )

    @staticmethod
    def _blur(images: torch.Tensor) -> torch.Tensor:
        kernel = images.new_tensor(
            [[1, 2, 1], [2, 4, 2], [1, 2, 1]]
        ).div_(16)
        kernel = kernel.view(1, 1, 3, 3).expand(3, 1, 3, 3)
        padded = functional.pad(images, (1, 1, 1, 1), mode="reflect")
        return functional.conv2d(padded, kernel, groups=3)

    def _overlay(self, images: torch.Tensor) -> torch.Tensor:
        """Subtitles or a logo (35%), or a phone/player UI bar (10%), on [0, 1] views.

        Static-sized slices of a random permutation operate only on the affected
        fraction of the batch with zero device syncs and static compile shapes."""
        device = images.device
        count = len(images)
        n_text = round(count * 0.35)
        n_bar = min(count - n_text, round(count * 0.10))
        if n_text == 0 and n_bar == 0:
            return images
        perm = torch.randperm(count, device=device)
        if n_text > 0:
            if self._bank_device is None or self._bank_device.device != device \
                    or self._bank_device.dtype != images.dtype:
                self._bank_device = self.bank.to(device=device, dtype=images.dtype)
            idx_t = perm[:n_text]
            sub = images.index_select(0, idx_t)
            pick = self._bank_device[torch.randint(len(self._bank_device), (n_text,), device=device)]
            alpha = pick[:, 3:4]
            images = images.index_copy(0, idx_t, sub * (1 - alpha) + pick[:, :3] * alpha)
        if n_bar > 0:
            idx_b = perm[n_text : n_text + n_bar]
            sub = images.index_select(0, idx_b)
            rows = torch.arange(self.image_size, device=device)[None, :]
            height = (self._uniform(n_bar, 0.03, 0.10, device) * self.image_size)[:, None]
            top = torch.rand(n_bar, device=device)[:, None] < 0.5
            covered = torch.where(top, rows < height, rows >= self.image_size - height)
            shade = torch.where(torch.rand(n_bar, device=device) < 0.7, 0.0, 0.95).to(images.dtype)
            images = images.index_copy(
                0, idx_b, torch.where(covered[:, None, :, None], shade[:, None, None, None], sub)
            )
        return images

    def _texture(self, images: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
        """Film grain (30%) or sharpening (15%), not on clean views."""
        device = images.device
        count = len(images)
        n_grain = round(count * 0.30)
        n_sharp = min(count - n_grain, round(count * 0.15))
        if n_grain == 0 and n_sharp == 0:
            return images
        perm = torch.randperm(count, device=device)
        if n_grain > 0:
            # Grain is a few pixels across: noise at half size, upsampled;
            # strongest in the mid-tones.
            idx_g = perm[:n_grain]
            sub = images.index_select(0, idx_g)
            half = self.image_size // 2
            noise = torch.randn(n_grain, 1, half, half, device=device, dtype=images.dtype)
            noise = functional.interpolate(noise, size=(self.image_size,) * 2, mode="bilinear")
            amount = self._uniform(n_grain, 0.01, 0.05, device).to(images.dtype)[:, None, None, None]
            mean_luma = sub.mean(dim=1, keepdim=True)
            weight = 4 * mean_luma * (1 - mean_luma)
            grainy = (sub + noise * amount * (0.4 + weight)).clamp(0, 1)
            keep = (~clean.index_select(0, idx_g))[:, None, None, None]
            images = images.index_copy(0, idx_g, torch.where(keep, grainy, sub))
        if n_sharp > 0:
            idx_s = perm[n_grain : n_grain + n_sharp]
            sub = images.index_select(0, idx_s)
            amount = self._uniform(n_sharp, 0.3, 1.0, device).to(images.dtype)[:, None, None, None]
            sharp = (sub + (sub - self._blur(sub)) * amount).clamp(0, 1)
            keep = (~clean.index_select(0, idx_s))[:, None, None, None]
            images = images.index_copy(0, idx_s, torch.where(keep, sharp, sub))
        return images

    def _appearance(self, images: torch.Tensor, overlay: bool = False) -> torch.Tensor:
        """Apply lighting, blur, degradation, quantization, and normalization
        (with hard: overlays on query-side views first, and texture)."""
        device = images.device
        count = len(images)
        images = images.div(255).clamp_(0, 1)
        if self.hard and overlay:
            images = self._overlay(images)
        regime = torch.rand(count, device=device)
        clean = regime < 0.20
        mild = (regime >= 0.20) & (regime < 0.70)
        strength = torch.where(mild, 0.35, torch.ones_like(regime))
        strength = torch.where(clean, torch.zeros_like(strength), strength)

        def factor(low: float, high: float) -> torch.Tensor:
            sampled = self._uniform(count, low, high, device)
            return 1 + (sampled - 1) * strength

        def channel_factor(low: float, high: float) -> torch.Tensor:
            sampled = torch.empty(count, 3, device=device).uniform_(low, high)
            return 1 + (sampled - 1) * strength[:, None]

        brightness = factor(0.60, 1.40)
        contrast = factor(0.75, 1.25)
        saturation = factor(0.50, 1.60)
        gamma = factor(0.75, 1.35)
        temperature = self._uniform(count, -0.08, 0.08, device) * strength
        # Another release or transfer of a film is regraded per channel: its own
        # gain and gamma for each channel (tints in any direction, not just
        # warm-cool), crushed or lifted blacks, and S-shaped or flattened tone
        # curves. A Godfather screenshot with 18% less green, 10% less blue and
        # crushed shadows scored 0.57 against its frame, 0.88 once colour-matched.
        channel_gain = channel_factor(0.85, 1.15)
        channel_gamma = channel_factor(0.88, 1.14)  # on top of gamma: kept narrow
        black_point = self._uniform(count, -0.05, 0.06, device) * strength  # > 0 crushes
        curve = self._uniform(count, -0.5, 0.5, device) * strength  # > 0 adds contrast
        greyscale = (torch.rand(count, device=device) < 0.05) & ~clean

        def luma(values: torch.Tensor) -> torch.Tensor:
            return (
                values[:, 0:1] * 0.299
                + values[:, 1:2] * 0.587
                + values[:, 2:3] * 0.114
            )

        images = images * brightness[:, None, None, None]
        contrast_mean = images.mean(dim=(1, 2, 3), keepdim=True)
        images = (images - contrast_mean) * contrast[:, None, None, None] + contrast_mean
        gray = luma(images)
        images = gray + (images - gray) * saturation[:, None, None, None]
        exponent = gamma[:, None] * channel_gamma
        images = images.clamp_(1e-4, 1).pow_(exponent[:, :, None, None])
        channel_gains = torch.stack(
            (1 + temperature, torch.ones_like(temperature), 1 - temperature), dim=1
        ) * channel_gain
        images = (images * channel_gains[:, :, None, None]).clamp_(0, 1)
        black = black_point[:, None, None, None]
        images = ((images - black) / (1 - black)).clamp_(0, 1)
        # Monotonic for |curve| <= 0.5: slope 1 + curve * (6x - 6x^2 - 1) > 0.
        bend = curve[:, None, None, None]
        images = images + bend * images * (1 - images) * (2 * images - 1)
        images = torch.where(
            greyscale[:, None, None, None], luma(images).expand_as(images), images
        )
        if self.web_colour and overlay:
            graded = (torch.rand(count, device=device) < 0.5) & ~clean
            images = torch.where(graded[:, None, None, None], self._web_grade(images, luma), images)

        n_blur = round(count * 0.20)
        if n_blur > 0:
            idx_blur = torch.randperm(count, device=device)[:n_blur]
            sub = images.index_select(0, idx_blur)
            keep = (~clean.index_select(0, idx_blur))[:, None, None, None]
            images = images.index_copy(0, idx_blur, torch.where(keep, self._blur(sub), sub))

        # Static-sized slices of a random permutation run antialias resize only
        # on the ~50% of views that keep it (6x less work than resizing 100% 3x)
        # with zero device syncs and static torch.compile shapes.
        n50 = round(count * 0.17)
        n65 = min(count - n50, round(count * 0.17))
        n80 = min(count - n50 - n65, round(count * 0.16))
        if n50 + n65 + n80 > 0:
            perm = torch.randperm(count, device=device)
            offset = 0
            for span, resolution_scale in ((n50, 0.50), (n65, 0.65), (n80, 0.80)):
                if span == 0:
                    continue
                idx = perm[offset : offset + span]
                offset += span
                sub = images.index_select(0, idx)
                reduced_size = max(1, round(self.image_size * resolution_scale))
                reduced = functional.interpolate(
                    sub,
                    size=(reduced_size, reduced_size),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )
                restored = functional.interpolate(
                    reduced,
                    size=(self.image_size, self.image_size),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )
                keep = (~clean.index_select(0, idx))[:, None, None, None]
                images = images.index_copy(0, idx, torch.where(keep, restored, sub))

        # GPU-friendly codec simulation: quality-dependent color quantization.
        compression_mask = ((torch.rand(count, device=device) < 0.70) & ~clean)[
            :, None, None, None
        ]
        levels = self._uniform(count, 40, 160, device).round()[:, None, None, None]
        quantized = (images * levels).round().div_(levels)
        images = torch.where(compression_mask, quantized, images)
        if self.hard:
            images = self._texture(images, clean)

        mean = images.new_tensor(IMAGENET_MEAN)[None, :, None, None]
        std = images.new_tensor(IMAGENET_STD)[None, :, None, None]
        return images.sub_(mean).div_(std).contiguous(memory_format=torch.channels_last)

    def _web_grade(self, images: torch.Tensor, luma) -> torch.Tensor:
        """A regraded release or a re-saved web copy: saturation 0.35-4.5x
        (log-uniform), brightness 0.7-1.9x, per-channel gain 0.75-1.25, then
        faded up to 30% toward a random tint (lifted, coloured blacks). A web
        Clockwork Orange frame had 4.5x our frame's saturation, 1.7x its
        brightness, blacks at 0.29 not 0.08 and 0.77x the blue; the right frame
        ranked 1622nd."""
        count, device = len(images), images.device
        saturation = torch.empty(count, device=device).uniform_(math.log(0.35), math.log(4.5)).exp()
        brightness = self._uniform(count, 0.7, 1.9, device)
        gain = torch.empty(count, 3, device=device).uniform_(0.75, 1.25)
        fade = self._uniform(count, 0.0, 0.3, device)[:, None, None, None]
        tint = torch.empty(count, 3, 1, 1, device=device).uniform_(0.2, 0.8)
        gray = luma(images)
        images = gray + (images - gray) * saturation[:, None, None, None]
        images = (images * brightness[:, None, None, None] * gain[:, :, None, None]).clamp(0, 1)
        return images * (1 - fade) + tint * fade

    @staticmethod
    def same_pairs(batch: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """[pairs] bool: a (frame, neighbour) pair that is the same picture (a
        static shot: no 1/48-frame block changes by more than 6 levels of 255),
        which no model can tell apart, so is not used as a negative. height,
        width: the smallest frame's (Python ints, so no device sync)."""
        small = functional.adaptive_avg_pool2d(batch[:, :, :height, :width].float().mean(dim=1, keepdim=True), (27, 48))
        return (small[0::2] - small[1::2]).abs().amax(dim=(1, 2, 3)) <= 6

    @torch.no_grad()
    def __call__(
        self, images: list[torch.Tensor] | PaddedFrames, device: torch.device | str, paired: bool = False,
        queries: list[torch.Tensor] | PaddedFrames | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Return full/global and exact/shifted local view pairs; with paired,
        also same_pairs for the batch's (frame, neighbour) pairs. images: a
        list of [3, H, W] uint8 frames, or them already padded (pad_frames).
        queries: a copy of each image (same size) to crop the query-side views
        (global, shifted) from, e.g. one put through a codec (curtain_ml.codec_pool)."""
        device = torch.device(device)
        images = images if isinstance(images, PaddedFrames) else pad_frames(images)
        batch, heights, widths = self._padded_batch(images, device)
        query_batch = batch
        if queries is not None:
            queries = queries if isinstance(queries, PaddedFrames) else pad_frames(queries)
            if not torch.equal(queries.sizes, images.sizes):
                raise ValueError("Each query copy must have its image's size")
            query_batch = self._padded_batch(queries, device)[0]
        full_boxes = self._full_boxes(heights, widths)
        global_boxes = self._global_boxes(heights, widths)
        exact_boxes, shifted_boxes = self._tile_boxes(heights, widths, paired)
        views = tuple(
            self._appearance(self._crop_resize(source, boxes), overlay)
            for source, boxes, overlay in ((batch, full_boxes, False), (query_batch, global_boxes, True),
                                           (batch, exact_boxes, False), (query_batch, shifted_boxes, True))
        )
        if not paired:
            return views
        height, width = images.sizes.amin(dim=0).tolist()
        return (*views, self.same_pairs(batch, height, width))
