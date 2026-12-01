#!/usr/bin/env python3
"""Generate a fixed set of sample training images.

The generation is seeded, so re-running the script reproduces the same
files byte-for-byte. Images deliberately vary in size (all at least 256px)
so random 224x224 crops have real variation.

Usage:
    python scripts/generate_samples.py [output_dir] [--count N] [--corrupt NAME]

With --corrupt, an additional truncated JPEG with the given basename is
written so the bad-image path can be exercised.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw

WIDTHS = [256, 320, 384, 300, 448, 288, 352, 512, 272, 400]
HEIGHTS = [300, 256, 288, 384, 336, 448, 320, 272, 360, 512]


def generate(output_dir: Path, count: int, corrupt_name: str | None) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261201)
    for i in range(count):
        width = WIDTHS[i % len(WIDTHS)]
        height = HEIGHTS[(i * 3 + 1) % len(HEIGHTS)]
        img = Image.new("RGB", (width, height))
        draw = ImageDraw.Draw(img)
        # Deterministic background gradient.
        base = (rng.randrange(40, 200), rng.randrange(40, 200), rng.randrange(40, 200))
        for y in range(height):
            shade = tuple(min(255, c + y // 4) for c in base)
            draw.line([(0, y), (width, y)], fill=shade)
        # Deterministic random rectangles.
        for _ in range(12):
            x0 = rng.randrange(0, width - 20)
            y0 = rng.randrange(0, height - 20)
            x1 = min(width, x0 + rng.randrange(10, 80))
            y1 = min(height, y0 + rng.randrange(10, 80))
            color = (rng.randrange(256), rng.randrange(256), rng.randrange(256))
            draw.rectangle([x0, y0, x1, y1], fill=color)
        draw.text((8, 8), f"sample-{i:02d}", fill=(255, 255, 255))
        img.save(output_dir / f"sample_{i:02d}.png", format="PNG", compress_level=6)

    if corrupt_name:
        # A truncated JPEG: valid header, then garbage that fails on load().
        good = output_dir / "sample_00.png"
        with Image.open(good) as im:
            im.convert("RGB").save(output_dir / corrupt_name, format="JPEG", quality=80)
        data = (output_dir / corrupt_name).read_bytes()
        (output_dir / corrupt_name).write_bytes(data[: len(data) // 3])
        print(f"wrote corrupt sample: {corrupt_name}")

    print(f"wrote {count} images to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", nargs="?", default="samples")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--corrupt", default=None)
    args = parser.parse_args()
    generate(Path(args.output_dir), args.count, args.corrupt)


if __name__ == "__main__":
    main()
