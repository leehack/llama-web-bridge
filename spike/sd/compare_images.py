#!/usr/bin/env python3
"""Converts sd_spike PPM outputs to PNG and reports PSNR / mean absolute error against a reference."""
import struct
import sys
import zlib

import numpy as np


def read_ppm(path):
    data = open(path, "rb").read()
    parts = data.split(b"\n", 3)
    assert parts[0] == b"P6", path
    width, height = map(int, parts[1].split())
    return np.frombuffer(parts[3], dtype=np.uint8, count=width * height * 3).reshape(height, width, 3)


def write_png(path, image):
    height, width, _ = image.shape
    raw = b"".join(b"\x00" + image[y].tobytes() for y in range(height))

    def chunk(kind, payload):
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)

    with open(path, "wb") as out:
        out.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                  + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


reference = read_ppm(sys.argv[1])
write_png(sys.argv[1][:-4] + ".png", reference)
for path in sys.argv[2:]:
    image = read_ppm(path)
    write_png(path[:-4] + ".png", image)
    diff = image.astype(np.float64) - reference.astype(np.float64)
    mse = float((diff ** 2).mean())
    psnr = float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)
    print(f"{path.split('/')[-1]:40s} psnr={psnr:6.2f} dB  mae={np.abs(diff).mean():6.3f}  max={np.abs(diff).max():.0f}  identical={mse == 0}")
