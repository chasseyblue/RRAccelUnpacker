#!/usr/bin/env python3
"""
Ridge Racer Accelerated / Ridge Racer Accelerated HD (iOS 4.2)
Vehicle Unpacker (.DAT)
script by Chassey Blue 
chasseyblue.com

"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import re
import shutil
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from PIL import Image
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Pillow is required: pip install pillow") from exc


@dataclass
class Entry:
    index: int
    name: str
    rel_offset: int
    type_id: int
    data: bytes

    @property
    def payload_size(self) -> int:
        if len(self.data) < 4:
            return 0
        return (self.data[0] << 16) | (self.data[1] << 8) | self.data[2]

    @property
    def chunk_flag(self) -> int:
        return self.data[3] if len(self.data) >= 4 else 0

    @property
    def format_byte(self) -> Optional[int]:
        return self.data[4] if len(self.data) > 4 else None


@dataclass
class MaterialGroup:
    texture_name: str
    aux_name: str
    triangles: List[Tuple[int, int, int]] = field(default_factory=list)


@dataclass
class Mesh:
    name: str
    variant: str
    positions: List[Tuple[float, float, float]]
    normals: List[Tuple[float, float, float]]
    uvs: List[Tuple[float, float]]
    colors_rgba: List[Tuple[int, int, int, int]]
    color_indices: List[int]
    groups: List[MaterialGroup]
    pivot: Optional[Tuple[float, float, float]] = None

    @property
    def triangle_count(self) -> int:
        return sum(len(group.triangles) for group in self.groups)


# -----------------------------------------------------------------------------
# Primitive readers
# -----------------------------------------------------------------------------

def u16be(buf: bytes, off: int) -> int:
    require(buf, off, 2, "u16be")
    return int.from_bytes(buf[off:off + 2], "big")


def u32be(buf: bytes, off: int) -> int:
    require(buf, off, 4, "u32be")
    return int.from_bytes(buf[off:off + 4], "big")


def f32be(buf: bytes, off: int) -> float:
    require(buf, off, 4, "f32be")
    return struct.unpack_from(">f", buf, off)[0]


def require(buf: bytes, off: int, size: int, what: str) -> None:
    if off < 0 or off + size > len(buf):
        raise ValueError(f"{what} overruns chunk at 0x{off:x} size {size}")


def clean_name(raw: bytes) -> str:
    return raw.decode("ascii", "replace").rstrip(" \x00")


def safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._")
    return cleaned or "unnamed"


# -----------------------------------------------------------------------------
# DAT container
# -----------------------------------------------------------------------------

def read_dat(path: Path) -> Tuple[bytes, List[Entry], int, int]:
    data = path.read_bytes()
    if len(data) < 7:
        raise ValueError("File is too small to contain the expected table header.")

    table_size = u32be(data, 0)
    count = data[5]
    table_start = 7
    table_end = table_start + count * 25

    # The first observed files have: u32 table_size, u8 unknown, u8 count, u8 unknown,
    # then count * 25-byte table rows. table_size == 4 + count*25 in the samples.
    expected_table_size = 4 + count * 25
    if table_size != expected_table_size:
        # Do not fail immediately; keep this visible in summary/manifest. The layout
        # still often works if the count byte is trustworthy.
        pass

    if table_end > len(data):
        raise ValueError(
            f"Entry table runs past EOF: count={count}, table_end=0x{table_end:x}, file=0x{len(data):x}"
        )

    payload_base = table_end
    rels: List[int] = []
    meta: List[Tuple[int, str, int, int]] = []
    for i in range(count):
        off = table_start + i * 25
        name = clean_name(data[off:off + 20])
        rel = u32be(data, off + 20)
        type_id = data[off + 24]
        rels.append(rel)
        meta.append((i, name, rel, type_id))

    payload_len = max(0, len(data) - payload_base)
    sorted_rels = sorted(set(r for r in rels if 0 <= r <= payload_len))

    entries: List[Entry] = []
    for i, name, rel, type_id in meta:
        if rel < 0 or rel > payload_len:
            chunk = b""
        else:
            next_rel = min((r for r in sorted_rels if r > rel), default=payload_len)
            chunk = data[payload_base + rel:payload_base + next_rel]
        entries.append(Entry(i, name, rel, type_id, chunk))

    return data, entries, payload_base, table_size


# -----------------------------------------------------------------------------
# Mesh parser
# -----------------------------------------------------------------------------

def parse_positions(buf: bytes, off: int, count: int) -> Tuple[List[Tuple[float, float, float]], int]:
    out: List[Tuple[float, float, float]] = []
    for _ in range(count):
        xyz = (f32be(buf, off), f32be(buf, off + 4), f32be(buf, off + 8))
        if not all(math.isfinite(v) for v in xyz):
            raise ValueError(f"non-finite position at 0x{off:x}")
        out.append(xyz)
        off += 12
    return out, off


def parse_vec3_counted_block(buf: bytes, off: int, label: str) -> Tuple[List[Tuple[float, float, float]], int]:
    count = u16be(buf, off)
    off += 2
    vectors, off = parse_positions(buf, off, count)
    return vectors, off


def parse_uv_counted_block(buf: bytes, off: int) -> Tuple[List[Tuple[float, float]], int]:
    count = u16be(buf, off)
    off += 2
    out: List[Tuple[float, float]] = []
    for _ in range(count):
        u = f32be(buf, off)
        v = f32be(buf, off + 4)
        if not (math.isfinite(u) and math.isfinite(v)):
            raise ValueError(f"non-finite UV at 0x{off:x}")
        out.append((u, v))
        off += 8
    return out, off


def read_fixed_name(buf: bytes, off: int, size: int = 20) -> Tuple[str, int]:
    require(buf, off, size, "fixed name")
    return clean_name(buf[off:off + size]), off + size


def parse_color_palette_and_indices(buf: bytes, off: int) -> Tuple[List[Tuple[int, int, int, int]], List[int], int]:
    color_count = u16be(buf, off)
    off += 2
    colors: List[Tuple[int, int, int, int]] = []
    for _ in range(color_count):
        require(buf, off, 4, "RGBA color")
        colors.append((buf[off], buf[off + 1], buf[off + 2], buf[off + 3]))
        off += 4

    color_index_count = u16be(buf, off)
    off += 2
    require(buf, off, color_index_count * 2, "color index block")
    color_indices = [u16be(buf, off + i * 2) for i in range(color_index_count)]
    off += color_index_count * 2
    return colors, color_indices, off


def parse_material_groups(buf: bytes, off: int) -> Tuple[List[MaterialGroup], int, int]:
    total_triangles = u32be(buf, off)
    off += 4
    group_count = u16be(buf, off)
    off += 2

    if group_count > 128:
        raise ValueError(f"implausible material group count {group_count}")

    groups: List[MaterialGroup] = []
    for group_index in range(group_count):
        require(buf, off, 45, "material group header")
        _unk = u16be(buf, off)
        off += 2
        _pad_or_flags = buf[off]
        off += 1
        texture_name, off = read_fixed_name(buf, off, 20)
        aux_name, off = read_fixed_name(buf, off, 20)
        tri_count = u16be(buf, off)
        off += 2

        tris: List[Tuple[int, int, int]] = []
        require(buf, off, tri_count * 6, f"triangle index block group {group_index}")
        for _ in range(tri_count):
            tris.append((u16be(buf, off), u16be(buf, off + 2), u16be(buf, off + 4)))
            off += 6
        groups.append(MaterialGroup(texture_name, aux_name, tris))

    # Most mesh chunks have tiny trailing padding. Preserve the parsed result but
    # normalize offsets so the manifest does not flag harmless <=4 byte padding.
    if 0 <= len(buf) - off <= 4:
        off = len(buf)

    return groups, off, total_triangles


def parse_mesh_normal(entry: Entry) -> Mesh:
    b = entry.data
    if len(b) < 9:
        raise ValueError("chunk too short for normal mesh")

    # Mesh chunk header is: 24-bit payload length, flag, mesh fmt/subtype byte,
    # then u32be vertex count at +5 for normal chunks.
    vertex_count = u32be(b, 5)
    if vertex_count <= 0 or vertex_count > 200000:
        raise ValueError(f"implausible vertex count {vertex_count}")

    positions, off = parse_positions(b, 9, vertex_count)
    colors, color_indices, off = parse_color_palette_and_indices(b, off)
    normals, off = parse_vec3_counted_block(b, off, "normals")
    uvs, off = parse_uv_counted_block(b, off)
    groups, off, total_triangles = parse_material_groups(b, off)

    validate_mesh_blocks(entry.name, positions, normals, uvs, color_indices, groups, total_triangles)
    return Mesh(entry.name, "normal", positions, normals, uvs, colors, color_indices, groups)


def parse_mesh_tire(entry: Entry) -> Mesh:
    b = entry.data
    if len(b) < 21:
        raise ValueError("chunk too short for tire mesh")

    # Tire chunks have an extra prefix after the chunk header. In all observed
    # files the pivot/offset is stored as three big-endian floats at +7, +11, +15,
    # followed by a u16 vertex count at +19 and positions at +21.
    pivot = (f32be(b, 7), f32be(b, 11), f32be(b, 15))
    vertex_count = u16be(b, 19)
    if vertex_count <= 0 or vertex_count > 20000:
        raise ValueError(f"implausible tire vertex count {vertex_count}")

    positions, off = parse_positions(b, 21, vertex_count)
    colors, color_indices, off = parse_color_palette_and_indices(b, off)
    normals, off = parse_vec3_counted_block(b, off, "normals")
    uvs, off = parse_uv_counted_block(b, off)
    groups, off, total_triangles = parse_material_groups(b, off)

    validate_mesh_blocks(entry.name, positions, normals, uvs, color_indices, groups, total_triangles)
    return Mesh(entry.name, "tire", positions, normals, uvs, colors, color_indices, groups, pivot=pivot)


def validate_mesh_blocks(
    name: str,
    positions: Sequence[Tuple[float, float, float]],
    normals: Sequence[Tuple[float, float, float]],
    uvs: Sequence[Tuple[float, float]],
    color_indices: Sequence[int],
    groups: Sequence[MaterialGroup],
    declared_total_triangles: int,
) -> None:
    if not positions:
        raise ValueError("mesh has no positions")
    if normals and len(normals) != len(positions):
        raise ValueError(f"normal count {len(normals)} does not match vertex count {len(positions)}")
    if uvs and len(uvs) != len(positions):
        raise ValueError(f"UV count {len(uvs)} does not match vertex count {len(positions)}")
    if color_indices and len(color_indices) != len(positions):
        raise ValueError(f"colour index count {len(color_indices)} does not match vertex count {len(positions)}")

    max_index = max((idx for group in groups for tri in group.triangles for idx in tri), default=-1)
    if max_index >= len(positions):
        raise ValueError(f"face index {max_index} exceeds vertex count {len(positions)}")

    actual_triangles = sum(len(group.triangles) for group in groups)
    if declared_total_triangles != actual_triangles:
        # Keep this strict: for the tested files, it always matches. If this trips
        # on a new archive, it signals a genuine variant worth inspecting.
        raise ValueError(
            f"declared triangle count {declared_total_triangles} != actual {actual_triangles}"
        )


def is_mesh_candidate(entry: Entry) -> bool:
    """Return True for named render mesh chunks, without hard-coding the car prefix."""
    n = entry.name
    if not re.search(r"_t\d+_", n):
        return False
    return any(
        token in n
        for token in (
            "_body",
            "_brakelamp",
            "_inner",
            "_lightF",
            "_lightR",
            "_shadow",
            "_tire_",
            "_window",
        )
    )


def parse_mesh(entry: Entry) -> Mesh:
    if "_tire_" in entry.name:
        return parse_mesh_tire(entry)
    return parse_mesh_normal(entry)


# -----------------------------------------------------------------------------
# Texture decoders
# -----------------------------------------------------------------------------

def rgb565_to_rgba(v: int) -> Tuple[int, int, int, int]:
    r = ((v >> 11) & 0x1F) * 255 // 31
    g = ((v >> 5) & 0x3F) * 255 // 63
    b = (v & 0x1F) * 255 // 31
    return r, g, b, 255


def decode_fmt00_paletted4(entry: Entry) -> Optional[Image.Image]:
    """Decode fmt 0x00 body/interior paint atlases.

    These chunks were misidentified in v1-v3 as RGB565 because their total data
    length also looked like a 128x128/64x64 16bpp image. The header tells the
    real story:

      +0x05 u16be palette_count, usually 0x0010
      +0x07 u16be width, usually 256 for body, 128 for inner
      +0x09 u16be height
      +0x0b palette_count * RGB888 entries
      trailing data: width * height / 2 bytes, two 4-bit palette indices/byte

    The archive/chunk fields are big-endian, and the best visual match is
    high-nibble first.
    """
    b = entry.data
    if len(b) < 0x3C or b[4] != 0x00:
        return None

    palette_count = u16be(b, 5)
    w, h = u16be(b, 7), u16be(b, 9)
    if not (1 <= palette_count <= 16 and 0 < w <= 2048 and 0 < h <= 2048):
        return None

    packed_len = (w * h + 1) // 2
    raw_start = len(b) - packed_len

    # Observed body/inner textures have a 0x3c-byte header. Computing raw_start
    # from the declared dimensions avoids hard-coding only 256x256/128x128.
    if raw_start < 0x0B + palette_count * 3:
        return None
    if raw_start > len(b):
        return None

    raw = b[raw_start:]
    if len(raw) != packed_len:
        return None

    palette: List[Tuple[int, int, int, int]] = []
    pal_start = 0x0B
    for i in range(palette_count):
        off = pal_start + i * 3
        if off + 3 > raw_start:
            return None
        palette.append((b[off], b[off + 1], b[off + 2], 255))
    while len(palette) < 16:
        palette.append((0, 0, 0, 255))

    pixels: List[int] = []
    for byte in raw:
        pixels.append((byte >> 4) & 0x0F)
        pixels.append(byte & 0x0F)

    img = Image.new("RGBA", (w, h))
    img.putdata([palette[p] for p in pixels[:w * h]])
    return img


def decode_rgb565_atlas(entry: Entry) -> Optional[Image.Image]:
    """Fallback only: unknown fmt 0x00 raw RGB565-like chunks.

    Kept as a last resort for future variants, but the known body*/inner* chunks
    in this iOS vehicle family are 4bpp paletted textures, not RGB565.
    """
    b = entry.data
    if len(b) < 0x3C or b[4] != 0x00:
        return None

    raw = b[0x3C:]
    if len(raw) == 128 * 128 * 2:
        w, h = 128, 128
    elif len(raw) == 64 * 64 * 2:
        w, h = 64, 64
    else:
        return None

    pixels = [rgb565_to_rgba((raw[i] << 8) | raw[i + 1]) for i in range(0, len(raw), 2)]
    img = Image.new("RGBA", (w, h))
    img.putdata(pixels)
    return img


def palette_entry_rgba(buf: bytes, off: int, order: str = "RGBA") -> Tuple[int, int, int, int]:
    q = buf[off:off + 4]
    if len(q) < 4:
        return 0, 0, 0, 255
    d = dict(zip(order, q))
    a = d.get("A", 255)
    # Many preview palettes use zero alpha for game-specific masking. Keep fully
    # transparent black as transparent, but make non-black zero-alpha entries visible.
    if a == 0 and (d.get("R", 0), d.get("G", 0), d.get("B", 0)) != (0, 0, 0):
        a = 255
    return d.get("R", 0), d.get("G", 0), d.get("B", 0), a


def decode_indexed8_rgba_palette(entry: Entry) -> Optional[Image.Image]:
    b = entry.data
    if len(b) < 16 or b[4] != 0x09:
        return None
    palette_count = u16be(b, 5)
    w, h = u16be(b, 7), u16be(b, 9)
    if not (0 < w <= 1024 and 0 < h <= 1024):
        return None

    pixel_count = w * h
    if len(b) < pixel_count + 0x0B:
        return None
    pixel_data = b[-pixel_count:]

    pal_start = 0x0B
    # In these chunks, palette_count is often 0xfa/0x100-ish, with palette at +0x0b.
    palette_len = min(256, max(1, palette_count + 1))
    if pal_start + palette_len * 4 > len(b) - pixel_count:
        palette_len = max(0, (len(b) - pixel_count - pal_start) // 4)
    if palette_len <= 0:
        return None

    palette = [palette_entry_rgba(b, pal_start + i * 4, "RGBA") for i in range(palette_len)]
    while len(palette) < 256:
        palette.append((0, 0, 0, 255))

    img = Image.new("RGBA", (w, h))
    img.putdata([palette[p] for p in pixel_data])
    return img


def decode_indexed4_rgba_palette(entry: Entry) -> Optional[Image.Image]:
    b = entry.data
    if len(b) < 32 or b[4] != 0x01:
        return None
    palette_count = u16be(b, 5)
    w, h = u16be(b, 7), u16be(b, 9)
    if palette_count <= 0 or not (0 < w <= 1024 and 0 < h <= 1024):
        return None

    packed_len = (w * h + 1) // 2
    if len(b) < packed_len + 0x0C:
        return None
    pixel_data = b[-packed_len:]

    pal_start = 0x0C
    palette = [palette_entry_rgba(b, pal_start + i * 4, "RGBA") for i in range(16)]
    pixels: List[int] = []
    for byte in pixel_data:
        pixels.append((byte >> 4) & 0x0F)
        pixels.append(byte & 0x0F)

    img = Image.new("RGBA", (w, h))
    img.putdata([palette[p] for p in pixels[:w * h]])
    return img


def decode_fmt0_blank(entry: Entry) -> Optional[Image.Image]:
    """Tiny all-zero placeholder texture chunks used by early tire/shadow LODs."""
    b = entry.data
    if len(b) < 11 or b[4] != 0x00:
        return None
    w, h = u16be(b, 7), u16be(b, 9)
    if not (0 < w <= 1024 and 0 < h <= 1024):
        return None

    # Only accept short chunks that are clearly not RGB565 atlases.
    raw_after_header = len(b) - 0x3C
    if raw_after_header in (64 * 64 * 2, 128 * 128 * 2):
        return None
    if len(b) > 1024:
        return None

    return Image.new("RGBA", (w, h), (0, 0, 0, 255))


def decode_fmt11_rgba8888(entry: Entry) -> Optional[Image.Image]:
    """Best-effort decoder for fmt 0x11 chunks: 64x64 raw RGBA/BGRA-like blocks."""
    b = entry.data
    if len(b) < 0x0C or b[4] != 0x11:
        return None
    w, h = u16be(b, 7), u16be(b, 9)
    if not (0 < w <= 1024 and 0 < h <= 1024):
        return None
    pixel_count = w * h
    raw_len = pixel_count * 4
    if len(b) < raw_len:
        return None

    # Observed len=0x400c for 64x64. Raw data starts at +0x0c. Force alpha visible
    # because many chunks use alpha/mask semantics not useful for preview/import.
    raw = b[-raw_len:]
    pixels = []
    for i in range(0, len(raw), 4):
        r, g, b0, a = raw[i], raw[i + 1], raw[i + 2], raw[i + 3]
        if a == 0 and (r, g, b0) != (0, 0, 0):
            a = 255
        pixels.append((r, g, b0, a))
    img = Image.new("RGBA", (w, h))
    img.putdata(pixels)
    return img


def decode_fmt08_indexed8_rgb_palette(entry: Entry) -> Optional[Image.Image]:
    """Best-effort decoder for fmt 0x08 chunks: small RGB palette + 8bpp pixels."""
    b = entry.data
    if len(b) < 0x20 or b[4] != 0x08:
        return None
    palette_count = u16be(b, 5)
    w, h = u16be(b, 7), u16be(b, 9)
    if not (0 < w <= 1024 and 0 < h <= 1024 and 0 < palette_count <= 256):
        return None

    pixel_count = w * h
    if len(b) < pixel_count:
        return None
    pixel_data = b[-pixel_count:]

    # Observed: total 16447 for 128x128 => 63-byte header/palette area.
    # 0x0c + 17*3 == 63, matching palette_count=0x11.
    pal_start = 0x0C
    palette: List[Tuple[int, int, int, int]] = []
    for i in range(palette_count):
        off = pal_start + i * 3
        if off + 3 > len(b) - pixel_count:
            break
        palette.append((b[off], b[off + 1], b[off + 2], 255))
    if not palette:
        return None
    while len(palette) < 256:
        palette.append((0, 0, 0, 255))

    img = Image.new("RGBA", (w, h))
    img.putdata([palette[p] for p in pixel_data])
    return img


def decode_texture(entry: Entry) -> Optional[Image.Image]:
    # Order matters: fmt0 blank must not consume full RGB565 atlases.
    for decoder in (
        decode_indexed8_rgba_palette,
        decode_indexed4_rgba_palette,
        decode_fmt11_rgba8888,
        decode_fmt08_indexed8_rgb_palette,
        decode_fmt00_paletted4,
        decode_rgb565_atlas,
        decode_fmt0_blank,
    ):
        img = decoder(entry)
        if img is not None:
            return img
    return None


# -----------------------------------------------------------------------------
# OBJ/MTL writers
# -----------------------------------------------------------------------------

def texture_rel_path(from_dir: Path, texture_path: Path) -> str:
    # MTL paths should be portable and relative to the .mtl file location.
    return os.path.relpath(texture_path, start=from_dir).replace(os.sep, "/")


def write_mtl(material_names: Iterable[str], mtl_path: Path, texture_files: Dict[str, Path], rel_base: Path) -> None:
    seen = set()
    with mtl_path.open("w", encoding="utf-8", newline="\n") as f:
        for raw_name in sorted(name for name in material_names if name):
            if raw_name in seen:
                continue
            seen.add(raw_name)
            mat_name = safe_filename(raw_name)
            f.write(f"newmtl {mat_name}\n")
            f.write("Ka 1.000000 1.000000 1.000000\n")
            f.write("Kd 1.000000 1.000000 1.000000\n")
            f.write("Ks 0.000000 0.000000 0.000000\n")
            f.write("d 1.000000\n")
            tex = texture_files.get(raw_name)
            if tex is not None:
                rel = texture_rel_path(rel_base, tex)
                f.write(f"map_Kd {rel}\n")
            f.write("\n")


def write_obj(meshes: Sequence[Mesh], obj_path: Path, mtl_name: str, scale: float = 1.0) -> None:
    with obj_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(f"mtllib {mtl_name}\n")
        v_base = 1
        vt_base = 1
        vn_base = 1

        for mesh in meshes:
            f.write(f"\no {safe_filename(mesh.name)}\n")

            for i, (x, y, z) in enumerate(mesh.positions):
                # Common OBJ vertex-colour extension: v x y z r g b.
                if i < len(mesh.color_indices) and mesh.colors_rgba:
                    ci = mesh.color_indices[i]
                    if 0 <= ci < len(mesh.colors_rgba):
                        r, g, b, _a = mesh.colors_rgba[ci]
                        f.write(
                            f"v {x * scale:.8f} {y * scale:.8f} {z * scale:.8f} "
                            f"{r / 255.0:.6f} {g / 255.0:.6f} {b / 255.0:.6f}\n"
                        )
                        continue
                f.write(f"v {x * scale:.8f} {y * scale:.8f} {z * scale:.8f}\n")

            for u, v in mesh.uvs:
                # OBJ convention has VT v=0 at bottom. Source UVs are texture-space style.
                f.write(f"vt {u:.8f} {1.0 - v:.8f}\n")

            for nx, ny, nz in mesh.normals:
                f.write(f"vn {nx:.8f} {ny:.8f} {nz:.8f}\n")

            for group in mesh.groups:
                mat = safe_filename(group.texture_name or "default")
                f.write(f"usemtl {mat}\n")
                for a, b, c in group.triangles:
                    ia, ib, ic = a + v_base, b + v_base, c + v_base
                    has_uv = a < len(mesh.uvs) and b < len(mesh.uvs) and c < len(mesh.uvs)
                    has_n = a < len(mesh.normals) and b < len(mesh.normals) and c < len(mesh.normals)

                    if has_uv and has_n:
                        ta, tb, tc = a + vt_base, b + vt_base, c + vt_base
                        na, nb, nc = a + vn_base, b + vn_base, c + vn_base
                        f.write(f"f {ia}/{ta}/{na} {ib}/{tb}/{nb} {ic}/{tc}/{nc}\n")
                    elif has_uv:
                        ta, tb, tc = a + vt_base, b + vt_base, c + vt_base
                        f.write(f"f {ia}/{ta} {ib}/{tb} {ic}/{tc}\n")
                    elif has_n:
                        na, nb, nc = a + vn_base, b + vn_base, c + vn_base
                        f.write(f"f {ia}//{na} {ib}//{nb} {ic}//{nc}\n")
                    else:
                        f.write(f"f {ia} {ib} {ic}\n")

            v_base += len(mesh.positions)
            vt_base += len(mesh.uvs)
            vn_base += len(mesh.normals)


# -----------------------------------------------------------------------------
# Export pipeline
# -----------------------------------------------------------------------------

def export_dat(dat_path: Path, out_dir: Path, scale: float, overwrite: bool = False) -> Dict[str, object]:
    if overwrite and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw, entries, payload_base, table_size = read_dat(dat_path)

    chunk_dir = out_dir / "chunks"
    texture_dir = out_dir / "textures"
    mesh_dir = out_dir / "meshes"
    chunk_dir.mkdir(exist_ok=True)
    texture_dir.mkdir(exist_ok=True)
    mesh_dir.mkdir(exist_ok=True)

    for e in entries:
        (chunk_dir / f"{e.index:02d}_{safe_filename(e.name)}.bin").write_bytes(e.data)

    texture_files: Dict[str, Path] = {}
    texture_rows: List[Dict[str, object]] = []
    for e in entries:
        img = decode_texture(e)
        if img is None:
            continue
        out_png = texture_dir / f"{safe_filename(e.name)}.png"
        img.save(out_png)
        # Later duplicate names can be paint variants; keep first map target so material
        # references are deterministic, but still save duplicate preview with index.
        if e.name not in texture_files:
            texture_files[e.name] = out_png
        else:
            duplicate_png = texture_dir / f"{e.index:02d}_{safe_filename(e.name)}.png"
            img.save(duplicate_png)
            out_png = duplicate_png
        texture_rows.append(
            {
                "index": e.index,
                "name": e.name,
                "width": img.width,
                "height": img.height,
                "format_byte": f"0x{e.format_byte:02x}" if e.format_byte is not None else "",
                "file": out_png.relative_to(out_dir).as_posix(),
            }
        )

    meshes: List[Mesh] = []
    errors: Dict[str, str] = {}
    for e in entries:
        if not is_mesh_candidate(e):
            continue
        try:
            meshes.append(parse_mesh(e))
        except Exception as exc:
            errors[e.name] = str(exc)

    material_names = {g.texture_name for mesh in meshes for g in mesh.groups if g.texture_name}

    stem = safe_filename(dat_path.stem)
    combined_obj = out_dir / f"{stem}_combined.obj"
    combined_mtl = out_dir / f"{stem}_combined.mtl"
    write_mtl(material_names, combined_mtl, texture_files, out_dir)
    write_obj(meshes, combined_obj, combined_mtl.name, scale=scale)

    for mesh in meshes:
        mesh_obj = mesh_dir / f"{safe_filename(mesh.name)}.obj"
        mesh_mtl = mesh_dir / f"{safe_filename(mesh.name)}.mtl"
        mesh_materials = {g.texture_name for g in mesh.groups if g.texture_name}
        write_mtl(mesh_materials, mesh_mtl, texture_files, mesh_dir)
        write_obj([mesh], mesh_obj, mesh_mtl.name, scale=scale)

    manifest_path = out_dir / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "index",
            "name",
            "type_id",
            "rel_offset_hex",
            "chunk_size",
            "payload_size",
            "chunk_flag",
            "format_byte",
            "decoded_as",
            "vertices",
            "normals",
            "uvs",
            "triangles",
            "materials",
            "error",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        mesh_by_name = {mesh.name: mesh for mesh in meshes}
        texture_names = {row["name"] for row in texture_rows}
        for e in entries:
            mesh = mesh_by_name.get(e.name)
            decoded: List[str] = []
            if e.name in texture_names:
                decoded.append("texture")
            if mesh is not None:
                decoded.append(f"mesh:{mesh.variant}")
            writer.writerow(
                {
                    "index": e.index,
                    "name": e.name,
                    "type_id": e.type_id,
                    "rel_offset_hex": f"0x{e.rel_offset:06x}",
                    "chunk_size": len(e.data),
                    "payload_size": e.payload_size,
                    "chunk_flag": e.chunk_flag,
                    "format_byte": f"0x{e.format_byte:02x}" if e.format_byte is not None else "",
                    "decoded_as": ";".join(decoded),
                    "vertices": len(mesh.positions) if mesh else "",
                    "normals": len(mesh.normals) if mesh else "",
                    "uvs": len(mesh.uvs) if mesh else "",
                    "triangles": mesh.triangle_count if mesh else "",
                    "materials": ",".join(g.texture_name for g in mesh.groups) if mesh else "",
                    "error": errors.get(e.name, ""),
                }
            )

    texture_manifest = out_dir / "textures.csv"
    with texture_manifest.open("w", encoding="utf-8", newline="") as f:
        fieldnames = ["index", "name", "width", "height", "format_byte", "file"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in texture_rows:
            writer.writerow(row)

    summary_path = out_dir / "summary.txt"
    with summary_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(f"Input: {dat_path.name}\n")
        f.write(f"Input size: {len(raw)} bytes\n")
        f.write(f"Table size field: 0x{table_size:x}\n")
        f.write(f"Payload base: 0x{payload_base:x}\n")
        f.write(f"Entries: {len(entries)}\n")
        f.write(f"Decoded textures: {len(texture_rows)}\n")
        f.write(f"Decoded mesh chunks: {len(meshes)}\n")
        f.write(f"Combined OBJ: {combined_obj.name}\n")
        f.write("\nMeshes:\n")
        for mesh in meshes:
            materials = ",".join(g.texture_name for g in mesh.groups if g.texture_name)
            f.write(
                f"  {mesh.name:22s} {mesh.variant:6s} "
                f"verts={len(mesh.positions):4d} uvs={len(mesh.uvs):4d} "
                f"normals={len(mesh.normals):4d} tris={mesh.triangle_count:4d} "
                f"mats={materials}\n"
            )
        if errors:
            f.write("\nMesh parse errors:\n")
            for name, err in errors.items():
                f.write(f"  {name}: {err}\n")

    return {
        "input": dat_path.name,
        "out_dir": str(out_dir),
        "entries": len(entries),
        "textures": len(texture_rows),
        "meshes": len(meshes),
        "mesh_errors": len(errors),
        "vertices": sum(len(mesh.positions) for mesh in meshes),
        "triangles": sum(mesh.triangle_count for mesh in meshes),
    }


def write_batch_summary(rows: Sequence[Dict[str, object]], out_root: Path) -> None:
    summary_csv = out_root / "batch_summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = ["input", "entries", "textures", "meshes", "mesh_errors", "vertices", "triangles", "out_dir"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})

    summary_txt = out_root / "batch_summary.txt"
    with summary_txt.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(
                f"{row['input']}: entries={row['entries']} textures={row['textures']} "
                f"meshes={row['meshes']} errors={row['mesh_errors']} "
                f"vertices={row['vertices']} triangles={row['triangles']}\n"
            )


def make_zip(source_dir: Path, zip_path: Optional[Path] = None) -> Path:
    if zip_path is None:
        zip_path = source_dir.with_suffix(".zip")
    if zip_path.exists():
        zip_path.unlink()
    shutil.make_archive(str(zip_path.with_suffix("")), "zip", source_dir)
    return zip_path


def expand_input_paths(patterns: Sequence[Path]) -> List[Path]:
    """Expand CLI path/glob arguments in a shell-independent way.

    PowerShell/CMD often pass wildcards to Python literally, while Bash/zsh
    usually expand them before Python starts. This helper accepts both cases:
    already-expanded paths are preserved, and wildcard patterns are expanded
    using Python's glob module. Duplicate paths are removed while preserving
    order.
    """
    expanded: List[Path] = []
    seen = set()

    for path in patterns:
        raw = str(path)
        has_glob = any(ch in raw for ch in "*?[")

        matches: List[str]
        if has_glob:
            matches = sorted(glob.glob(raw))
            # pathlib on Windows may normalize separators; retry with os.fspath
            # exactly as supplied if the first pass returns nothing.
            if not matches:
                matches = sorted(glob.glob(os.fspath(path)))
            if not matches:
                # Preserve the original literal so the missing-file message is useful.
                matches = [raw]
        else:
            matches = [raw]

        for match in matches:
            candidate = Path(match)
            key = str(candidate.resolve()) if candidate.exists() else str(candidate)
            if key in seen:
                continue
            seen.add(key)
            expanded.append(candidate)

    return expanded


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Extract geometry/textures from CarX-style iOS vehicle DAT archives.")
    parser.add_argument("dat", nargs="+", type=Path, help="input .dat file(s)")
    parser.add_argument("-o", "--out", type=Path, default=None, help="output directory or batch output root")
    parser.add_argument("--scale", type=float, default=1.0, help="OBJ coordinate scale, e.g. 0.001 for Blender-friendly size")
    parser.add_argument("--overwrite", action="store_true", help="delete existing output directory before writing")
    parser.add_argument("--zip", action="store_true", help="also create a .zip package of the output")
    args = parser.parse_args(argv)

    dat_paths = expand_input_paths(args.dat)
    missing = [str(path) for path in dat_paths if not path.exists()]
    if missing:
        raise SystemExit("Missing input file(s): " + ", ".join(missing))

    dat_paths = [path for path in dat_paths if path.is_file()]
    if not dat_paths:
        raise SystemExit("No input .dat files found.")

    if len(dat_paths) == 1:
        dat_path = dat_paths[0]
        out_dir = args.out or dat_path.with_suffix("")
        row = export_dat(dat_path, out_dir, args.scale, overwrite=args.overwrite)
        print(
            f"{row['input']}: exported {row['meshes']} meshes, {row['textures']} textures, "
            f"{row['vertices']} vertices, {row['triangles']} triangles -> {out_dir}"
        )
        if args.zip:
            zip_path = make_zip(out_dir)
            print(f"Created {zip_path}")
        return 0

    out_root = args.out or Path("carx_export_batch")
    if args.overwrite and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    for dat_path in dat_paths:
        out_dir = out_root / safe_filename(dat_path.stem)
        row = export_dat(dat_path, out_dir, args.scale, overwrite=args.overwrite)
        rows.append(row)
        print(
            f"{row['input']}: exported {row['meshes']} meshes, {row['textures']} textures, "
            f"{row['vertices']} vertices, {row['triangles']} triangles -> {out_dir}"
        )

    write_batch_summary(rows, out_root)
    if args.zip:
        zip_path = make_zip(out_root)
        print(f"Created {zip_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
