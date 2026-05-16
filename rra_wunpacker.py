#!/usr/bin/env python3
"""
Ridge Racer Accelerated / Ridge Racer Accelerated HD (iOS 4.2)
World Unpacker (.DAT)
script by Chassey Blue 
chasseyblue.com

Observed track model layout:
  DAT table:
    u32be table_size
    u16be entry_count
    entry_count * rows:
      u8    type_id
      char[20] name
      u32be payload_relative_offset
    u8 zero separator
    chunks...

  Each chunk:
    u24be payload_size
    u8    flag
    payload[payload_size]

  Mdl entry 000 payload:
    u24be unknown/zero
    u16be vertex_count
    vertex_count * vec3f32be positions
    u16be color_palette_count
    color_palette_count * RGBA8888 colors
    u16be color_index_count
    color_index_count * u16be color_palette_indices
    u16be unknown/zero
    u16be uv_count
    uv_count * vec2f32be UVs
    trailing unknown block, not required for basic OBJ export

  Mdl entries 001-068 payload:
    bytes[0x00..0x0b] unknown/zero
    u24be total_triangle_count at +0x0c
    u8    unknown/zero at +0x0f
    u8    material_group_count at +0x10
    for each material group, from +0x11:
      u24be unknown/zero
      char[20] texture_1
      char[20] texture_2_or_null
      u16be triangle_count
      triangle_count * 3 * u16be vertex_indices
    u8 zero terminator

Textures:
  fmt 0x00: 4bpp indexed, RGB888 palette
  fmt 0x01: 4bpp indexed, RGBA8888 palette
  common header in full chunk:
    +0x04 u8    fmt
    +0x05 u16be palette_count
    +0x07 u16be width
    +0x09 u16be height
    +0x0b palette data
    raw pixels are the final width*height/2 bytes, high nibble first
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import struct
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None  # type: ignore


@dataclass
class Entry:
    index: int
    type_id: int
    name: str
    rel_offset: int
    abs_offset: int
    size: int
    flag: int
    chunk: bytes       # includes 4-byte chunk header
    payload: bytes     # excludes 4-byte chunk header


@dataclass
class MaterialGroup:
    entry_index: int
    entry_name: str
    group_index: int
    texture_1: str
    texture_2: str
    triangle_count: int
    indices: List[int]


def u16be(b: bytes, off: int) -> int:
    return int.from_bytes(b[off:off + 2], "big")


def u24be(b: bytes, off: int) -> int:
    return int.from_bytes(b[off:off + 3], "big")


def u32be(b: bytes, off: int) -> int:
    return int.from_bytes(b[off:off + 4], "big")


def f32be(b: bytes, off: int) -> float:
    return struct.unpack(">f", b[off:off + 4])[0]


def clean_name(raw: bytes) -> str:
    return raw.decode("ascii", "replace").rstrip(" \x00")


def safe_name(name: str) -> str:
    out = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._")
    return out or "unnamed"


def parse_dat(path: Path) -> Tuple[bytes, List[Entry], int]:
    data = path.read_bytes()
    if len(data) < 8:
        raise ValueError(f"{path.name}: file too small")

    table_size = u32be(data, 0)
    entry_count = u16be(data, 4)
    expected_table_size = 2 + entry_count * 25
    if table_size != expected_table_size:
        raise ValueError(
            f"{path.name}: unexpected table size 0x{table_size:x}; "
            f"expected 0x{expected_table_size:x} for {entry_count} entries"
        )

    table_pos = 6
    payload_base = 4 + table_size + 1
    if payload_base > len(data):
        raise ValueError(f"{path.name}: payload base past EOF")

    entries: List[Entry] = []
    for i in range(entry_count):
        row = table_pos + i * 25
        type_id = data[row]
        name = clean_name(data[row + 1:row + 21])
        rel = u32be(data, row + 21)
        abs_off = payload_base + rel
        if abs_off + 4 > len(data):
            raise ValueError(f"{path.name}: entry {i} {name} chunk header past EOF")
        size = u24be(data, abs_off)
        flag = data[abs_off + 3]
        end = abs_off + 4 + size
        if end > len(data):
            # Some observed final chunks are one byte shorter than the 24-bit size
            # declares. Keep the available bytes; the main mesh/texture chunks are
            # still length-consistent.
            end = len(data)
        chunk = data[abs_off:end]
        entries.append(Entry(i, type_id, name, rel, abs_off, size, flag, chunk, chunk[4:]))

    return data, entries, payload_base


def parse_global_model_payload(payload: bytes) -> Tuple[
    List[Tuple[float, float, float]],
    List[Tuple[int, int, int, int]],
    List[int],
    List[Tuple[float, float]],
    bytes,
]:
    if len(payload) < 5:
        raise ValueError("entry 000 payload is too small")

    # bytes +0x00..+0x02 are zero/unknown, +0x03..+0x04 is the vertex count.
    vertex_count = u16be(payload, 3)
    off = 5

    need = off + vertex_count * 12
    if need > len(payload):
        raise ValueError("position block overruns entry 000 payload")

    positions: List[Tuple[float, float, float]] = []
    for _ in range(vertex_count):
        x = f32be(payload, off)
        y = f32be(payload, off + 4)
        z = f32be(payload, off + 8)
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            raise ValueError(f"non-finite position at payload +0x{off:x}")
        positions.append((x, y, z))
        off += 12

    color_count = u16be(payload, off)
    off += 2
    if off + color_count * 4 > len(payload):
        raise ValueError("color palette overruns entry 000 payload")

    colors: List[Tuple[int, int, int, int]] = []
    for _ in range(color_count):
        colors.append((payload[off], payload[off + 1], payload[off + 2], payload[off + 3]))
        off += 4

    color_index_count = u16be(payload, off)
    off += 2
    if off + color_index_count * 2 > len(payload):
        raise ValueError("color index block overruns entry 000 payload")
    color_indices = [u16be(payload, off + i * 2) for i in range(color_index_count)]
    off += color_index_count * 2

    if off + 4 > len(payload):
        raise ValueError("missing UV count block")
    _uv_unknown = u16be(payload, off)
    uv_count = u16be(payload, off + 2)
    off += 4

    if off + uv_count * 8 > len(payload):
        raise ValueError("UV block overruns entry 000 payload")
    uvs: List[Tuple[float, float]] = []
    for _ in range(uv_count):
        u = f32be(payload, off)
        v = f32be(payload, off + 4)
        if not (math.isfinite(u) and math.isfinite(v)):
            raise ValueError(f"non-finite UV at payload +0x{off:x}")
        uvs.append((u, v))
        off += 8

    return positions, colors, color_indices, uvs, payload[off:]


def parse_material_groups(entry: Entry) -> List[MaterialGroup]:
    b = entry.payload
    if len(b) < 0x12:
        raise ValueError(f"{entry.name}: material/index payload too small")

    total_triangles = u24be(b, 0x0C)
    group_count = b[0x10]
    off = 0x11
    groups: List[MaterialGroup] = []

    for group_index in range(group_count):
        if off + 45 > len(b):
            raise ValueError(f"{entry.name}: group {group_index} header overruns payload")
        texture_1 = clean_name(b[off + 3:off + 23])
        texture_2 = clean_name(b[off + 23:off + 43])
        tri_count = u16be(b, off + 43)
        ind_off = off + 45
        ind_len = tri_count * 3 * 2
        if ind_off + ind_len > len(b):
            raise ValueError(f"{entry.name}: group {group_index} index block overruns payload")
        indices = [u16be(b, ind_off + i * 2) for i in range(tri_count * 3)]
        groups.append(MaterialGroup(entry.index, entry.name, group_index, texture_1, texture_2, tri_count, indices))
        off = ind_off + ind_len

    if sum(g.triangle_count for g in groups) != total_triangles:
        raise ValueError(
            f"{entry.name}: total triangle mismatch; header={total_triangles}, "
            f"groups={sum(g.triangle_count for g in groups)}"
        )
    if off != len(b) - 1 or b[off] != 0:
        raise ValueError(f"{entry.name}: unexpected material/index terminator at +0x{off:x}")

    return groups


def decode_texture(entry: Entry) -> Optional["Image.Image"]:
    if Image is None:
        return None
    b = entry.chunk
    if len(b) < 0x20:
        return None

    fmt = b[4]
    palette_count = u16be(b, 5)
    width = u16be(b, 7)
    height = u16be(b, 9)
    if not (1 <= palette_count <= 256 and 1 <= width <= 2048 and 1 <= height <= 2048):
        return None

    packed_len = (width * height + 1) // 2
    raw_start = len(b) - packed_len
    if raw_start <= 0x0B:
        return None
    raw = b[raw_start:]

    palette: List[Tuple[int, int, int, int]] = []
    pal = 0x0B
    if fmt == 0x00:
        # RGB888 palette, high-nibble first 4bpp pixels.
        if pal + palette_count * 3 > raw_start:
            return None
        for i in range(palette_count):
            o = pal + i * 3
            palette.append((b[o], b[o + 1], b[o + 2], 255))
    elif fmt == 0x01:
        # RGBA8888 palette, high-nibble first 4bpp pixels.
        if pal + palette_count * 4 > raw_start:
            return None
        for i in range(palette_count):
            o = pal + i * 4
            palette.append((b[o], b[o + 1], b[o + 2], b[o + 3]))
    else:
        return None

    while len(palette) < 16:
        palette.append((0, 0, 0, 255))

    pixels: List[int] = []
    for byte in raw:
        pixels.append((byte >> 4) & 0x0F)
        pixels.append(byte & 0x0F)
    pixels = pixels[:width * height]
    if len(pixels) < width * height:
        return None

    img = Image.new("RGBA", (width, height))
    img.putdata([palette[p] if p < len(palette) else (255, 0, 255, 255) for p in pixels])
    return img


def write_obj(
    out_dir: Path,
    stem: str,
    positions: Sequence[Tuple[float, float, float]],
    colors: Sequence[Tuple[int, int, int, int]],
    color_indices: Sequence[int],
    uvs: Sequence[Tuple[float, float]],
    groups: Sequence[MaterialGroup],
    texture_pngs: Dict[str, Path],
    scale: float,
    flip_v: bool,
) -> Tuple[Path, Path]:
    obj_path = out_dir / f"{stem}_track.obj"
    mtl_path = out_dir / f"{stem}_track.mtl"
    tex_dir = out_dir / "textures"

    def mat_name(texture_1: str, texture_2: str) -> str:
        suffix = f"__{texture_2}" if texture_2 and texture_2.lower() != "null" else ""
        return safe_name(texture_1 + suffix)

    material_order: List[str] = []
    material_source: Dict[str, str] = {}
    for g in groups:
        m = mat_name(g.texture_1, g.texture_2)
        if m not in material_source:
            material_source[m] = g.texture_1
            material_order.append(m)

    with mtl_path.open("w", encoding="utf-8") as f:
        f.write("# generated by carx_track_dat_export_probe.py\n")
        for m in material_order:
            f.write(f"newmtl {m}\n")
            f.write("Ka 0.2 0.2 0.2\nKd 0.8 0.8 0.8\nKs 0 0 0\n")
            tex = material_source.get(m, "")
            png = texture_pngs.get(tex)
            if png is not None:
                rel = png.relative_to(out_dir).as_posix()
                f.write(f"map_Kd {rel}\n")
            f.write("\n")

    with obj_path.open("w", encoding="utf-8") as f:
        f.write("# generated by carx_track_dat_export_probe.py\n")
        f.write(f"# vertices: {len(positions)}\n")
        f.write(f"# uvs: {len(uvs)}\n")
        f.write(f"# triangles: {sum(g.triangle_count for g in groups)}\n")
        f.write(f"mtllib {mtl_path.name}\n")

        for i, (x, y, z) in enumerate(positions):
            # OBJ is exported as X/Z/Y so Blender opens it with the road lying mostly flat.
            if i < len(color_indices) and color_indices[i] < len(colors):
                r, g, b, _a = colors[color_indices[i]]
                f.write(f"v {x * scale:.9g} {z * scale:.9g} {y * scale:.9g} {r / 255:.6f} {g / 255:.6f} {b / 255:.6f}\n")
            else:
                f.write(f"v {x * scale:.9g} {z * scale:.9g} {y * scale:.9g}\n")

        for u, v in uvs:
            vv = 1.0 - v if flip_v else v
            f.write(f"vt {u:.8f} {vv:.8f}\n")

        current_object = None
        current_material = None
        for g in groups:
            if g.entry_name != current_object:
                f.write(f"\no {safe_name(g.entry_name)}\n")
                current_object = g.entry_name
                current_material = None
            m = mat_name(g.texture_1, g.texture_2)
            if m != current_material:
                f.write(f"usemtl {m}\n")
                current_material = m
            inds = g.indices
            for i in range(0, len(inds), 3):
                a, b, c = inds[i:i + 3]
                if a >= len(positions) or b >= len(positions) or c >= len(positions):
                    continue
                # v/vt indices align in this format.
                f.write(f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}\n")

    return obj_path, mtl_path


def export_track(mdl_path: Path, tex_path: Optional[Path], out_dir: Path, scale: float, flip_v: bool, make_zip: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_dir = out_dir / "textures"
    tex_dir.mkdir(exist_ok=True)

    _, mdl_entries, _ = parse_dat(mdl_path)
    if len(mdl_entries) < 2:
        raise ValueError("MDL archive has too few entries")

    positions, colors, color_indices, uvs, trailing = parse_global_model_payload(mdl_entries[0].payload)

    groups: List[MaterialGroup] = []
    for entry in mdl_entries[1:69]:
        groups.extend(parse_material_groups(entry))

    max_index = max(max(g.indices) for g in groups if g.indices)
    if max_index >= len(positions):
        raise ValueError(f"index max {max_index} exceeds position count {len(positions)}")

    texture_pngs: Dict[str, Path] = {}
    texture_rows: List[Tuple[int, str, int, int, str]] = []
    if tex_path is not None and tex_path.exists():
        _, tex_entries, _ = parse_dat(tex_path)
        for entry in tex_entries:
            img = decode_texture(entry)
            if img is None:
                texture_rows.append((entry.index, entry.name, 0, 0, "not decoded"))
                continue
            png_path = tex_dir / f"{safe_name(entry.name)}.png"
            img.save(png_path)
            texture_pngs[entry.name] = png_path
            texture_rows.append((entry.index, entry.name, img.width, img.height, "decoded"))

    stem = mdl_path.stem.replace("Mdl", "") or mdl_path.stem
    obj_path, mtl_path = write_obj(out_dir, stem, positions, colors, color_indices, uvs, groups, texture_pngs, scale, flip_v)

    with (out_dir / "model_groups.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["entry_index", "entry_name", "group_index", "texture_1", "texture_2", "triangles", "min_index", "max_index"])
        for g in groups:
            w.writerow([
                g.entry_index,
                g.entry_name,
                g.group_index,
                g.texture_1,
                g.texture_2,
                g.triangle_count,
                min(g.indices) if g.indices else "",
                max(g.indices) if g.indices else "",
            ])

    if texture_rows:
        with (out_dir / "textures.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["entry_index", "name", "width", "height", "status"])
            w.writerows(texture_rows)

    mins = [min(p[i] for p in positions) for i in range(3)]
    maxs = [max(p[i] for p in positions) for i in range(3)]
    with (out_dir / "summary.txt").open("w", encoding="utf-8") as f:
        f.write(f"Source MDL: {mdl_path.name}\n")
        f.write(f"Source TEX: {tex_path.name if tex_path else 'none'}\n")
        f.write(f"MDL entries: {len(mdl_entries)}\n")
        f.write(f"Vertices: {len(positions)}\n")
        f.write(f"UVs: {len(uvs)}\n")
        f.write(f"Color palette entries: {len(colors)}\n")
        f.write(f"Color indices: {len(color_indices)}\n")
        f.write(f"Material/index groups: {len(groups)}\n")
        f.write(f"Triangles: {sum(g.triangle_count for g in groups)}\n")
        f.write(f"Max vertex index used: {max_index}\n")
        f.write(f"Raw bbox X/Y/Z: {mins} -> {maxs}\n")
        f.write(f"Trailing unknown bytes after UV block in entry 000: {len(trailing)}\n")
        f.write(f"OBJ scale: {scale}\n")
        f.write(f"OBJ files: {obj_path.name}, {mtl_path.name}\n")
        f.write("Note: SEA/SKY chunks are left as undecoded extras in this probe.\n")

    if make_zip:
        zip_path = out_dir.with_suffix(".zip")
        if zip_path.exists():
            zip_path.unlink()
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for p in out_dir.rglob("*"):
                z.write(p, p.relative_to(out_dir.parent))
        print(f"Wrote {zip_path}")

    print(f"Wrote {obj_path}")
    print(f"Vertices={len(positions)} UVs={len(uvs)} triangles={sum(g.triangle_count for g in groups)} textures={len(texture_pngs)}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Export CSTheExtremeOval-style CarX iOS track DAT geometry probe")
    ap.add_argument("mdl", type=Path, help="Track model DAT, e.g. CSTheExtremeOvalMdl.dat")
    ap.add_argument("--tex", type=Path, default=None, help="Optional track texture DAT, e.g. CSTheExtremeOvalTex.dat")
    ap.add_argument("-o", "--out", type=Path, default=Path("track_export"), help="Output directory")
    ap.add_argument("--scale", type=float, default=0.001, help="Scale applied to OBJ positions")
    ap.add_argument("--no-flip-v", action="store_true", help="Do not flip V when writing OBJ vt records")
    ap.add_argument("--zip", action="store_true", help="Also zip the output directory")
    args = ap.parse_args(argv)

    export_track(args.mdl, args.tex, args.out, args.scale, not args.no_flip_v, args.zip)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
