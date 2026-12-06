#!/usr/bin/env python3
"""Build the Track 11 OpenProblems Spatial Hackathon pitch slide (.pptx, .pdf, .svg, .png).

Outputs in docs/pitch_slide/:
  - schematic_strip.svg / schematic_strip.png (4-step Spatial Context Transfer visual strip)
  - task11_spatial_perturbation_pitch.svg     (16:9 vector slide, 1280 x 720 viewBox)
  - task11_spatial_perturbation_pitch.pdf     (16:9 vector PDF via rsvg-convert)
  - task11_spatial_perturbation_pitch.png     (high-DPI raster preview via pdftoppm)
  - task11_spatial_perturbation_pitch.pptx    (16:9 native editable PowerPoint, 13.333 x 7.5 in)
"""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from scipy.spatial import Delaunay, Voronoi
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

OUT_DIR = Path(__file__).resolve().parent
STRIP_SVG = OUT_DIR / "schematic_strip.svg"
STRIP_PNG = OUT_DIR / "schematic_strip.png"
SLIDE_SVG = OUT_DIR / "task11_spatial_perturbation_pitch.svg"
SLIDE_PDF = OUT_DIR / "task11_spatial_perturbation_pitch.pdf"
SLIDE_PNG = OUT_DIR / "task11_spatial_perturbation_pitch.png"
SLIDE_PPTX = OUT_DIR / "task11_spatial_perturbation_pitch.pptx"

# Shared editorial palette (matching SCOPE paper figures)
PALETTE = {
    "canvas": "#FFFFFF",
    "surface": "#F8FAFC",
    "surface_alt": "#F1F5F9",
    "ink": "#0F172A",
    "ink_body": "#1E293B",
    "ink_muted": "#475569",
    "ink_light": "#64748B",
    "border": "#CBD5E1",
    "border_soft": "#E2E8F0",
    "tissue_bg": "#FCFDFE",
    "tissue_border": "#64748B",
    # Domain & focal colors
    "cstar": "#1A887A",        # Focal cell type c* (rich teal)
    "cstar_soft": "#E6F5F2",
    "cstar_border": "#88CFC4",
    "src": "#2B6CB0",          # Source domain d_src (cerulean blue)
    "src_soft": "#EBF4FF",
    "src_border": "#90CDF4",
    "tgt": "#C86428",          # Target domain d_tgt (burnt orange)
    "tgt_soft": "#FFF5EE",
    "tgt_border": "#F6AD7B",
    "pert": "#BE3A4A",         # Pruned c* neighbor accent
    "amber_bg": "#FEF3C7",
    "amber_border": "#F59E0B",
    "amber_ink": "#92400E",
    # Muted background cell types
    "other_a": "#B7C5D3",
    "other_b": "#DDD0BC",
    "other_c": "#D5BEB7",
    # Model box & graph
    "model_bg": "#EEF2F7",
    "model_stroke": "#475569",
    "edge": "#A5B2C0",
}


def rgb(hex_str: str) -> RGBColor:
    h = hex_str.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


@dataclass(frozen=True)
class Cell:
    idx: int
    x: float
    y: float
    kind: str     # "cstar", "a", "b", "c"
    context: str  # "src", "tgt", "mid"


def generate_jittered_hex_points(
    width: float,
    height: float,
    margin: float,
    spacing: float,
    jitter: float,
    seed: int,
) -> list[tuple[float, float]]:
    rng = np.random.default_rng(seed)
    dx = spacing
    dy = spacing * math.sqrt(3) / 2.0
    pts: list[tuple[float, float]] = []
    row = 0
    y = margin
    while y <= height - margin:
        x_offset = (dx / 2.0) if (row % 2 == 1) else 0.0
        x = margin + x_offset
        while x <= width - margin:
            jx = float(rng.uniform(-jitter, jitter))
            jy = float(rng.uniform(-jitter, jitter))
            px = min(max(x + jx, margin * 0.72), width - margin * 0.72)
            py = min(max(y + jy, margin * 0.72), height - margin * 0.72)
            pts.append((round(px, 1), round(py, 1)))
            x += dx
        y += dy
        row += 1
    return pts


def prune_delaunay_edges(coords: list[tuple[float, float]], max_dist: float) -> list[tuple[int, int]]:
    pts = np.array(coords, dtype=float)
    tri = Delaunay(pts)
    edge_set: set[tuple[int, int]] = set()
    for simplex in tri.simplices:
        for i in range(3):
            u, v = int(simplex[i]), int(simplex[(i + 1) % 3])
            if u > v:
                u, v = v, u
            dist = float(np.hypot(pts[u, 0] - pts[v, 0], pts[u, 1] - pts[v, 1]))
            if dist <= max_dist:
                edge_set.add((u, v))
    return sorted(edge_set)


def compute_voronoi_polygons(
    coords: list[tuple[float, float]],
    width: float,
    height: float,
) -> list[Polygon]:
    pts = np.array(coords, dtype=float)
    n = len(pts)
    mirrors = np.vstack([
        pts,
        np.column_stack([-pts[:, 0], pts[:, 1]]),
        np.column_stack([2.0 * width - pts[:, 0], pts[:, 1]]),
        np.column_stack([pts[:, 0], -pts[:, 1]]),
        np.column_stack([pts[:, 0], 2.0 * height - pts[:, 1]]),
    ])
    vor = Voronoi(mirrors)
    frame = box(-3.0, -3.0, width + 3.0, height + 3.0)
    polys: list[Polygon] = []
    for i in range(n):
        region = vor.regions[vor.point_region[i]]
        poly = Polygon([vor.vertices[v] for v in region]).intersection(frame)
        assert isinstance(poly, Polygon) and not poly.is_empty
        polys.append(poly)
    return polys


def polygon_to_svg_path(poly: Polygon) -> str:
    coords = list(poly.exterior.coords)[:-1]
    return "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in coords) + " Z"


def build_slide_tissue() -> tuple[
    list[Cell],
    str,
    str,
    list[tuple[int, int]],
    int,
    int,
    list[int],
    list[int],
    list[int],
]:
    """Build widescreen panel tissue (260 x 176) reused across Panels A, B, and C."""
    W_T, H_T = 260.0, 176.0

    def dist(a: tuple[float, float], b: tuple[float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def src_edge_x(y: float) -> float:
        return 98.0 + 12.0 * math.sin((y / H_T - 0.5) * math.pi * 1.15)

    def tgt_edge_x(y: float) -> float:
        return 144.0 + 12.0 * math.sin((y / H_T - 0.5) * math.pi * 1.15)

    curated_n = (70.0, 114.0)
    curated_nprime = (188.0, 82.0)
    curated_removed_cstar = (218.0, 82.0)

    nprime_other_nbrs = [
        (174.0, 56.0),
        (206.0, 58.0),
        (164.0, 96.0),
        (198.0, 108.0),
    ]
    n_nbrs = [
        (44.0, 100.0),
        (46.0, 128.0),
        (74.0, 142.0),
        (96.0, 114.0),
        (68.0, 86.0),
    ]
    extra_held_cstar = [
        (156.0, 48.0),
        (176.0, 138.0),
        (228.0, 134.0),
    ]
    extra_src_cstar = [
        (38.0, 44.0),
        (72.0, 56.0),
        (42.0, 152.0),
    ]
    mid_retained_cstar = [
        (122.0, 52.0),
        (132.0, 136.0),
    ]
    mid_band_bg = [
        (114.0, 22.0),
        (124.0, 82.0),
        (128.0, 108.0),
        (134.0, 160.0),
    ]

    curated_all = (
        [curated_n, curated_nprime, curated_removed_cstar]
        + nprime_other_nbrs
        + n_nbrs
        + extra_held_cstar
        + extra_src_cstar
        + mid_retained_cstar
        + mid_band_bg
    )

    raw_pts = generate_jittered_hex_points(
        width=W_T, height=H_T, margin=13.0, spacing=26.0, jitter=3.4, seed=71
    )

    bg_pts: list[tuple[float, float]] = []
    for x, y in raw_pts:
        if x < 54 and y > 146:
            continue
        if x > 202 and y < 28:
            continue
        if any(dist((x, y), cp) < 17.5 for cp in curated_all):
            continue
        bg_pts.append((x, y))

    all_coords = curated_all + bg_pts

    idx_n = 0
    idx_nprime = 1
    idx_removed_cstar = 2
    offset = 3
    nprime_other_indices = set(range(offset, offset + len(nprime_other_nbrs)))
    offset += len(nprime_other_nbrs)
    n_nbr_indices = list(range(offset, offset + len(n_nbrs)))
    offset += len(n_nbrs)
    extra_held_indices = set(range(offset, offset + len(extra_held_cstar)))
    offset += len(extra_held_cstar)
    extra_src_indices = set(range(offset, offset + len(extra_src_cstar)))
    offset += len(extra_src_cstar)
    mid_cstar_indices = set(range(offset, offset + len(mid_retained_cstar)))
    offset += len(mid_retained_cstar)
    mid_bg_indices = set(range(offset, offset + len(mid_band_bg)))

    rng = np.random.default_rng(103)
    other_cycle = ["a", "b", "c"]
    cells: list[Cell] = []

    for i, (x, y) in enumerate(all_coords):
        if i in mid_cstar_indices or i in mid_bg_indices:
            ctx = "mid"
        elif i == idx_n or i in n_nbr_indices or i in extra_src_indices:
            ctx = "src"
        elif i in (idx_nprime, idx_removed_cstar) or i in nprime_other_indices or i in extra_held_indices:
            ctx = "tgt"
        else:
            if x <= src_edge_x(y):
                ctx = "src"
            elif x >= tgt_edge_x(y):
                ctx = "tgt"
            else:
                ctx = "mid"

        if (
            i in (idx_n, idx_nprime, idx_removed_cstar)
            or i in extra_held_indices
            or i in extra_src_indices
            or i in mid_cstar_indices
            or i == n_nbr_indices[-1]
        ):
            kind = "cstar"
        elif i in nprime_other_indices or i in n_nbr_indices or i in mid_bg_indices:
            kind = other_cycle[i % 3]
        else:
            kind = other_cycle[int(rng.integers(0, 3))]

        cells.append(Cell(idx=i, x=x, y=y, kind=kind, context=ctx))

    vpolys = compute_voronoi_polygons(all_coords, W_T, H_T)
    src_vor = unary_union([vpolys[c.idx] for c in cells if c.context == "src"])
    tgt_vor = unary_union([vpolys[c.idx] for c in cells if c.context == "tgt"])
    assert isinstance(src_vor, Polygon)
    assert isinstance(tgt_vor, Polygon)
    assert src_vor.distance(tgt_vor) >= 6.0

    src_path_d = polygon_to_svg_path(src_vor)
    tgt_path_d = polygon_to_svg_path(tgt_vor)

    full_edges = prune_delaunay_edges(all_coords, max_dist=41.5)
    adj: dict[int, set[int]] = {c.idx: set() for c in cells}
    for u, v in full_edges:
        adj[u].add(v)
        adj[v].add(u)

    n_neighbors = sorted(adj[idx_n])
    nprime_all_neighbors = sorted(adj[idx_nprime])
    nprime_kept = [j for j in nprime_all_neighbors if cells[j].kind != "cstar"]
    nprime_removed = [j for j in nprime_all_neighbors if cells[j].kind == "cstar"]

    assert len(nprime_kept) >= 3
    assert nprime_removed == [idx_removed_cstar]

    return (
        cells,
        src_path_d,
        tgt_path_d,
        full_edges,
        idx_n,
        idx_nprime,
        n_neighbors,
        nprime_kept,
        nprime_removed,
    )


def sample_cloud(
    cx: float, cy: float, rx: float, ry: float, angle_deg: float, n: int, seed: int
) -> list[tuple[float, float]]:
    rng = np.random.default_rng(seed)
    theta = math.radians(angle_deg)
    ct, st = math.cos(theta), math.sin(theta)
    pts: list[tuple[float, float]] = []
    while len(pts) < n:
        u, v = rng.normal(0.0, 0.48, size=2)
        if u * u + v * v > 0.90:
            continue
        lx, ly = u * rx, v * ry
        px = cx + lx * ct - ly * st
        py = cy + lx * st + ly * ct
        if all(math.hypot(px - qx, py - qy) >= 6.8 for qx, qy in pts):
            pts.append((round(px, 1), round(py, 1)))
    return pts


def cell_fill_class(kind: str) -> str:
    return {
        "cstar": "cell-cstar",
        "a": "cell-a",
        "b": "cell-b",
        "c": "cell-c",
    }[kind]


def vec_hat(x: float, y: float, w: float = 9.0, h: float = 3.0, stroke_w: float = 1.45, color: str = "#1A887A") -> str:
    hw = w / 2.0
    return (
        f'<path d="M {x - hw:.1f},{y + h:.1f} L {x:.1f},{y:.1f} L {x + hw:.1f},{y + h:.1f}" '
        f'fill="none" stroke="{color}" stroke-width="{stroke_w}" stroke-linecap="round" stroke-linejoin="round"/>'
    )


def render_schematic_defs() -> str:
    return f"""
      .st-step-badge {{ fill: {PALETTE["ink"]}; }}
      .st-step-num   {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 13.5px; font-weight: 700; fill: #FFFFFF; }}
      .st-title      {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 16.5px; font-weight: 700; fill: {PALETTE["ink"]}; }}
      .st-sub        {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 13.2px; font-weight: 500; fill: {PALETTE["ink_muted"]}; }}
      .st-cap        {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 12.8px; font-weight: 600; fill: {PALETTE["ink_body"]}; }}
      .st-cap-muted  {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 12.2px; font-weight: 500; fill: {PALETTE["ink_muted"]}; }}
      .st-flow-lbl   {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 12.0px; font-weight: 600; fill: {PALETTE["ink_muted"]}; }}
      .st-legend     {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 12.8px; font-weight: 500; fill: {PALETTE["ink_body"]}; }}

      .math          {{ font-family: 'STIX Two Math', 'Times New Roman', Georgia, serif; fill: {PALETTE["ink"]}; }}
      .math-src      {{ font-family: 'STIX Two Math', 'Times New Roman', Georgia, serif; fill: {PALETTE["src"]}; }}
      .math-src-rm   {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-weight: 600; fill: {PALETTE["src"]}; }}
      .math-tgt      {{ font-family: 'STIX Two Math', 'Times New Roman', Georgia, serif; fill: {PALETTE["tgt"]}; }}
      .math-tgt-rm   {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-weight: 600; fill: {PALETTE["tgt"]}; }}
      .math-pred     {{ font-family: 'STIX Two Math', 'Times New Roman', Georgia, serif; fill: {PALETTE["cstar"]}; }}
      .math-pred-rm  {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-weight: 600; fill: {PALETTE["cstar"]}; }}

      .tissue-frame  {{ fill: {PALETTE["tissue_bg"]}; stroke: {PALETTE["tissue_border"]}; stroke-width: 1.35; }}
      .cap-pill      {{ fill: #FFFFFF; stroke: {PALETTE["border"]}; stroke-width: 1.05; }}
      .model-box     {{ fill: {PALETTE["model_bg"]}; stroke: {PALETTE["model_stroke"]}; stroke-width: 1.25; }}

      .ctx-src       {{ fill: {PALETTE["src"]}; fill-opacity: 0.09; stroke: {PALETTE["src"]}; stroke-width: 1.5; stroke-opacity: 0.88; stroke-linejoin: round; }}
      .ctx-tgt       {{ fill: {PALETTE["tgt"]}; fill-opacity: 0.10; stroke: {PALETTE["tgt"]}; stroke-width: 1.5; stroke-opacity: 0.88; stroke-linejoin: round; }}
      .ctx-src-soft  {{ fill: {PALETTE["src"]}; fill-opacity: 0.045; stroke: {PALETTE["src"]}; stroke-width: 1.1; stroke-opacity: 0.40; stroke-linejoin: round; }}
      .ctx-tgt-soft  {{ fill: {PALETTE["tgt"]}; fill-opacity: 0.055; stroke: {PALETTE["tgt"]}; stroke-width: 1.1; stroke-opacity: 0.40; stroke-linejoin: round; }}

      .cell          {{ stroke: #FFFFFF; stroke-width: 1.05; }}
      .cell-cstar    {{ fill: {PALETTE["cstar"]}; }}
      .cell-a        {{ fill: {PALETTE["other_a"]}; }}
      .cell-b        {{ fill: {PALETTE["other_b"]}; }}
      .cell-c        {{ fill: {PALETTE["other_c"]}; }}
      .muted         {{ opacity: 0.24; }}

      .held-cstar       {{ fill: {PALETTE["cstar_soft"]}; stroke: {PALETTE["cstar"]}; stroke-width: 1.75; stroke-dasharray: 2.8 1.9; }}
      .held-cstar-muted {{ fill: {PALETTE["cstar_soft"]}; stroke: {PALETTE["cstar"]}; stroke-width: 1.2; stroke-dasharray: 2.3 1.8; opacity: 0.35; }}
      .removed-cstar    {{ fill: #FDEEEF; stroke: {PALETTE["pert"]}; stroke-width: 1.4; stroke-dasharray: 2.4 1.8; }}
      .removed-x        {{ fill: none; stroke: {PALETTE["pert"]}; stroke-width: 1.75; stroke-linecap: round; }}

      .graph-edge       {{ stroke: {PALETTE["edge"]}; stroke-width: 0.85; stroke-opacity: 0.44; }}
      .graph-edge-muted {{ stroke: {PALETTE["edge"]}; stroke-width: 0.70; stroke-opacity: 0.15; }}
      .edge-src         {{ stroke: {PALETTE["src"]}; stroke-width: 1.7; stroke-opacity: 0.86; }}
      .edge-tgt         {{ stroke: {PALETTE["tgt"]}; stroke-width: 1.7; stroke-opacity: 0.86; }}
      .edge-removed     {{ stroke: {PALETTE["pert"]}; stroke-width: 1.25; stroke-dasharray: 2.4 2.4; stroke-opacity: 0.78; }}

      .nbhd-src      {{ fill: {PALETTE["src"]}; fill-opacity: 0.07; stroke: {PALETTE["src"]}; stroke-width: 1.85; stroke-dasharray: 5 3.4; }}
      .nbhd-tgt      {{ fill: {PALETTE["tgt"]}; fill-opacity: 0.08; stroke: {PALETTE["tgt"]}; stroke-width: 1.85; stroke-dasharray: 5 3.4; }}
      .query-n       {{ fill: {PALETTE["cstar"]}; stroke: {PALETTE["src"]}; stroke-width: 2.5; }}
      .query-nprime  {{ fill: #FFFFFF; stroke: {PALETTE["tgt"]}; stroke-width: 2.5; }}

      .flow-arrow     {{ fill: none; stroke: #64748B; stroke-width: 1.7; marker-end: url(#arrow-flow); }}
      .transfer-arrow {{ fill: none; stroke: {PALETTE["ink"]}; stroke-width: 2.1; marker-end: url(#arrow-dark); }}
      .pred-arrow     {{ fill: none; stroke: {PALETTE["model_stroke"]}; stroke-width: 1.8; marker-end: url(#arrow-model); }}
      .cmp-arrow      {{ fill: none; stroke: {PALETTE["ink"]}; stroke-width: 1.55; marker-start: url(#arrow-dark-rev); marker-end: url(#arrow-dark-sm); }}

      .dot-src  {{ fill: {PALETTE["src"]}; fill-opacity: 0.84; stroke: #FFFFFF; stroke-width: 0.7; }}
      .dot-tgt  {{ fill: {PALETTE["tgt"]}; fill-opacity: 0.84; stroke: #FFFFFF; stroke-width: 0.7; }}
      .dot-pred {{ fill: {PALETTE["cstar"]}; fill-opacity: 0.90; stroke: #FFFFFF; stroke-width: 0.7; }}
      .halo     {{ paint-order: stroke; stroke: #FFFFFF; stroke-width: 3.8px; stroke-linejoin: round; }}
    """


def render_schematic_markers() -> str:
    return f"""
    <marker id="arrow-flow" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.0" markerHeight="6.0" orient="auto">
      <path d="M 1,1.5 L 9,5 L 1,8.5 Z" fill="#64748B"/>
    </marker>
    <marker id="arrow-dark" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.6" markerHeight="6.6" orient="auto">
      <path d="M 0.8,1.2 L 9.2,5 L 0.8,8.8 Z" fill="{PALETTE["ink"]}"/>
    </marker>
    <marker id="arrow-dark-sm" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="5.4" markerHeight="5.4" orient="auto">
      <path d="M 1,1.6 L 9,5 L 1,8.4 Z" fill="{PALETTE["ink"]}"/>
    </marker>
    <marker id="arrow-dark-rev" viewBox="0 0 10 10" refX="1.8" refY="5" markerWidth="5.4" markerHeight="5.4" orient="auto">
      <path d="M 9,1.6 L 1,5 L 9,8.4 Z" fill="{PALETTE["ink"]}"/>
    </marker>
    <marker id="arrow-model" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.0" markerHeight="6.0" orient="auto">
      <path d="M 0.8,1.3 L 9.2,5 L 0.8,8.7 Z" fill="{PALETTE["model_stroke"]}"/>
    </marker>
    <marker id="arrow-axis" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="5.2" markerHeight="5.2" orient="auto">
      <path d="M 1,1.8 L 9,5 L 1,8.2 Z" fill="#64748B"/>
    </marker>
    <clipPath id="clip-slide-tissue"><rect x="0" y="0" width="260" height="176" rx="6"/></clipPath>
    """


def render_schematic_body() -> str:
    """Return inner SVG elements for the 1200 x 326 schematic strip."""
    (
        cells,
        src_path_d,
        tgt_path_d,
        full_edges,
        idx_n,
        idx_nprime,
        n_neighbors,
        nprime_kept,
        nprime_removed,
    ) = build_slide_tissue()

    held_set = {c.idx for c in cells if c.kind == "cstar" and c.context == "tgt"}
    train_set = {c.idx for c in cells if c.idx not in held_set}
    train_edges = [(u, v) for (u, v) in full_edges if u in train_set and v in train_set]

    cloud_src = sample_cloud(72, 132, 42, 23, -18, n=13, seed=201)
    cloud_tgt = sample_cloud(182, 64, 46, 25, -16, n=18, seed=202)
    cloud_pred = sample_cloud(156, 84, 40, 22, -17, n=13, seed=203)

    a_edges_svg = "\n          ".join(
        f'<line class="graph-edge" x1="{cells[u].x}" y1="{cells[u].y}" x2="{cells[v].x}" y2="{cells[v].y}"/>'
        for u, v in full_edges
    )
    a_cells_svg = "\n          ".join(
        f'<circle class="cell {cell_fill_class(c.kind)}" cx="{c.x}" cy="{c.y}" r="5.0"/>'
        for c in cells
    )

    b_edges_svg = "\n          ".join(
        f'<line class="graph-edge" x1="{cells[u].x}" y1="{cells[u].y}" x2="{cells[v].x}" y2="{cells[v].y}"/>'
        for u, v in train_edges
    )
    b_cells_svg = "\n          ".join(
        (
            f'<circle class="held-cstar" cx="{c.x}" cy="{c.y}" r="5.6"/>'
            if c.idx in held_set
            else f'<circle class="cell {cell_fill_class(c.kind)}" cx="{c.x}" cy="{c.y}" r="5.0"/>'
        )
        for c in cells
    )
    b_callout_cell = cells[nprime_removed[0]]

    c_n = cells[idx_n]
    c_np = cells[idx_nprime]
    r_nn = max(math.hypot(cells[j].x - c_n.x, cells[j].y - c_n.y) for j in n_neighbors) + 8.5
    r_nnp = max(math.hypot(cells[j].x - c_np.x, cells[j].y - c_np.y) for j in (nprime_kept + nprime_removed)) + 8.5
    active_c_set = {idx_n, idx_nprime} | set(n_neighbors) | set(nprime_kept) | set(nprime_removed)

    c_bg_edges_svg = "\n          ".join(
        f'<line class="graph-edge-muted" x1="{cells[u].x}" y1="{cells[u].y}" x2="{cells[v].x}" y2="{cells[v].y}"/>'
        for u, v in train_edges
    )
    c_bg_cells_svg = "\n          ".join(
        (
            f'<circle class="held-cstar-muted" cx="{c.x}" cy="{c.y}" r="4.9"/>'
            if c.idx in held_set
            else f'<circle class="cell {cell_fill_class(c.kind)} muted" cx="{c.x}" cy="{c.y}" r="4.6"/>'
        )
        for c in cells
        if c.idx not in active_c_set
    )
    c_src_edges_svg = "\n          ".join(
        f'<line class="edge-src" x1="{c_n.x}" y1="{c_n.y}" x2="{cells[j].x}" y2="{cells[j].y}"/>'
        for j in n_neighbors
    )
    c_tgt_edges_svg = "\n          ".join(
        f'<line class="edge-tgt" x1="{c_np.x}" y1="{c_np.y}" x2="{cells[j].x}" y2="{cells[j].y}"/>'
        for j in nprime_kept
    )
    c_removed_edges_svg = "\n          ".join(
        f'<line class="edge-removed" x1="{c_np.x}" y1="{c_np.y}" x2="{cells[j].x}" y2="{cells[j].y}"/>'
        for j in nprime_removed
    )
    c_active_neighbors_svg = "\n          ".join(
        f'<circle class="cell {cell_fill_class(cells[j].kind)}" cx="{cells[j].x}" cy="{cells[j].y}" r="5.1"/>'
        for j in sorted(set(n_neighbors) | set(nprime_kept))
    )

    rem_c = cells[nprime_removed[0]]
    d_x = 3.4
    c_removed_svg = (
        f'<circle class="removed-cstar" cx="{rem_c.x}" cy="{rem_c.y}" r="5.8"/>\n          '
        f'<path class="removed-x" d="M {rem_c.x - d_x:.1f},{rem_c.y - d_x:.1f} L {rem_c.x + d_x:.1f},{rem_c.y + d_x:.1f} '
        f'M {rem_c.x + d_x:.1f},{rem_c.y - d_x:.1f} L {rem_c.x - d_x:.1f},{rem_c.y + d_x:.1f}"/>'
    )

    dx_tr = c_np.x - c_n.x
    dy_tr = c_np.y - c_n.y
    dist_tr = math.hypot(dx_tr, dy_tr)
    ux, uy = dx_tr / dist_tr, dy_tr / dist_tr
    arr_x0, arr_y0 = c_n.x + ux * 12.5, c_n.y + uy * 12.5
    arr_x1, arr_y1 = c_np.x - ux * 13.5, c_np.y - uy * 13.5
    mid_x = (arr_x0 + arr_x1) / 2.0 + uy * 12.0
    mid_y = (arr_y0 + arr_y1) / 2.0 - ux * 12.0

    d_src_dots = "\n          ".join(f'<circle class="dot-src" cx="{x}" cy="{y}" r="3.0"/>' for x, y in cloud_src)
    d_tgt_dots = "\n          ".join(f'<circle class="dot-tgt" cx="{x}" cy="{y}" r="3.0"/>' for x, y in cloud_tgt)
    d_pred_dots = "\n          ".join(f'<circle class="dot-pred" cx="{x}" cy="{y}" r="3.0"/>' for x, y in cloud_pred)

    # Panel X positions across 1200 px strip:
    # 16 + 260 + 42 + 260 + 44 + 260 + 42 + 260 + 16 = 1200
    xA, xB, xC, xD = 16, 318, 622, 924
    y_box = 48

    return f"""
    <!-- Outer subtle container -->
    <rect x="0" y="0" width="1200" height="326" rx="10" fill="{PALETTE["surface"]}" stroke="{PALETTE["border_soft"]}" stroke-width="1.2"/>

    <!-- ================= PANEL A ================= -->
    <g transform="translate({xA}, 10)">
      <rect class="st-step-badge" x="0" y="2" width="22" height="22" rx="5"/>
      <text class="st-step-num" x="11" y="17.8" text-anchor="middle">A</text>
      <text class="st-title" x="29" y="18.5">Tissue &amp; domains</text>
      <text class="st-sub" x="1" y="38">Focal<tspan class="math" font-style="italic" font-size="14.5" dx="3.5">c</tspan><tspan class="math" font-size="10.5" dy="-3.5">&#x22C6;</tspan><tspan dy="3.5" dx="3.5">across</tspan><tspan class="math-src" font-style="italic" font-size="14.5" dx="3.5">d</tspan><tspan class="math-src-rm" font-size="9.8" dy="2.5">src</tspan><tspan dy="-2.5" dx="3.5">&amp;</tspan><tspan class="math-tgt" font-style="italic" font-size="14.5" dx="3.5">d</tspan><tspan class="math-tgt-rm" font-size="9.8" dy="2.5">tgt</tspan></text>

      <g transform="translate(0, {y_box})">
        <g clip-path="url(#clip-slide-tissue)">
          <rect width="260" height="176" fill="{PALETTE["tissue_bg"]}"/>
          <path class="ctx-src" d="{src_path_d}"/>
          <path class="ctx-tgt" d="{tgt_path_d}"/>
          <g>{a_edges_svg}</g>
          <g>{a_cells_svg}</g>
        </g>
        <rect class="tissue-frame" width="260" height="176" rx="6" fill="none" style="fill:none"/>

        <rect x="7" y="149" width="42" height="20" rx="4" fill="#FFFFFF" fill-opacity="0.95" stroke="{PALETTE["src"]}" stroke-width="1.1"/>
        <text x="28" y="163" text-anchor="middle"><tspan class="math-src" font-size="14" font-style="italic">d</tspan><tspan class="math-src-rm" font-size="9.8" dy="2.5">src</tspan></text>

        <rect x="211" y="7" width="42" height="20" rx="4" fill="#FFFFFF" fill-opacity="0.95" stroke="{PALETTE["tgt"]}" stroke-width="1.1"/>
        <text x="232" y="21" text-anchor="middle"><tspan class="math-tgt" font-size="14" font-style="italic">d</tspan><tspan class="math-tgt-rm" font-size="9.8" dy="2.5">tgt</tspan></text>
      </g>

      <rect class="cap-pill" x="0" y="232" width="260" height="36" rx="6"/>
      <text class="st-cap" x="130" y="254.5" text-anchor="middle" style="font-size:11.8px;">e.g. Thalamus &#x2192; Isocortex; Mucosa &#x2192; Tumor</text>
    </g>

    <!-- Arrow A -> B -->
    <line class="flow-arrow" x1="284" y1="146" x2="310" y2="146"/>

    <!-- ================= PANEL B ================= -->
    <g transform="translate({xB}, 10)">
      <rect class="st-step-badge" x="0" y="2" width="22" height="22" rx="5"/>
      <text class="st-step-num" x="11" y="17.8" text-anchor="middle">B</text>
      <text class="st-title" x="29" y="18.5">Domain hold-out</text>
      <text class="st-sub" x="1" y="38">Hold out<tspan class="math" font-style="italic" font-size="14.5" dx="3.5">c</tspan><tspan class="math" font-size="10.5" dy="-3.5">&#x22C6;</tspan><tspan dy="3.5" dx="3.5">in</tspan><tspan class="math-tgt" font-style="italic" font-size="14.5" dx="3.5">d</tspan><tspan class="math-tgt-rm" font-size="9.8" dy="2.5">tgt</tspan><tspan dy="-2.5" dx="3.5">only</tspan></text>

      <g transform="translate(0, {y_box})">
        <g clip-path="url(#clip-slide-tissue)">
          <rect width="260" height="176" fill="{PALETTE["tissue_bg"]}"/>
          <path class="ctx-src" d="{src_path_d}"/>
          <path class="ctx-tgt" d="{tgt_path_d}"/>
          <g>{b_edges_svg}</g>
          <g>{b_cells_svg}</g>
        </g>
        <rect class="tissue-frame" width="260" height="176" rx="6" fill="none" style="fill:none"/>

        <rect x="7" y="149" width="42" height="20" rx="4" fill="#FFFFFF" fill-opacity="0.95" stroke="{PALETTE["src"]}" stroke-width="1.1"/>
        <text x="28" y="163" text-anchor="middle"><tspan class="math-src" font-size="14" font-style="italic">d</tspan><tspan class="math-src-rm" font-size="9.8" dy="2.5">src</tspan></text>

        <line x1="{b_callout_cell.x:.1f}" y1="{b_callout_cell.y - 6.2:.1f}" x2="218" y2="28" stroke="{PALETTE["cstar"]}" stroke-width="1.2"/>
        <rect x="118" y="6" width="135" height="22" rx="4" fill="#FFFFFF" fill-opacity="0.96" stroke="{PALETTE["cstar"]}" stroke-width="1.1"/>
        <text class="st-cap" x="185.5" y="20.5" text-anchor="middle" style="font-size:11.5px; fill:{PALETTE["cstar"]};">held-out<tspan class="math-pred" font-style="italic" font-size="13" dx="3.2">c</tspan><tspan class="math-pred" font-size="9.5" dy="-3">&#x22C6;</tspan><tspan dy="3" dx="3.2">in</tspan><tspan class="math-tgt" font-style="italic" font-size="13" dx="3.2">d</tspan><tspan class="math-tgt-rm" font-size="9" dy="2.2">tgt</tspan></text>
      </g>

      <rect class="cap-pill" x="0" y="232" width="260" height="36" rx="6"/>
      <text class="st-cap" x="130" y="254.5" text-anchor="middle">Train model<tspan class="math" font-style="italic" font-size="14.5" dx="3.8">f</tspan><tspan class="math" font-style="italic" font-size="10.2" dy="2.5">&#x03B8;</tspan><tspan dy="-2.5" dx="3.8">on remaining tissue</tspan></text>
    </g>

    <!-- Arrow B -> C -->
    <text class="st-flow-lbl" x="600" y="135" text-anchor="middle">fit<tspan class="math" font-style="italic" font-size="13.5" dx="3">f</tspan><tspan class="math" font-style="italic" font-size="9.5" dy="2.2">&#x03B8;</tspan></text>
    <line class="flow-arrow" x1="586" y1="146" x2="614" y2="146"/>

    <!-- ================= PANEL C ================= -->
    <g transform="translate({xC}, 10)">
      <rect class="st-step-badge" x="0" y="2" width="22" height="22" rx="5"/>
      <text class="st-step-num" x="11" y="17.8" text-anchor="middle">C</text>
      <text class="st-title" x="29" y="18.5">Context transfer</text>
      <text class="st-sub" x="1" y="38">Place source<tspan class="math" font-style="italic" font-size="14.5" dx="3.5">c</tspan><tspan class="math" font-size="10.5" dy="-3.5">&#x22C6;</tspan><tspan dy="3.5" dx="3.5">into target</tspan><tspan class="math-tgt" font-style="italic" font-size="14.2" dx="3.5">N</tspan><tspan class="math-tgt" font-style="italic" font-size="10" dy="2.5">n&#x2032;</tspan></text>

      <g transform="translate(0, {y_box})">
        <g clip-path="url(#clip-slide-tissue)">
          <rect width="260" height="176" fill="{PALETTE["tissue_bg"]}"/>
          <path class="ctx-src-soft" d="{src_path_d}"/>
          <path class="ctx-tgt-soft" d="{tgt_path_d}"/>
          <g>{c_bg_edges_svg}{c_bg_cells_svg}</g>

          <circle class="nbhd-src" cx="{c_n.x}" cy="{c_n.y}" r="{r_nn:.1f}"/>
          <circle class="nbhd-tgt" cx="{c_np.x}" cy="{c_np.y}" r="{r_nnp:.1f}"/>
          <g>{c_src_edges_svg}{c_tgt_edges_svg}{c_removed_edges_svg}</g>
          <g>{c_active_neighbors_svg}{c_removed_svg}</g>

          <circle class="query-n" cx="{c_n.x}" cy="{c_n.y}" r="6.3"/>
          <circle class="query-nprime" cx="{c_np.x}" cy="{c_np.y}" r="6.3"/>
          <path class="transfer-arrow" d="M {arr_x0:.1f},{arr_y0:.1f} Q {mid_x:.1f},{mid_y:.1f} {arr_x1:.1f},{arr_y1:.1f}"/>
        </g>
        <rect class="tissue-frame" width="260" height="176" rx="6" fill="none" style="fill:none"/>

        <text class="halo" x="{c_n.x + 12:.1f}" y="{c_n.y + 17:.1f}" text-anchor="middle"><tspan class="math-src" font-size="14.5" font-style="italic" font-weight="700">n</tspan></text>
        <text class="halo" x="{c_np.x:.1f}" y="{c_np.y - 10:.1f}" text-anchor="middle"><tspan class="math-tgt" font-size="14.5" font-style="italic" font-weight="700">n&#x2032;</tspan></text>

        <line x1="{rem_c.x:.1f}" y1="{rem_c.y - 6.2:.1f}" x2="218" y2="28" stroke="{PALETTE["pert"]}" stroke-width="1.15"/>
        <rect x="108" y="6" width="145" height="22" rx="4" fill="#FFFFFF" fill-opacity="0.96" stroke="{PALETTE["pert"]}" stroke-width="1.05"/>
        <text class="st-cap" x="180.5" y="20.5" text-anchor="middle" style="font-size:11.4px; fill:{PALETTE["pert"]};"><tspan class="math" font-style="italic" font-size="12.8" style="fill:{PALETTE["pert"]}">c</tspan><tspan class="math" font-size="9.5" dy="-3" style="fill:{PALETTE["pert"]}">&#x22C6;</tspan><tspan dy="3" dx="3.2">pruned from</tspan><tspan class="math" font-style="italic" font-size="12.6" dx="3.2" style="fill:{PALETTE["pert"]}">N</tspan><tspan class="math" font-style="italic" font-size="9" dy="2.2" style="fill:{PALETTE["pert"]}">n&#x2032;</tspan></text>
      </g>

      <rect class="cap-pill" x="0" y="232" width="260" height="36" rx="6"/>
      <text class="st-cap" x="86" y="254.5" text-anchor="end">Predict</text>
      <text class="st-cap" x="92" y="254.5" text-anchor="start"><tspan class="math-pred" font-weight="700" font-size="14.4">y</tspan><tspan class="math-pred" font-style="italic" font-size="10" dy="2.5">n</tspan><tspan dy="-2.5" dx="3.2">=</tspan><tspan class="math" font-style="italic" font-size="14.2" dx="3.2">f</tspan><tspan class="math" font-style="italic" font-size="10" dy="2.5">&#x03B8;</tspan><tspan dy="-2.5" dx="1.5">(</tspan><tspan class="math-src" font-weight="700" font-size="13.8">y</tspan><tspan class="math-src" font-style="italic" font-size="9.8" dy="2.5">n</tspan><tspan dy="-2.5">,</tspan><tspan class="math-src" font-style="italic" font-size="13.8" dx="3">N</tspan><tspan class="math-src" font-style="italic" font-size="9.8" dy="2.5">n</tspan><tspan dy="-2.5">,</tspan><tspan class="math-tgt" font-style="italic" font-size="13.8" dx="3">N</tspan><tspan class="math-tgt" font-style="italic" font-size="9.8" dy="2.5">n&#x2032;</tspan><tspan dy="-2.5">)</tspan></text>
      {vec_hat(96.0, 240.5, w=8.2, h=2.7, stroke_w=1.4, color=PALETTE["cstar"])}
    </g>

    <!-- Arrow C -> D -->
    <text class="st-flow-lbl" x="903" y="135" text-anchor="middle">all <tspan class="math" font-style="italic" font-size="13.5">n</tspan></text>
    <line class="flow-arrow" x1="890" y1="146" x2="916" y2="146"/>

    <!-- ================= PANEL D ================= -->
    <g transform="translate({xD}, 10)">
      <rect class="st-step-badge" x="0" y="2" width="22" height="22" rx="5"/>
      <text class="st-step-num" x="11" y="17.8" text-anchor="middle">D</text>
      <text class="st-title" x="29" y="18.5">Population scoring</text>
      <text class="st-sub" x="1" y="38">Unpaired distribution shift</text>

      <g transform="translate(0, {y_box})">
        <rect class="tissue-frame" width="260" height="176" rx="6"/>
        <line x1="20" y1="154" x2="244" y2="154" stroke="#94A3B8" stroke-width="1.25" marker-end="url(#arrow-axis)"/>
        <line x1="20" y1="154" x2="20" y2="14" stroke="#94A3B8" stroke-width="1.25" marker-end="url(#arrow-axis)"/>
        <text class="st-cap-muted" x="132" y="170" text-anchor="middle" style="font-size:11.4px;">Gene expression space</text>

        <g>
          <ellipse cx="72" cy="130" rx="44" ry="24" transform="rotate(-18 72 130)" fill="{PALETTE["src"]}" fill-opacity="0.11" stroke="{PALETTE["src"]}" stroke-width="1.4"/>
          {d_src_dots}
        </g>
        <g>
          <ellipse cx="182" cy="64" rx="48" ry="26" transform="rotate(-16 182 64)" fill="{PALETTE["tgt"]}" fill-opacity="0.12" stroke="{PALETTE["tgt"]}" stroke-width="1.4"/>
          {d_tgt_dots}
        </g>
        <g>
          <ellipse cx="156" cy="84" rx="42" ry="23" transform="rotate(-17 156 84)" fill="{PALETTE["cstar"]}" fill-opacity="0.12" stroke="{PALETTE["cstar"]}" stroke-width="1.75" stroke-dasharray="5 3.2"/>
          {d_pred_dots}
        </g>

        <path class="pred-arrow" d="M 58,104 Q 66,76 106,78"/>
        <rect class="model-box" x="30" y="68" width="30" height="20" rx="4"/>
        <text x="45" y="82.2" text-anchor="middle"><tspan class="math" font-size="14" font-style="italic">f</tspan><tspan class="math" font-size="9.6" font-style="italic" dy="2.4">&#x03B8;</tspan></text>

        <line class="cmp-arrow" x1="184" y1="98" x2="210" y2="85"/>

        <text x="122" y="142"><tspan class="math-src" font-size="14.5" font-weight="700">Y</tspan><tspan class="math-src-rm" font-size="9.6" dy="2.5">src</tspan></text>
        <text x="188" y="25"><tspan class="math-tgt" font-size="14.5" font-weight="700">Y</tspan><tspan class="math-tgt-rm" font-size="9.6" dy="2.5">tgt</tspan><tspan class="st-cap-muted" font-size="11.2" dy="-2.5" dx="4" style="fill:{PALETTE["tgt"]}">(true)</tspan></text>
        <text x="64" y="42"><tspan class="math-pred" font-size="14.5" font-weight="700">Y</tspan><tspan class="math-pred-rm" font-size="9.6" dy="2.5">tgt</tspan><tspan class="st-cap-muted" font-size="11.2" dy="-2.5" dx="4" style="fill:{PALETTE["cstar"]}">(pred)</tspan></text>
        {vec_hat(69.5, 25.0, w=9.2, h=3.0, stroke_w=1.45, color=PALETTE["cstar"])}
      </g>

      <rect class="cap-pill" x="0" y="232" width="260" height="36" rx="6"/>
      <text class="st-cap" x="130" y="254.5" text-anchor="middle">Energy Dist. &#x00B7; MSE &#x00B7; Split Pearson &#x0394;</text>
    </g>

    <!-- ================= COMPACT SHARED LEGEND ================= -->
    <g transform="translate(16, 288)">
      <rect x="0" y="0" width="1168" height="28" rx="6" fill="#FFFFFF" stroke="{PALETTE["border_soft"]}" stroke-width="1.0"/>

      <g transform="translate(32, 14)">
        <circle class="cell cell-cstar" cx="0" cy="0" r="5.3"/>
        <text class="st-legend" x="11" y="4.5">Focal cell type<tspan class="math" font-style="italic" font-size="13.8" dx="3.5">c</tspan><tspan class="math" font-size="10" dy="-3.5">&#x22C6;</tspan></text>
      </g>

      <g transform="translate(198, 14)">
        <circle class="cell cell-a" cx="0" cy="0" r="4.5"/>
        <circle class="cell cell-b" cx="11" cy="0" r="4.5"/>
        <circle class="cell cell-c" cx="22" cy="0" r="4.5"/>
        <text class="st-legend" x="33" y="4.5">Other cell types</text>
      </g>

      <g transform="translate(366, 14)">
        <circle class="held-cstar" cx="0" cy="0" r="5.3"/>
        <text class="st-legend" x="11" y="4.5">Held-out<tspan class="math" font-style="italic" font-size="13.8" dx="3.5">c</tspan><tspan class="math" font-size="10" dy="-3.5">&#x22C6;</tspan><tspan dy="3.5" dx="3.5">in</tspan><tspan class="math-tgt" font-style="italic" font-size="13.8" dx="3.5">d</tspan><tspan class="math-tgt-rm" font-size="9.4" dy="2.4">tgt</tspan></text>
      </g>

      <g transform="translate(546, 14)">
        <circle class="removed-cstar" cx="0" cy="0" r="5.3"/>
        <path class="removed-x" d="M -3.2,-3.2 L 3.2,3.2 M 3.2,-3.2 L -3.2,3.2"/>
        <text class="st-legend" x="11" y="4.5">Pruned<tspan class="math" font-style="italic" font-size="13.8" dx="3.5">c</tspan><tspan class="math" font-size="10" dy="-3.5">&#x22C6;</tspan><tspan dy="3.5" dx="3.5">neighbor in</tspan><tspan class="math-tgt" font-style="italic" font-size="13.5" dx="3.5">N</tspan><tspan class="math-tgt" font-style="italic" font-size="9.4" dy="2.4">n&#x2032;</tspan></text>
      </g>

      <g transform="translate(786, 14)">
        <polygon points="2,-6.8 13,-6.8 17,0 13,6.8 2,6.8 -2,0" class="ctx-src"/>
        <text class="st-legend" x="23" y="4.5">Source domain<tspan class="math-src" font-style="italic" font-size="13.8" dx="3.5">d</tspan><tspan class="math-src-rm" font-size="9.4" dy="2.4">src</tspan></text>
      </g>

      <g transform="translate(978, 14)">
        <polygon points="2,-6.8 13,-6.8 17,0 13,6.8 2,6.8 -2,0" class="ctx-tgt"/>
        <text class="st-legend" x="23" y="4.5">Target domain<tspan class="math-tgt" font-style="italic" font-size="13.8" dx="3.5">d</tspan><tspan class="math-tgt-rm" font-size="9.4" dy="2.4">tgt</tspan></text>
      </g>
    </g>
    """


def render_strip_svg() -> str:
    body = render_schematic_body()
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="326" viewBox="0 0 1200 326">
  <defs>
    <style>{render_schematic_defs()}</style>
    {render_schematic_markers()}
  </defs>
  {body}
</svg>
"""


def render_full_slide_svg() -> str:
    """Render full 1280 x 720 (16:9) vector pitch slide."""
    W, H = 1280, 720
    strip_body = render_schematic_body()

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <title>Track 11: Spatial Perturbation Benchmarking — OpenProblems BioHackathon Pitch</title>
  <defs>
    <style>
      {render_schematic_defs()}
      .eyebrow      {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 11.8px; font-weight: 700; letter-spacing: 0.55px; }}
      .slide-title  {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 29.5px; font-weight: 700; fill: {PALETTE["ink"]}; }}
      .slide-sub    {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 16.2px; font-weight: 400; fill: {PALETTE["ink_muted"]}; }}
      .slide-lead   {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 14.2px; font-weight: 500; fill: {PALETTE["ink_light"]}; }}
      .bcard        {{ fill: #FFFFFF; stroke: {PALETTE["border"]}; stroke-width: 1.2; }}
      .bcard-title  {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 16.8px; font-weight: 700; fill: {PALETTE["ink"]}; }}
      .bcard-text   {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 14.0px; font-weight: 400; fill: {PALETTE["ink_body"]}; }}
      .bcard-sub    {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 13.0px; font-weight: 400; fill: {PALETTE["ink_muted"]}; }}
      .code-chip    {{ font-family: 'SFMono-Regular', Menlo, Consolas, monospace; font-size: 12.6px; font-weight: 600; fill: {PALETTE["ink_body"]}; }}
    </style>
    {render_schematic_markers()}
  </defs>

  <!-- White widescreen canvas + top accent bar -->
  <rect width="{W}" height="{H}" fill="#FFFFFF"/>
  <rect x="0" y="0" width="{W}" height="5" fill="{PALETTE["cstar"]}"/>

  <!-- ================= HEADER (y = 18 .. 110) ================= -->
  <!-- Left Track 11 badge -->
  <rect x="40" y="18" width="338" height="25" rx="12.5" fill="{PALETTE["cstar_soft"]}" stroke="{PALETTE["cstar_border"]}" stroke-width="1.1"/>
  <text class="eyebrow" x="209" y="34.8" text-anchor="middle" fill="{PALETTE["cstar"]}">TRACK 11  &#x00B7;  OPENPROBLEMS SPATIAL HACKATHON</text>

  <!-- Right organizer-status badge -->
  <rect x="788" y="18" width="452" height="25" rx="12.5" fill="{PALETTE["amber_bg"]}" stroke="{PALETTE["amber_border"]}" stroke-width="1.1"/>
  <text class="eyebrow" x="1014" y="34.6" text-anchor="middle" fill="{PALETTE["amber_ink"]}" style="font-size:11.3px;">STATUS: IN PROGRESS (NOT COMPLETE)  &#x00B7;  OPEN FOR TEAMMATES</text>

  <!-- Main Title -->
  <text class="slide-title" x="40" y="74">
    Spatial Perturbation Benchmarking <tspan fill="#94A3B8" font-weight="400">&#x2014;</tspan> <tspan fill="{PALETTE["cstar"]}">Task 1: Spatial Context Transfer</tspan>
  </text>

  <!-- Subtitle + Lead -->
  <text class="slide-sub" x="40" y="100">
    How does a cell type&#x2019;s gene expression shift when placed into a new tissue microenvironment?
  </text>
  <text class="slide-lead" x="1240" y="100" text-anchor="end">
    <tspan font-weight="600" fill="{PALETTE["ink_body"]}">Lead:</tspan> Philipp Sch&#x00E4;fer (Heidelberg Univ. / Saez-Rodriguez Lab)
  </text>

  <!-- ================= CENTER SCHEMATIC STRIP (y = 116 .. 442) ================= -->
  <g transform="translate(40, 116)">
    {strip_body}
  </g>

  <!-- ================= BOTTOM 3 CARDS (y = 458 .. 698, h = 240) ================= -->

  <!-- CARD 1: READY ON DAY 1 (x = 40, w = 376) -->
  <g transform="translate(40, 458)">
    <rect class="bcard" x="0" y="0" width="376" height="240" rx="10"/>
    <path d="M 10,0 L 366,0 A 10,10 0 0 1 376,10 L 376,6 L 0,6 L 0,10 A 10,10 0 0 1 10,0 Z" fill="{PALETTE["src"]}"/>
    <rect x="0" y="0" width="376" height="5" rx="2.5" fill="{PALETTE["src"]}"/>

    <text class="bcard-title" x="18" y="31">Ready on Day 1 <tspan font-weight="500" font-size="13.5px" fill="{PALETTE["src"]}">(Starter Setup)</tspan></text>

    <!-- Bullet 1 -->
    <circle cx="24" cy="55" r="3.5" fill="{PALETTE["src"]}"/>
    <text class="bcard-text" x="36" y="59.5"><tspan font-weight="700">3 spatial atlases on LaminDB</tspan> (22 queries):</text>
    <text class="bcard-sub" x="36" y="80">&#x2022; Mouse Brain (<tspan class="code-chip">MERFISH</tspan>, 140k cells) + 3.4k CI test</text>
    <text class="bcard-sub" x="36" y="100">&#x2022; Ovarian Cancer (<tspan class="code-chip">Xenium 5K</tspan>, 363k cells)</text>
    <text class="bcard-sub" x="36" y="120">&#x2022; Colorectal Cancer (<tspan class="code-chip">CosMx</tspan>, 2.4M cells)</text>

    <!-- Bullet 2 -->
    <circle cx="24" cy="146" r="3.5" fill="{PALETTE["src"]}"/>
    <text class="bcard-text" x="36" y="150.5"><tspan font-weight="700">Initial Task 1 prototype drafted</tspan>:</text>
    <text class="bcard-sub" x="36" y="171">&#x2022; OpenProblems v2 API, data split &amp; 3 metrics</text>
    <text class="bcard-sub" x="36" y="191">&#x2022; 4 linear baselines + 3 GPU spatial models</text>
    <text class="bcard-sub" x="46" y="210">(<tspan class="code-chip">Cellina</tspan>, <tspan class="code-chip">Steamboat</tspan>, <tspan class="code-chip">SpatialProp</tspan>)</text>
  </g>

  <!-- CARD 2: HACKATHON GOALS (x = 434, w = 432) -->
  <g transform="translate(434, 458)">
    <rect class="bcard" x="0" y="0" width="432" height="240" rx="10"/>
    <rect x="0" y="0" width="432" height="5" rx="2.5" fill="{PALETTE["cstar"]}"/>

    <text class="bcard-title" x="18" y="31">What We&#x2019;ll Hack On <tspan font-weight="500" font-size="13.5px" fill="{PALETTE["cstar"]}">(Focused Scope)</tspan></text>

    <!-- Goal 1 -->
    <rect x="18" y="45" width="20" height="20" rx="5" fill="{PALETTE["cstar_soft"]}" stroke="{PALETTE["cstar_border"]}"/>
    <text x="28" y="59.5" text-anchor="middle" font-family="'Helvetica Neue', Arial, sans-serif" font-size="12.5px" font-weight="700" fill="{PALETTE["cstar"]}">1</text>
    <text class="bcard-text" x="46" y="59"><tspan font-weight="700">End-to-end OpenProblems run</tspan> &#x2014; containerize</text>
    <text class="bcard-sub" x="46" y="77">in <tspan class="code-chip">Viash</tspan>/<tspan class="code-chip">Nextflow</tspan> &amp; launch first leaderboard on H100s.</text>

    <!-- Goal 2 -->
    <rect x="18" y="91" width="20" height="20" rx="5" fill="{PALETTE["cstar_soft"]}" stroke="{PALETTE["cstar_border"]}"/>
    <text x="28" y="105.5" text-anchor="middle" font-family="'Helvetica Neue', Arial, sans-serif" font-size="12.5px" font-weight="700" fill="{PALETTE["cstar"]}">2</text>
    <text class="bcard-text" x="46" y="105"><tspan font-weight="700">Controls &amp; spatial sanity checks</tspan> &#x2014; calibrate</text>
    <text class="bcard-sub" x="46" y="123">lower-bound control &amp; neighborhood-permutation null.</text>

    <!-- Goal 3 -->
    <rect x="18" y="137" width="20" height="20" rx="5" fill="{PALETTE["cstar_soft"]}" stroke="{PALETTE["cstar_border"]}"/>
    <text x="28" y="151.5" text-anchor="middle" font-family="'Helvetica Neue', Arial, sans-serif" font-size="12.5px" font-weight="700" fill="{PALETTE["cstar"]}">3</text>
    <text class="bcard-text" x="46" y="151"><tspan font-weight="700">Add 1&#x2013;2 spatial / FM methods</tspan> &#x2014; e.g. <tspan class="code-chip">DisCell</tspan>,</text>
    <text class="bcard-sub" x="46" y="169"><tspan class="code-chip">CONCERT</tspan>, <tspan class="code-chip">MintFlow</tspan>, or a spatial foundation model.</text>

    <!-- Stretch box -->
    <rect x="16" y="183" width="400" height="44" rx="6" fill="{PALETTE["tgt_soft"]}" stroke="{PALETTE["tgt_border"]}" stroke-width="1.0" stroke-dasharray="4 2.5"/>
    <text class="bcard-sub" x="26" y="201.5" style="font-size:12.4px;"><tspan font-weight="700" fill="{PALETTE["tgt"]}">Stretch (Task 2):</tspan> scope data loader &amp; API for CRISPR</text>
    <text class="bcard-sub" x="26" y="218.5" style="font-size:12.4px;">spatial perturbation &amp; bystander data (<tspan class="code-chip" style="font-size:11.8px;">SPAC-seq</tspan>, <tspan class="code-chip" style="font-size:11.8px;">Perturb-FISH</tspan>).</text>
  </g>

  <!-- CARD 3: TEAM & SKILLS (x = 884, w = 356) -->
  <g transform="translate(884, 458)">
    <rect class="bcard" x="0" y="0" width="356" height="240" rx="10"/>
    <rect x="0" y="0" width="356" height="5" rx="2.5" fill="{PALETTE["tgt"]}"/>

    <text class="bcard-title" x="18" y="31">Team &amp; Skills <tspan font-weight="500" font-size="13.5px" fill="{PALETTE["tgt"]}">&#x2014; Join Us!</tspan></text>

    <!-- Participant count callout -->
    <rect x="16" y="44" width="324" height="54" rx="7" fill="{PALETTE["tgt_soft"]}" stroke="{PALETTE["tgt_border"]}" stroke-width="1.15"/>
    <text class="bcard-text" x="178" y="65" text-anchor="middle" font-weight="700" fill="{PALETTE["ink"]}">
      Currently 2 people &#x2192; looking for <tspan fill="{PALETTE["tgt"]}">+3&#x2013;4 more</tspan>
    </text>
    <text class="bcard-sub" x="178" y="85" text-anchor="middle" fill="{PALETTE["ink_muted"]}">
      Target team: <tspan font-weight="700" fill="{PALETTE["ink_body"]}">5&#x2013;6 participants</tspan> (on-site &amp; remote)
    </text>

    <!-- Skills list -->
    <text class="bcard-text" x="18" y="121" font-weight="700">Come join if you know <tspan font-style="italic" font-weight="500" fill="{PALETTE["ink_muted"]}">any one</tspan> of:</text>

    <circle cx="26" cy="142" r="3.5" fill="{PALETTE["tgt"]}"/>
    <text class="bcard-sub" x="38" y="146.5" fill="{PALETTE["ink_body"]}"><tspan class="code-chip">Python</tspan> (<tspan class="code-chip">AnnData</tspan> / <tspan class="code-chip">SpatialData</tspan> / <tspan class="code-chip">scanpy</tspan>)</text>

    <circle cx="26" cy="166" r="3.5" fill="{PALETTE["tgt"]}"/>
    <text class="bcard-sub" x="38" y="170.5" fill="{PALETTE["ink_body"]}"><tspan class="code-chip">PyTorch</tspan>, GNNs, or spatial omics models</text>

    <circle cx="26" cy="190" r="3.5" fill="{PALETTE["tgt"]}"/>
    <text class="bcard-sub" x="38" y="194.5" fill="{PALETTE["ink_body"]}"><tspan class="code-chip">Viash</tspan>, <tspan class="code-chip">Nextflow</tspan>, or <tspan class="code-chip">Docker</tspan> workflows</text>

    <circle cx="26" cy="214" r="3.5" fill="{PALETTE["tgt"]}"/>
    <text class="bcard-sub" x="38" y="218.5" fill="{PALETTE["ink_body"]}">Benchmarking statistics &amp; spatial metrics</text>
  </g>
</svg>
"""


def px_to_in(px: float) -> int:
    """Convert 1280 x 720 slide pixels directly to 13.3333 x 7.5 in EMUs (96 px = 1 in)."""
    return Inches(px / 96.0)


def px_to_pt(px: float) -> int:
    """Convert 1280 x 720 slide pixels to PowerPoint points (1 px = 0.75 pt)."""
    return Pt(px * 0.75)


def add_rounded_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_hex: str,
    border_hex: str | None = None,
    border_pt: float = 1.0,
    radius: float = 0.04,
):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        px_to_in(x),
        px_to_in(y),
        px_to_in(w),
        px_to_in(h),
    )
    shape.adjustments[0] = radius
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill_hex)
    if border_hex:
        shape.line.color.rgb = rgb(border_hex)
        shape.line.width = Pt(border_pt)
    else:
        shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def add_rect(slide, x: float, y: float, w: float, h: float, fill_hex: str):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        px_to_in(x),
        px_to_in(y),
        px_to_in(w),
        px_to_in(h),
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill_hex)
    shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def add_runs(paragraph, spans: list[tuple[str, float, str, bool, bool, str]]):
    """Add styled runs: (text, px_size, hex_color, bold, italic, font_name)."""
    for text, px_size, color_hex, bold, italic, font_name in spans:
        run = paragraph.add_run()
        run.text = text
        run.font.name = font_name
        run.font.size = px_to_pt(px_size)
        run.font.color.rgb = rgb(color_hex)
        run.font.bold = bold
        run.font.italic = italic


def add_textbox(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    paragraphs: list[tuple[list[tuple[str, float, str, bool, bool, str]], PP_ALIGN, float]],
    anchor: MSO_ANCHOR = MSO_ANCHOR.TOP,
):
    tb = slide.shapes.add_textbox(px_to_in(x), px_to_in(y), px_to_in(w), px_to_in(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Pt(0)
    tf.margin_right = Pt(0)
    tf.margin_top = Pt(0)
    tf.margin_bottom = Pt(0)
    tf.vertical_anchor = anchor

    for idx, (spans, align, space_after_pt) in enumerate(paragraphs):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after_pt)
        p.space_before = Pt(0)
        add_runs(p, spans)
    return tb


def build_pptx() -> None:
    """Build native editable 16:9 PowerPoint matching the vector layout 1-to-1."""
    SANS = "Arial"
    MONO = "Courier New"

    prs = Presentation()
    prs.slide_width = Inches(13.333333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank)

    bg = slide.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = rgb("#FFFFFF")

    # Top accent bar
    add_rect(slide, 0, 0, 1280, 5, PALETTE["cstar"])

    # Left Track 11 pill
    p_left = add_rounded_rect(
        slide, 40, 18, 344, 25, PALETTE["cstar_soft"], PALETTE["cstar_border"], border_pt=0.9, radius=0.5
    )
    tf = p_left.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Pt(0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    add_runs(p, [("TRACK 11  ·  OPENPROBLEMS SPATIAL HACKATHON", 11.6, PALETTE["cstar"], True, False, SANS)])

    # Right Status pill
    p_right = add_rounded_rect(
        slide, 816, 18, 424, 25, PALETTE["amber_bg"], PALETTE["amber_border"], border_pt=0.9, radius=0.5
    )
    tf = p_right.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Pt(0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    add_runs(p, [("STATUS: IN PROGRESS (NOT COMPLETE)  ·  OPEN FOR TEAMMATES", 11.4, PALETTE["amber_ink"], True, False, SANS)])

    # Main Title
    add_textbox(
        slide,
        40,
        48,
        1200,
        34,
        [
            (
                [
                    ("Spatial Perturbation Benchmarking ", 28.5, PALETTE["ink"], True, False, SANS),
                    ("— ", 28.5, "#94A3B8", False, False, SANS),
                    ("Task 1: Spatial Context Transfer", 28.5, PALETTE["cstar"], True, False, SANS),
                ],
                PP_ALIGN.LEFT,
                0,
            )
        ],
    )

    # Subtitle + Lead
    add_textbox(
        slide,
        40,
        84,
        790,
        24,
        [
            (
                [
                    (
                        "How does a cell type’s gene expression shift when placed into a new tissue microenvironment?",
                        15.6,
                        PALETTE["ink_muted"],
                        False,
                        False,
                        SANS,
                    )
                ],
                PP_ALIGN.LEFT,
                0,
            )
        ],
    )
    add_textbox(
        slide,
        830,
        85,
        410,
        24,
        [
            (
                [
                    ("Lead: ", 13.8, PALETTE["ink_body"], True, False, SANS),
                    ("Philipp Schäfer (Heidelberg Univ. / Saez-Rodriguez Lab)", 13.8, PALETTE["ink_light"], False, False, SANS),
                ],
                PP_ALIGN.RIGHT,
                0,
            )
        ],
    )

    # Center high-resolution schematic strip (rendered at 3x = 3600 x 978 px)
    slide.shapes.add_picture(
        str(STRIP_PNG),
        px_to_in(40),
        px_to_in(116),
        width=px_to_in(1200),
        height=px_to_in(326),
    )

    # ================= CARD 1: READY ON DAY 1 =================
    c1_x, c_y, c1_w, c_h = 40, 458, 376, 240
    add_rounded_rect(slide, c1_x, c_y, c1_w, c_h, "#FFFFFF", PALETTE["border"], border_pt=1.0, radius=0.04)
    add_rect(slide, c1_x + 2, c_y, c1_w - 4, 5, PALETTE["src"])
    add_textbox(
        slide,
        c1_x + 18,
        c_y + 13,
        c1_w - 32,
        218,
        [
            (
                [
                    ("Ready on Day 1 ", 16.5, PALETTE["ink"], True, False, SANS),
                    ("(Starter Setup)", 13.2, PALETTE["src"], True, False, SANS),
                ],
                PP_ALIGN.LEFT,
                6,
            ),
            (
                [
                    ("• 3 spatial atlases on LaminDB", 13.8, PALETTE["ink_body"], True, False, SANS),
                    (" (22 queries):", 13.8, PALETTE["ink_body"], False, False, SANS),
                ],
                PP_ALIGN.LEFT,
                2.5,
            ),
            (
                [
                    ("   – Mouse Brain (", 12.6, PALETTE["ink_muted"], False, False, SANS),
                    ("MERFISH", 12.0, PALETTE["ink_body"], True, False, MONO),
                    (", 140k cells) + 3.4k CI test", 12.6, PALETTE["ink_muted"], False, False, SANS),
                ],
                PP_ALIGN.LEFT,
                2.0,
            ),
            (
                [
                    ("   – Ovarian Cancer (", 12.6, PALETTE["ink_muted"], False, False, SANS),
                    ("Xenium 5K", 12.0, PALETTE["ink_body"], True, False, MONO),
                    (", 363k cells)", 12.6, PALETTE["ink_muted"], False, False, SANS),
                ],
                PP_ALIGN.LEFT,
                2.0,
            ),
            (
                [
                    ("   – Colorectal Cancer (", 12.6, PALETTE["ink_muted"], False, False, SANS),
                    ("CosMx", 12.0, PALETTE["ink_body"], True, False, MONO),
                    (", 2.4M cells)", 12.6, PALETTE["ink_muted"], False, False, SANS),
                ],
                PP_ALIGN.LEFT,
                6.5,
            ),
            (
                [
                    ("• Initial Task 1 prototype drafted:", 13.8, PALETTE["ink_body"], True, False, SANS),
                ],
                PP_ALIGN.LEFT,
                2.5,
            ),
            (
                [
                    ("   – OpenProblems v2 API, data split & 3 metrics", 12.6, PALETTE["ink_muted"], False, False, SANS),
                ],
                PP_ALIGN.LEFT,
                2.0,
            ),
            (
                [
                    ("   – 4 linear baselines + 3 GPU spatial models", 12.6, PALETTE["ink_muted"], False, False, SANS),
                ],
                PP_ALIGN.LEFT,
                1.5,
            ),
            (
                [
                    ("      (", 12.6, PALETTE["ink_muted"], False, False, SANS),
                    ("Cellina", 12.0, PALETTE["ink_body"], True, False, MONO),
                    (", ", 12.6, PALETTE["ink_muted"], False, False, SANS),
                    ("Steamboat", 12.0, PALETTE["ink_body"], True, False, MONO),
                    (", ", 12.6, PALETTE["ink_muted"], False, False, SANS),
                    ("SpatialProp", 12.0, PALETTE["ink_body"], True, False, MONO),
                    (")", 12.6, PALETTE["ink_muted"], False, False, SANS),
                ],
                PP_ALIGN.LEFT,
                0,
            ),
        ],
    )

    # ================= CARD 2: HACKATHON GOALS =================
    c2_x, c2_w = 434, 432
    add_rounded_rect(slide, c2_x, c_y, c2_w, c_h, "#FFFFFF", PALETTE["border"], border_pt=1.0, radius=0.04)
    add_rect(slide, c2_x + 2, c_y, c2_w - 4, 5, PALETTE["cstar"])
    add_textbox(
        slide,
        c2_x + 18,
        c_y + 13,
        c2_w - 32,
        166,
        [
            (
                [
                    ("What We’ll Hack On ", 16.5, PALETTE["ink"], True, False, SANS),
                    ("(Focused Scope)", 13.2, PALETTE["cstar"], True, False, SANS),
                ],
                PP_ALIGN.LEFT,
                6,
            ),
            (
                [
                    ("1. End-to-end OpenProblems run", 13.6, PALETTE["ink_body"], True, False, SANS),
                    (" — containerize in ", 13.2, PALETTE["ink_muted"], False, False, SANS),
                    ("Viash", 12.0, PALETTE["ink_body"], True, False, MONO),
                    ("/", 13.2, PALETTE["ink_muted"], False, False, SANS),
                    ("Nextflow", 12.0, PALETTE["ink_body"], True, False, MONO),
                    (" & launch first leaderboard on H100s.", 13.0, PALETTE["ink_muted"], False, False, SANS),
                ],
                PP_ALIGN.LEFT,
                5.5,
            ),
            (
                [
                    ("2. Controls & spatial sanity checks", 13.6, PALETTE["ink_body"], True, False, SANS),
                    (" — calibrate lower-bound control & neighborhood-permutation null.", 13.0, PALETTE["ink_muted"], False, False, SANS),
                ],
                PP_ALIGN.LEFT,
                5.5,
            ),
            (
                [
                    ("3. Add 1–2 spatial / FM methods", 13.6, PALETTE["ink_body"], True, False, SANS),
                    (" — e.g. ", 13.0, PALETTE["ink_muted"], False, False, SANS),
                    ("DisCell", 12.0, PALETTE["ink_body"], True, False, MONO),
                    (", ", 13.0, PALETTE["ink_muted"], False, False, SANS),
                    ("CONCERT", 12.0, PALETTE["ink_body"], True, False, MONO),
                    (", ", 13.0, PALETTE["ink_muted"], False, False, SANS),
                    ("MintFlow", 12.0, PALETTE["ink_body"], True, False, MONO),
                    (", or a spatial foundation model.", 13.0, PALETTE["ink_muted"], False, False, SANS),
                ],
                PP_ALIGN.LEFT,
                0,
            ),
        ],
    )

    # Stretch sub-card inside Card 2
    add_rounded_rect(
        slide, c2_x + 16, c_y + 183, c2_w - 32, 44, PALETTE["tgt_soft"], PALETTE["tgt_border"], border_pt=0.9, radius=0.14
    )
    add_textbox(
        slide,
        c2_x + 26,
        c_y + 187,
        c2_w - 52,
        38,
        [
            (
                [
                    ("Stretch (Task 2): ", 12.6, PALETTE["tgt"], True, False, SANS),
                    ("scope data loader & API for CRISPR spatial perturbation & bystander datasets (", 12.4, PALETTE["ink_muted"], False, False, SANS),
                    ("SPAC-seq", 11.6, PALETTE["ink_body"], True, False, MONO),
                    (", ", 12.4, PALETTE["ink_muted"], False, False, SANS),
                    ("Perturb-FISH", 11.6, PALETTE["ink_body"], True, False, MONO),
                    (").", 12.4, PALETTE["ink_muted"], False, False, SANS),
                ],
                PP_ALIGN.LEFT,
                0,
            )
        ],
        anchor=MSO_ANCHOR.MIDDLE,
    )

    # ================= CARD 3: TEAM & SKILLS =================
    c3_x, c3_w = 884, 356
    add_rounded_rect(slide, c3_x, c_y, c3_w, c_h, "#FFFFFF", PALETTE["border"], border_pt=1.0, radius=0.04)
    add_rect(slide, c3_x + 2, c_y, c3_w - 4, 5, PALETTE["tgt"])
    add_textbox(
        slide,
        c3_x + 18,
        c_y + 13,
        c3_w - 32,
        26,
        [
            (
                [
                    ("Team & Skills ", 16.5, PALETTE["ink"], True, False, SANS),
                    ("— Join Us!", 13.2, PALETTE["tgt"], True, False, SANS),
                ],
                PP_ALIGN.LEFT,
                0,
            )
        ],
    )

    # Participant callout box inside Card 3
    add_rounded_rect(
        slide, c3_x + 16, c_y + 44, c3_w - 32, 54, PALETTE["tgt_soft"], PALETTE["tgt_border"], border_pt=1.0, radius=0.14
    )
    add_textbox(
        slide,
        c3_x + 22,
        c_y + 48,
        c3_w - 44,
        46,
        [
            (
                [
                    ("Currently 2 people → looking for ", 13.6, PALETTE["ink"], True, False, SANS),
                    ("+3–4 more", 13.6, PALETTE["tgt"], True, False, SANS),
                ],
                PP_ALIGN.CENTER,
                2,
            ),
            (
                [
                    ("Target team: ", 12.6, PALETTE["ink_muted"], False, False, SANS),
                    ("5–6 participants", 12.6, PALETTE["ink_body"], True, False, SANS),
                    (" (on-site & remote)", 12.6, PALETTE["ink_muted"], False, False, SANS),
                ],
                PP_ALIGN.CENTER,
                0,
            ),
        ],
        anchor=MSO_ANCHOR.MIDDLE,
    )

    # Skills bullets inside Card 3
    add_textbox(
        slide,
        c3_x + 18,
        c_y + 108,
        c3_w - 32,
        122,
        [
            (
                [
                    ("Come join if you know ", 13.6, PALETTE["ink_body"], True, False, SANS),
                    ("any one", 13.6, PALETTE["ink_muted"], False, True, SANS),
                    (" of:", 13.6, PALETTE["ink_body"], True, False, SANS),
                ],
                PP_ALIGN.LEFT,
                5,
            ),
            (
                [
                    ("• ", 13.0, PALETTE["tgt"], True, False, SANS),
                    ("Python", 12.2, PALETTE["ink_body"], True, False, MONO),
                    (" (", 12.8, PALETTE["ink_body"], False, False, SANS),
                    ("AnnData", 12.0, PALETTE["ink_body"], True, False, MONO),
                    (" / ", 12.8, PALETTE["ink_body"], False, False, SANS),
                    ("SpatialData", 12.0, PALETTE["ink_body"], True, False, MONO),
                    (" / ", 12.8, PALETTE["ink_body"], False, False, SANS),
                    ("scanpy", 12.0, PALETTE["ink_body"], True, False, MONO),
                    (")", 12.8, PALETTE["ink_body"], False, False, SANS),
                ],
                PP_ALIGN.LEFT,
                3.5,
            ),
            (
                [
                    ("• ", 13.0, PALETTE["tgt"], True, False, SANS),
                    ("PyTorch", 12.2, PALETTE["ink_body"], True, False, MONO),
                    (", GNNs, or spatial omics models", 12.8, PALETTE["ink_body"], False, False, SANS),
                ],
                PP_ALIGN.LEFT,
                3.5,
            ),
            (
                [
                    ("• ", 13.0, PALETTE["tgt"], True, False, SANS),
                    ("Viash", 12.2, PALETTE["ink_body"], True, False, MONO),
                    (", ", 12.8, PALETTE["ink_body"], False, False, SANS),
                    ("Nextflow", 12.2, PALETTE["ink_body"], True, False, MONO),
                    (", or ", 12.8, PALETTE["ink_body"], False, False, SANS),
                    ("Docker", 12.2, PALETTE["ink_body"], True, False, MONO),
                    (" workflows", 12.8, PALETTE["ink_body"], False, False, SANS),
                ],
                PP_ALIGN.LEFT,
                3.5,
            ),
            (
                [
                    ("• ", 13.0, PALETTE["tgt"], True, False, SANS),
                    ("Benchmarking statistics & spatial metrics", 12.8, PALETTE["ink_body"], False, False, SANS),
                ],
                PP_ALIGN.LEFT,
                0,
            ),
        ],
    )

    prs.save(str(SLIDE_PPTX))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Render standalone schematic strip SVG + 3x PNG for PowerPoint
    STRIP_SVG.write_text(render_strip_svg(), encoding="utf-8")
    subprocess.run(
        ["rsvg-convert", "-w", "3600", "-f", "png", str(STRIP_SVG), "-o", str(STRIP_PNG)],
        check=True,
    )

    # 2. Render full vector slide SVG -> PDF -> high-DPI PNG
    SLIDE_SVG.write_text(render_full_slide_svg(), encoding="utf-8")
    subprocess.run(
        ["rsvg-convert", "-f", "pdf", str(SLIDE_SVG), "-o", str(SLIDE_PDF)],
        check=True,
    )
    subprocess.run(
        ["rsvg-convert", "-w", "2560", "-f", "png", str(SLIDE_SVG), "-o", str(SLIDE_PNG)],
        check=True,
    )

    # 3. Build editable 16:9 PowerPoint (.pptx)
    build_pptx()

    for p in (STRIP_SVG, STRIP_PNG, SLIDE_SVG, SLIDE_PDF, SLIDE_PNG, SLIDE_PPTX):
        print(f"Wrote {p.name:42s} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
