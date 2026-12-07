#!/usr/bin/env python3
"""Build Track 11 OpenProblems Hackathon overview slide (.pptx, .pdf, .svg, .png).

Structure:
  - Header: Track 11 eyebrow, title, lead, and Task 1 core question (zero team/recruiting badges)
  - Centerpiece: 3 rich Voronoi/Delaunay tissue schematics focused on HOW WE TRAIN & TEST:
      1. Annotated Tissue & Domains (Source vs. Target tissue domains)
      2. Training Split             (Hold out focal cell type in Target domain from model & graph)
      3. Test-Time Context Transfer (Place Source focal cell into focal-pruned Target neighborhood)
  - Bottom 3 clean scientific cards:
      1. Datasets on LaminDB (MERFISH Brain, Xenium Ovarian, CosMx CRC — 22 queries)
      2. Included Models & Metrics (Cellina, Steamboat, SpatialProp + 4 baselines + controls/metrics)
      3. Hackathon Goals (End-to-end OpenProblems leaderboard, more models/checks, CRISPR next step)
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

PALETTE = {
    "ink": "#0F172A",
    "body": "#1E293B",
    "muted": "#64748B",
    "border": "#CBD5E1",
    "border_soft": "#E2E8F0",
    "card_bg": "#F8FAFC",
    "tissue_bg": "#FCFDFE",
    "tissue_border": "#64748B",
    # SCOPE tissue palette
    "teal": "#1A887A",
    "teal_soft": "#E6F5F2",
    "teal_border": "#88CFC4",
    "blue": "#2B6CB0",
    "blue_soft": "#EBF4FF",
    "blue_border": "#90CDF4",
    "orange": "#C86428",
    "orange_soft": "#FFF5EE",
    "orange_border": "#F6AD7B",
    "crimson": "#BE3A4A",
    "crimson_soft": "#FDEEEF",
    "other_a": "#B7C5D3",
    "other_b": "#DDD0BC",
    "other_c": "#D5BEB7",
    "edge": "#A5B2C0",
}


def rgb(hex_str: str) -> RGBColor:
    h = hex_str.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def px_to_in(px: float) -> int:
    return Inches(px / 96.0)


def px_to_pt(px: float) -> int:
    return Pt(px * 0.75)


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
            px = min(max(x + jx, margin * 0.75), width - margin * 0.75)
            py = min(max(y + jy, margin * 0.75), height - margin * 0.75)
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
            if float(np.hypot(pts[u, 0] - pts[v, 0], pts[u, 1] - pts[v, 1])) <= max_dist:
                edge_set.add((u, v))
    return sorted(edge_set)


def compute_voronoi_polygons(coords: list[tuple[float, float]], width: float, height: float) -> list[Polygon]:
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


def build_wide_tissue() -> tuple[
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
    """Build ONE unified widescreen tissue (368 x 186) reused identically across Panels 1, 2, and 3."""
    W_T, H_T = 368.0, 186.0

    def dist(a: tuple[float, float], b: tuple[float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def src_edge_x(y: float) -> float:
        return 140.0 + 14.0 * math.sin((y / H_T - 0.5) * math.pi * 1.15)

    def tgt_edge_x(y: float) -> float:
        return 204.0 + 14.0 * math.sin((y / H_T - 0.5) * math.pi * 1.15)

    curated_n = (96.0, 106.0)
    curated_nprime = (268.0, 92.0)
    curated_removed_cstar = (304.0, 92.0)

    nprime_other_nbrs = [
        (250.0, 62.0),
        (288.0, 64.0),
        (240.0, 108.0),
        (280.0, 122.0),
    ]
    n_nbrs = [
        (64.0, 90.0),
        (68.0, 122.0),
        (100.0, 136.0),
        (126.0, 104.0),
        (94.0, 74.0),
    ]
    extra_held_cstar = [
        (228.0, 52.0),
        (252.0, 152.0),
        (328.0, 142.0),
        (338.0, 62.0),
    ]
    extra_src_cstar = [
        (46.0, 44.0),
        (114.0, 46.0),
        (40.0, 132.0),
    ]
    mid_retained_cstar = [
        (170.0, 58.0),
        (182.0, 144.0),
    ]
    mid_band_bg = [
        (162.0, 24.0),
        (168.0, 92.0),
        (178.0, 118.0),
        (186.0, 168.0),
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
        width=W_T, height=H_T, margin=15.0, spacing=28.5, jitter=3.8, seed=71
    )

    bg_pts: list[tuple[float, float]] = []
    for x, y in raw_pts:
        if x < 120 and y > 152:
            continue
        if x > 202 and y < 32:
            continue
        if any(dist((x, y), cp) < 19.5 for cp in curated_all):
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
    assert src_vor.distance(tgt_vor) >= 8.0

    src_path_d = polygon_to_svg_path(src_vor)
    tgt_path_d = polygon_to_svg_path(tgt_vor)

    full_edges = prune_delaunay_edges(all_coords, max_dist=46.0)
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


def cell_fill_class(kind: str) -> str:
    return {
        "cstar": "cell-cstar",
        "a": "cell-a",
        "b": "cell-b",
        "c": "cell-c",
    }[kind]


def render_schematic_defs() -> str:
    return f"""
      .step-num    {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 13.5px; font-weight: 700; fill: #FFFFFF; }}
      .step-title  {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 17.2px; font-weight: 700; fill: {PALETTE["ink"]}; }}
      .step-cap    {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 13.2px; font-weight: 500; fill: {PALETTE["body"]}; }}
      .badge-txt   {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 11.6px; font-weight: 700; }}
      .flow-lbl    {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 11.8px; font-weight: 600; fill: {PALETTE["muted"]}; }}
      .legend-txt  {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 12.4px; font-weight: 500; fill: {PALETTE["body"]}; }}

      .tissue-frame     {{ fill: {PALETTE["tissue_bg"]}; stroke: {PALETTE["tissue_border"]}; stroke-width: 1.4; }}
      .ctx-src          {{ fill: {PALETTE["blue"]}; fill-opacity: 0.09; stroke: {PALETTE["blue"]}; stroke-width: 1.6; stroke-opacity: 0.88; stroke-linejoin: round; }}
      .ctx-tgt          {{ fill: {PALETTE["orange"]}; fill-opacity: 0.10; stroke: {PALETTE["orange"]}; stroke-width: 1.6; stroke-opacity: 0.88; stroke-linejoin: round; }}
      .ctx-src-soft     {{ fill: {PALETTE["blue"]}; fill-opacity: 0.045; stroke: {PALETTE["blue"]}; stroke-width: 1.15; stroke-opacity: 0.42; stroke-linejoin: round; }}
      .ctx-tgt-soft     {{ fill: {PALETTE["orange"]}; fill-opacity: 0.055; stroke: {PALETTE["orange"]}; stroke-width: 1.15; stroke-opacity: 0.42; stroke-linejoin: round; }}

      .cell             {{ stroke: #FFFFFF; stroke-width: 1.15; }}
      .cell-cstar       {{ fill: {PALETTE["teal"]}; }}
      .cell-a           {{ fill: {PALETTE["other_a"]}; }}
      .cell-b           {{ fill: {PALETTE["other_b"]}; }}
      .cell-c           {{ fill: {PALETTE["other_c"]}; }}
      .muted            {{ opacity: 0.25; }}

      .held-cstar       {{ fill: {PALETTE["teal_soft"]}; stroke: {PALETTE["teal"]}; stroke-width: 1.85; stroke-dasharray: 3.0 2.0; }}
      .held-cstar-muted {{ fill: {PALETTE["teal_soft"]}; stroke: {PALETTE["teal"]}; stroke-width: 1.3; stroke-dasharray: 2.5 1.9; opacity: 0.35; }}
      .removed-cstar    {{ fill: {PALETTE["crimson_soft"]}; stroke: {PALETTE["crimson"]}; stroke-width: 1.5; stroke-dasharray: 2.6 1.9; }}
      .removed-x        {{ fill: none; stroke: {PALETTE["crimson"]}; stroke-width: 1.85; stroke-linecap: round; }}

      .graph-edge       {{ stroke: {PALETTE["edge"]}; stroke-width: 0.95; stroke-opacity: 0.46; }}
      .graph-edge-muted {{ stroke: {PALETTE["edge"]}; stroke-width: 0.75; stroke-opacity: 0.16; }}
      .edge-src         {{ stroke: {PALETTE["blue"]}; stroke-width: 1.8; stroke-opacity: 0.88; }}
      .edge-tgt         {{ stroke: {PALETTE["orange"]}; stroke-width: 1.8; stroke-opacity: 0.88; }}
      .edge-removed     {{ stroke: {PALETTE["crimson"]}; stroke-width: 1.35; stroke-dasharray: 2.6 2.4; stroke-opacity: 0.80; }}

      .nbhd-src         {{ fill: {PALETTE["blue"]}; fill-opacity: 0.07; stroke: {PALETTE["blue"]}; stroke-width: 1.9; stroke-dasharray: 5.5 3.6; }}
      .nbhd-tgt         {{ fill: {PALETTE["orange"]}; fill-opacity: 0.08; stroke: {PALETTE["orange"]}; stroke-width: 1.9; stroke-dasharray: 5.5 3.6; }}
      .query-n          {{ fill: {PALETTE["teal"]}; stroke: {PALETTE["blue"]}; stroke-width: 2.7; }}
      .query-nprime     {{ fill: #FFFFFF; stroke: {PALETTE["orange"]}; stroke-width: 2.7; }}
      .transfer-arrow   {{ fill: none; stroke: {PALETTE["ink"]}; stroke-width: 2.3; marker-end: url(#arr-dark); }}
    """


def render_schematic_markers() -> str:
    return f"""
    <marker id="arr-mid" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 1,1.5 L 9,5 L 1,8.5 Z" fill="#94A3B8"/>
    </marker>
    <marker id="arr-dark" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.8" markerHeight="6.8" orient="auto">
      <path d="M 0.8,1.2 L 9.2,5 L 0.8,8.8 Z" fill="{PALETTE["ink"]}"/>
    </marker>
    <clipPath id="clip-wide-tissue"><rect x="0" y="0" width="368" height="186" rx="7"/></clipPath>
    """


def render_schematic_body() -> str:
    """Render 3 rich Voronoi/Delaunay tissue panels (1200 x 292 px) focused on Train & Test."""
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
    ) = build_wide_tissue()

    held_set = {c.idx for c in cells if c.kind == "cstar" and c.context == "tgt"}
    train_set = {c.idx for c in cells if c.idx not in held_set}
    train_edges = [(u, v) for (u, v) in full_edges if u in train_set and v in train_set]

    a_edges_svg = "\n          ".join(
        f'<line class="graph-edge" x1="{cells[u].x}" y1="{cells[u].y}" x2="{cells[v].x}" y2="{cells[v].y}"/>'
        for u, v in full_edges
    )
    a_cells_svg = "\n          ".join(
        f'<circle class="cell {cell_fill_class(c.kind)}" cx="{c.x}" cy="{c.y}" r="5.6"/>'
        for c in cells
    )

    b_edges_svg = "\n          ".join(
        f'<line class="graph-edge" x1="{cells[u].x}" y1="{cells[u].y}" x2="{cells[v].x}" y2="{cells[v].y}"/>'
        for u, v in train_edges
    )
    b_cells_svg = "\n          ".join(
        (
            f'<circle class="held-cstar" cx="{c.x}" cy="{c.y}" r="6.2"/>'
            if c.idx in held_set
            else f'<circle class="cell {cell_fill_class(c.kind)}" cx="{c.x}" cy="{c.y}" r="5.6"/>'
        )
        for c in cells
    )
    b_callout_cell = cells[nprime_removed[0]]

    c_n = cells[idx_n]
    c_np = cells[idx_nprime]
    r_nn = max(math.hypot(cells[j].x - c_n.x, cells[j].y - c_n.y) for j in n_neighbors) + 9.5
    r_nnp = max(math.hypot(cells[j].x - c_np.x, cells[j].y - c_np.y) for j in (nprime_kept + nprime_removed)) + 9.5
    active_c_set = {idx_n, idx_nprime} | set(n_neighbors) | set(nprime_kept) | set(nprime_removed)

    c_bg_edges_svg = "\n          ".join(
        f'<line class="graph-edge-muted" x1="{cells[u].x}" y1="{cells[u].y}" x2="{cells[v].x}" y2="{cells[v].y}"/>'
        for u, v in train_edges
    )
    c_bg_cells_svg = "\n          ".join(
        (
            f'<circle class="held-cstar-muted" cx="{c.x}" cy="{c.y}" r="5.4"/>'
            if c.idx in held_set
            else f'<circle class="cell {cell_fill_class(c.kind)} muted" cx="{c.x}" cy="{c.y}" r="5.1"/>'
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
        f'<circle class="cell {cell_fill_class(cells[j].kind)}" cx="{cells[j].x}" cy="{cells[j].y}" r="5.7"/>'
        for j in sorted(set(n_neighbors) | set(nprime_kept))
    )

    rem_c = cells[nprime_removed[0]]
    d_x = 3.8
    c_removed_svg = (
        f'<circle class="removed-cstar" cx="{rem_c.x}" cy="{rem_c.y}" r="6.4"/>\n          '
        f'<path class="removed-x" d="M {rem_c.x - d_x:.1f},{rem_c.y - d_x:.1f} L {rem_c.x + d_x:.1f},{rem_c.y + d_x:.1f} '
        f'M {rem_c.x + d_x:.1f},{rem_c.y - d_x:.1f} L {rem_c.x - d_x:.1f},{rem_c.y + d_x:.1f}"/>'
    )

    dx_tr = c_np.x - c_n.x
    dy_tr = c_np.y - c_n.y
    dist_tr = math.hypot(dx_tr, dy_tr)
    ux, uy = dx_tr / dist_tr, dy_tr / dist_tr
    arr_x0, arr_y0 = c_n.x + ux * 14.0, c_n.y + uy * 14.0
    arr_x1, arr_y1 = c_np.x - ux * 15.0, c_np.y - uy * 15.0
    mid_x = (arr_x0 + arr_x1) / 2.0 + uy * 15.0
    mid_y = (arr_y0 + arr_y1) / 2.0 - ux * 15.0

    x1, x2, x3 = 0, 416, 832
    box_y = 34

    return f"""
    <!-- ================= PANEL 1: ANNOTATED TISSUE ================= -->
    <g transform="translate({x1}, 0)">
      <circle cx="13" cy="14" r="12" fill="{PALETTE["teal"]}"/>
      <text class="step-num" x="13" y="18.8" text-anchor="middle">1</text>
      <text class="step-title" x="33" y="19.5">Annotated Tissue &amp; Domains</text>

      <g transform="translate(0, {box_y})">
        <g clip-path="url(#clip-wide-tissue)">
          <rect width="368" height="186" fill="{PALETTE["tissue_bg"]}"/>
          <path class="ctx-src" d="{src_path_d}"/>
          <path class="ctx-tgt" d="{tgt_path_d}"/>
          <g>{a_edges_svg}</g>
          <g>{a_cells_svg}</g>
        </g>
        <rect class="tissue-frame" width="368" height="186" rx="7" fill="none" style="fill:none"/>

        <rect x="8" y="157" width="102" height="21" rx="4.5" fill="#FFFFFF" fill-opacity="0.95" stroke="{PALETTE["blue"]}" stroke-width="1.15"/>
        <text class="badge-txt" x="59" y="171.8" text-anchor="middle" fill="{PALETTE["blue"]}">Source domain</text>

        <rect x="258" y="8" width="102" height="21" rx="4.5" fill="#FFFFFF" fill-opacity="0.95" stroke="{PALETTE["orange"]}" stroke-width="1.15"/>
        <text class="badge-txt" x="309" y="22.8" text-anchor="middle" fill="{PALETTE["orange"]}">Target domain</text>
      </g>

      <text class="step-cap" x="184" y="242" text-anchor="middle">e.g. Thalamus &#x2192; Isocortex; Mucosa &#x2192; Tumor</text>
    </g>

    <!-- Connector 1 -> 2 -->
    <line x1="377" y1="127" x2="405" y2="127" stroke="#94A3B8" stroke-width="2.1" marker-end="url(#arr-mid)"/>

    <!-- ================= PANEL 2: TRAINING SPLIT ================= -->
    <g transform="translate({x2}, 0)">
      <circle cx="13" cy="14" r="12" fill="{PALETTE["teal"]}"/>
      <text class="step-num" x="13" y="18.8" text-anchor="middle">2</text>
      <text class="step-title" x="33" y="19.5">Training Split (Domain Hold-Out)</text>

      <g transform="translate(0, {box_y})">
        <g clip-path="url(#clip-wide-tissue)">
          <rect width="368" height="186" fill="{PALETTE["tissue_bg"]}"/>
          <path class="ctx-src" d="{src_path_d}"/>
          <path class="ctx-tgt" d="{tgt_path_d}"/>
          <g>{b_edges_svg}</g>
          <g>{b_cells_svg}</g>
        </g>
        <rect class="tissue-frame" width="368" height="186" rx="7" fill="none" style="fill:none"/>

        <rect x="8" y="157" width="102" height="21" rx="4.5" fill="#FFFFFF" fill-opacity="0.95" stroke="{PALETTE["blue"]}" stroke-width="1.15"/>
        <text class="badge-txt" x="59" y="171.8" text-anchor="middle" fill="{PALETTE["blue"]}">Source domain</text>

        <line x1="{b_callout_cell.x:.1f}" y1="{b_callout_cell.y - 7.0:.1f}" x2="304" y2="30" stroke="{PALETTE["teal"]}" stroke-width="1.3"/>
        <rect x="218" y="8" width="142" height="22" rx="4.5" fill="#FFFFFF" fill-opacity="0.96" stroke="{PALETTE["teal"]}" stroke-width="1.15"/>
        <text class="badge-txt" x="289" y="23" text-anchor="middle" fill="{PALETTE["teal"]}">Held out in Target</text>
      </g>

      <text class="step-cap" x="184" y="242" text-anchor="middle">Exclude Target focal cells from graph &amp; fit model</text>
    </g>

    <!-- Connector 2 -> 3 -->
    <text class="flow-lbl" x="808" y="116" text-anchor="middle" style="font-size:10.6px;">fit model</text>
    <line x1="793" y1="127" x2="821" y2="127" stroke="#94A3B8" stroke-width="2.1" marker-end="url(#arr-mid)"/>

    <!-- ================= PANEL 3: TEST-TIME NEIGHBORHOOD TRANSFER ================= -->
    <g transform="translate({x3}, 0)">
      <circle cx="13" cy="14" r="12" fill="{PALETTE["teal"]}"/>
      <text class="step-num" x="13" y="18.8" text-anchor="middle">3</text>
      <text class="step-title" x="33" y="19.5">Test-Time Context Transfer</text>

      <g transform="translate(0, {box_y})">
        <g clip-path="url(#clip-wide-tissue)">
          <rect width="368" height="186" fill="{PALETTE["tissue_bg"]}"/>
          <path class="ctx-src-soft" d="{src_path_d}"/>
          <path class="ctx-tgt-soft" d="{tgt_path_d}"/>
          <g>{c_bg_edges_svg}{c_bg_cells_svg}</g>

          <circle class="nbhd-src" cx="{c_n.x}" cy="{c_n.y}" r="{r_nn:.1f}"/>
          <circle class="nbhd-tgt" cx="{c_np.x}" cy="{c_np.y}" r="{r_nnp:.1f}"/>
          <g>{c_src_edges_svg}{c_tgt_edges_svg}{c_removed_edges_svg}</g>
          <g>{c_active_neighbors_svg}{c_removed_svg}</g>

          <circle class="query-n" cx="{c_n.x}" cy="{c_n.y}" r="7.0"/>
          <circle class="query-nprime" cx="{c_np.x}" cy="{c_np.y}" r="7.0"/>
          <path class="transfer-arrow" d="M {arr_x0:.1f},{arr_y0:.1f} Q {mid_x:.1f},{mid_y:.1f} {arr_x1:.1f},{arr_y1:.1f}"/>
        </g>
        <rect class="tissue-frame" width="368" height="186" rx="7" fill="none" style="fill:none"/>

        <line x1="{c_n.x - 4.0:.1f}" y1="{c_n.y + 7.5:.1f}" x2="65" y2="157" stroke="{PALETTE["blue"]}" stroke-width="1.2"/>
        <rect x="8" y="157" width="114" height="21" rx="4.5" fill="#FFFFFF" fill-opacity="0.96" stroke="{PALETTE["blue"]}" stroke-width="1.1"/>
        <text class="badge-txt" x="65" y="171.8" text-anchor="middle" fill="{PALETTE["blue"]}">Source focal cell</text>

        <line x1="{rem_c.x:.1f}" y1="{rem_c.y - 7.0:.1f}" x2="304" y2="30" stroke="{PALETTE["crimson"]}" stroke-width="1.25"/>
        <rect x="204" y="8" width="156" height="22" rx="4.5" fill="#FFFFFF" fill-opacity="0.96" stroke="{PALETTE["crimson"]}" stroke-width="1.1"/>
        <text class="badge-txt" x="282" y="23" text-anchor="middle" fill="{PALETTE["crimson"]}">Focal neighbor pruned</text>
      </g>

      <text class="step-cap" x="184" y="242" text-anchor="middle">Predict expression in focal-free Target neighborhood</text>
    </g>

    <!-- ================= COMPACT 4-ITEM LEGEND BAR ================= -->
    <g transform="translate(150, 258)">
      <rect x="0" y="0" width="900" height="30" rx="15" fill="{PALETTE["card_bg"]}" stroke="{PALETTE["border_soft"]}" stroke-width="1.1"/>

      <g transform="translate(46, 15)">
        <circle class="cell cell-cstar" cx="0" cy="0" r="5.6"/>
        <text class="legend-txt" x="12" y="4.5">Focal cell type</text>
      </g>

      <g transform="translate(230, 15)">
        <circle class="cell cell-a" cx="0" cy="0" r="4.8"/>
        <circle class="cell cell-b" cx="12" cy="0" r="4.8"/>
        <circle class="cell cell-c" cx="24" cy="0" r="4.8"/>
        <text class="legend-txt" x="36" y="4.5">Other cell types</text>
      </g>

      <g transform="translate(442, 15)">
        <circle class="held-cstar" cx="0" cy="0" r="5.6"/>
        <text class="legend-txt" x="12" y="4.5">Held-out focal cell (Target)</text>
      </g>

      <g transform="translate(688, 15)">
        <circle class="removed-cstar" cx="0" cy="0" r="5.6"/>
        <path class="removed-x" d="M -3.4,-3.4 L 3.4,3.4 M 3.4,-3.4 L -3.4,3.4"/>
        <text class="legend-txt" x="12" y="4.5">Pruned focal neighbor</text>
      </g>
    </g>
    """


def render_strip_svg() -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="292" viewBox="0 0 1200 292">
  <defs>
    <style>{render_schematic_defs()}</style>
    {render_schematic_markers()}
  </defs>
  {render_schematic_body()}
</svg>
"""


def render_full_slide_svg() -> str:
    W, H = 1280, 720
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <title>Track 11: Spatial Perturbation Benchmarking — OpenProblems Hackathon Overview</title>
  <defs>
    <style>
      {render_schematic_defs()}
      .eyebrow   {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 12.5px; font-weight: 700; letter-spacing: 0.8px; fill: {PALETTE["teal"]}; }}
      .lead      {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 14.0px; font-weight: 500; fill: {PALETTE["muted"]}; }}
      .title     {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 33.5px; font-weight: 700; fill: {PALETTE["ink"]}; }}
      .question  {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 18px; font-weight: 400; fill: {PALETTE["body"]}; }}
      .col-card  {{ fill: {PALETTE["card_bg"]}; stroke: {PALETTE["border_soft"]}; stroke-width: 1.2; }}
      .col-head  {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 17.8px; font-weight: 700; fill: {PALETTE["ink"]}; }}
      .item      {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 13.8px; font-weight: 400; fill: {PALETTE["body"]}; }}
      .item-sub  {{ font-family: 'Helvetica Neue', Arial, sans-serif; font-size: 12.8px; font-weight: 400; fill: {PALETTE["muted"]}; }}
    </style>
    {render_schematic_markers()}
  </defs>

  <rect width="{W}" height="{H}" fill="#FFFFFF"/>
  <rect x="0" y="0" width="{W}" height="5" fill="{PALETTE["teal"]}"/>

  <!-- ================= HEADER ================= -->
  <text class="eyebrow" x="40" y="36">TRACK 11  &#x00B7;  OPENPROBLEMS SPATIAL HACKATHON</text>
  <text class="lead" x="1240" y="36" text-anchor="end">Philipp S. L. Sch&#x00E4;fer (Heidelberg University Hospital / EMBL-EBI)</text>

  <text class="title" x="40" y="78">Spatial Perturbation Benchmarking</text>
  <text class="question" x="40" y="108">
    <tspan font-weight="700" fill="{PALETTE["teal"]}">Task 1 (Context Transfer):</tspan> How does a cell change when placed into a new tissue microenvironment?
  </text>

  <!-- ================= 3-PANEL TISSUE SCHEMATIC (y = 132 .. 424) ================= -->
  <g transform="translate(40, 132)">
    {render_schematic_body()}
  </g>

  <!-- ================= 3 SCIENTIFIC CARDS (y = 450 .. 668, h = 218) ================= -->
  <!-- Card widths: 364 + 20 + 432 + 20 + 364 = 1200 -->

  <!-- CARD 1: DATASETS ON LAMINDB (x = 40, w = 364) -->
  <g transform="translate(40, 450)">
    <rect class="col-card" width="364" height="218" rx="11"/>
    <rect x="0" y="0" width="364" height="5" rx="2.5" fill="{PALETTE["blue"]}"/>

    <text class="col-head" x="22" y="38">Datasets on LaminDB</text>

    <circle cx="26" cy="78" r="3.6" fill="{PALETTE["blue"]}"/>
    <text class="item" x="39" y="82.5"><tspan font-weight="700">Mouse Whole Brain</tspan> (MERFISH, 140k cells)</text>

    <circle cx="26" cy="124" r="3.6" fill="{PALETTE["blue"]}"/>
    <text class="item" x="39" y="128.5"><tspan font-weight="700">Ovarian Cancer</tspan> (Xenium 5K, 363k cells)</text>

    <circle cx="26" cy="170" r="3.6" fill="{PALETTE["blue"]}"/>
    <text class="item" x="39" y="174.5"><tspan font-weight="700">Colorectal Cancer</tspan> (CosMx, 2.4M cells)</text>
  </g>

  <!-- CARD 2: INCLUDED MODELS & METRICS (x = 424, w = 432) -->
  <g transform="translate(424, 450)">
    <rect class="col-card" width="432" height="218" rx="11"/>
    <rect x="0" y="0" width="432" height="5" rx="2.5" fill="{PALETTE["teal"]}"/>

    <text class="col-head" x="22" y="38">Included Models &amp; Metrics</text>

    <circle cx="26" cy="74" r="3.6" fill="{PALETTE["teal"]}"/>
    <text class="item" x="39" y="78.5"><tspan font-weight="700">ML Models:</tspan> Cellina, Steamboat, SpatialProp</text>

    <circle cx="26" cy="110" r="3.6" fill="{PALETTE["teal"]}"/>
    <text class="item" x="39" y="114.5"><tspan font-weight="700">Baselines:</tspan> Mean shift, Cell-type mean shift, Ridge regression</text>

    <circle cx="26" cy="146" r="3.6" fill="{PALETTE["teal"]}"/>
    <text class="item" x="39" y="150.5"><tspan font-weight="700">Controls:</tspan> Technical duplicate &amp; No change</text>

    <circle cx="26" cy="182" r="3.6" fill="{PALETTE["teal"]}"/>
    <text class="item" x="39" y="186.5"><tspan font-weight="700">Metrics:</tspan> Energy Distance, MSE, Pearson &#x0394;</text>
  </g>

  <!-- CARD 3: HACKATHON PLAN (x = 876, w = 364) -->
  <g transform="translate(876, 450)">
    <rect class="col-card" width="364" height="218" rx="11"/>
    <rect x="0" y="0" width="364" height="5" rx="2.5" fill="{PALETTE["orange"]}"/>

    <text class="col-head" x="22" y="38">Hackathon Plan</text>

    <circle cx="26" cy="72" r="3.6" fill="{PALETTE["orange"]}"/>
    <text class="item" x="39" y="76.5">Run <tspan font-weight="700">end-to-end OpenProblems</tspan></text>
    <text class="item-sub" x="39" y="96">workflow (Viash / Nextflow) &amp; first leaderboard</text>

    <circle cx="26" cy="130" r="3.6" fill="{PALETTE["orange"]}"/>
    <text class="item" x="39" y="134.5">Finalize <tspan font-weight="700">control scaling &amp; sanity checks</tspan></text>
    <text class="item-sub" x="39" y="154">&amp; onboard additional spatial models</text>

    <circle cx="26" cy="186" r="3.6" fill="{PALETTE["orange"]}"/>
    <text class="item" x="39" y="190.5"><tspan font-weight="700" fill="{PALETTE["orange"]}">Next:</tspan> CRISPR spatial perturbations (SPAC-seq)</text>
  </g>
</svg>
"""


def add_rounded_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_hex: str,
    border_hex: str | None = None,
    border_pt: float = 1.0,
    radius: float = 0.05,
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
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Pt(0)
    tf.vertical_anchor = anchor
    for idx, (spans, align, space_after_pt) in enumerate(paragraphs):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after_pt)
        p.space_before = Pt(0)
        add_runs(p, spans)
    return tb


def build_pptx() -> None:
    SANS = "Arial"
    prs = Presentation()
    prs.slide_width = Inches(13.333333)
    prs.slide_height = Inches(7.5)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    bg = slide.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = rgb("#FFFFFF")

    add_rect(slide, 0, 0, 1280, 5, PALETTE["teal"])

    add_textbox(
        slide,
        40,
        20,
        560,
        22,
        [([("TRACK 11  ·  OPENPROBLEMS SPATIAL HACKATHON", 12.5, PALETTE["teal"], True, False, SANS)], PP_ALIGN.LEFT, 0)],
    )
    add_textbox(
        slide,
        640,
        20,
        600,
        22,
        [([("Philipp S. L. Schäfer (Heidelberg University Hospital / EMBL-EBI)", 13.8, PALETTE["muted"], False, False, SANS)], PP_ALIGN.RIGHT, 0)],
    )

    add_textbox(
        slide,
        40,
        47,
        1200,
        42,
        [([("Spatial Perturbation Benchmarking", 33.0, PALETTE["ink"], True, False, SANS)], PP_ALIGN.LEFT, 0)],
    )
    add_textbox(
        slide,
        40,
        90,
        1200,
        28,
        [
            (
                [
                    ("Task 1 (Context Transfer): ", 18.0, PALETTE["teal"], True, False, SANS),
                    ("How does a cell change when placed into a new tissue microenvironment?", 18.0, PALETTE["body"], False, False, SANS),
                ],
                PP_ALIGN.LEFT,
                0,
            )
        ],
    )

    # 3-panel Voronoi/Delaunay tissue schematic strip
    slide.shapes.add_picture(
        str(STRIP_PNG),
        px_to_in(40),
        px_to_in(132),
        width=px_to_in(1200),
        height=px_to_in(292),
    )

    cy, ch = 450, 218

    # ================= CARD 1: DATASETS ON LAMINDB (x = 40, w = 364) =================
    c1_x, c1_w = 40, 364
    add_rounded_rect(slide, c1_x, cy, c1_w, ch, PALETTE["card_bg"], PALETTE["border_soft"], border_pt=1.0, radius=0.05)
    add_rect(slide, c1_x + 2, cy, c1_w - 4, 5, PALETTE["blue"])
    add_textbox(
        slide,
        c1_x + 22,
        cy + 18,
        c1_w - 38,
        186,
        [
            ([("Datasets on LaminDB", 17.8, PALETTE["ink"], True, False, SANS)], PP_ALIGN.LEFT, 16),
            (
                [
                    ("• ", 13.8, PALETTE["blue"], True, False, SANS),
                    ("Mouse Whole Brain", 13.8, PALETTE["body"], True, False, SANS),
                    (" (MERFISH, 140k cells)", 13.8, PALETTE["body"], False, False, SANS),
                ],
                PP_ALIGN.LEFT,
                16,
            ),
            (
                [
                    ("• ", 13.8, PALETTE["blue"], True, False, SANS),
                    ("Ovarian Cancer", 13.8, PALETTE["body"], True, False, SANS),
                    (" (Xenium 5K, 363k cells)", 13.8, PALETTE["body"], False, False, SANS),
                ],
                PP_ALIGN.LEFT,
                16,
            ),
            (
                [
                    ("• ", 13.8, PALETTE["blue"], True, False, SANS),
                    ("Colorectal Cancer", 13.8, PALETTE["body"], True, False, SANS),
                    (" (CosMx, 2.4M cells)", 13.8, PALETTE["body"], False, False, SANS),
                ],
                PP_ALIGN.LEFT,
                0,
            ),
        ],
    )

    # ================= CARD 2: INCLUDED MODELS & METRICS (x = 424, w = 432) =================
    c2_x, c2_w = 424, 432
    add_rounded_rect(slide, c2_x, cy, c2_w, ch, PALETTE["card_bg"], PALETTE["border_soft"], border_pt=1.0, radius=0.05)
    add_rect(slide, c2_x + 2, cy, c2_w - 4, 5, PALETTE["teal"])
    add_textbox(
        slide,
        c2_x + 22,
        cy + 18,
        c2_w - 36,
        186,
        [
            ([("Included Models & Metrics", 17.8, PALETTE["ink"], True, False, SANS)], PP_ALIGN.LEFT, 13),
            (
                [
                    ("• ", 13.6, PALETTE["teal"], True, False, SANS),
                    ("ML Models: ", 13.6, PALETTE["body"], True, False, SANS),
                    ("Cellina, Steamboat, SpatialProp", 13.6, PALETTE["body"], False, False, SANS),
                ],
                PP_ALIGN.LEFT,
                12,
            ),
            (
                [
                    ("• ", 13.6, PALETTE["teal"], True, False, SANS),
                    ("Baselines: ", 13.6, PALETTE["body"], True, False, SANS),
                    ("Mean shift, Cell-type mean shift, Ridge regression", 13.4, PALETTE["body"], False, False, SANS),
                ],
                PP_ALIGN.LEFT,
                12,
            ),
            (
                [
                    ("• ", 13.6, PALETTE["teal"], True, False, SANS),
                    ("Controls: ", 13.6, PALETTE["body"], True, False, SANS),
                    ("Technical duplicate & No change", 13.6, PALETTE["body"], False, False, SANS),
                ],
                PP_ALIGN.LEFT,
                12,
            ),
            (
                [
                    ("• ", 13.6, PALETTE["teal"], True, False, SANS),
                    ("Metrics: ", 13.6, PALETTE["body"], True, False, SANS),
                    ("Energy Distance, MSE, Pearson Δ", 13.6, PALETTE["body"], False, False, SANS),
                ],
                PP_ALIGN.LEFT,
                0,
            ),
        ],
    )

    # ================= CARD 3: HACKATHON PLAN (x = 876, w = 364) =================
    c3_x, c3_w = 876, 364
    add_rounded_rect(slide, c3_x, cy, c3_w, ch, PALETTE["card_bg"], PALETTE["border_soft"], border_pt=1.0, radius=0.05)
    add_rect(slide, c3_x + 2, cy, c3_w - 4, 5, PALETTE["orange"])
    add_textbox(
        slide,
        c3_x + 22,
        cy + 18,
        c3_w - 36,
        186,
        [
            ([("Hackathon Plan", 17.8, PALETTE["ink"], True, False, SANS)], PP_ALIGN.LEFT, 12),
            (
                [
                    ("• Run ", 13.8, PALETTE["body"], False, False, SANS),
                    ("end-to-end OpenProblems", 13.8, PALETTE["body"], True, False, SANS),
                ],
                PP_ALIGN.LEFT,
                2,
            ),
            (
                [("   workflow (Viash / Nextflow) & first leaderboard", 12.6, PALETTE["muted"], False, False, SANS)],
                PP_ALIGN.LEFT,
                12,
            ),
            (
                [
                    ("• Finalize ", 13.8, PALETTE["body"], False, False, SANS),
                    ("control scaling & sanity checks", 13.8, PALETTE["body"], True, False, SANS),
                ],
                PP_ALIGN.LEFT,
                2,
            ),
            (
                [("   & onboard additional spatial models", 12.6, PALETTE["muted"], False, False, SANS)],
                PP_ALIGN.LEFT,
                13,
            ),
            (
                [
                    ("• ", 13.8, PALETTE["orange"], True, False, SANS),
                    ("Next: ", 13.8, PALETTE["orange"], True, False, SANS),
                    ("CRISPR spatial perturbations (SPAC-seq)", 13.6, PALETTE["body"], False, False, SANS),
                ],
                PP_ALIGN.LEFT,
                0,
            ),
        ],
    )

    prs.save(str(SLIDE_PPTX))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    STRIP_SVG.write_text(render_strip_svg(), encoding="utf-8")
    subprocess.run(
        ["rsvg-convert", "-w", "3600", "-f", "png", str(STRIP_SVG), "-o", str(STRIP_PNG)],
        check=True,
    )

    SLIDE_SVG.write_text(render_full_slide_svg(), encoding="utf-8")
    subprocess.run(
        ["rsvg-convert", "-f", "pdf", str(SLIDE_SVG), "-o", str(SLIDE_PDF)],
        check=True,
    )
    subprocess.run(
        ["rsvg-convert", "-w", "2560", "-f", "png", str(SLIDE_SVG), "-o", str(SLIDE_PNG)],
        check=True,
    )

    build_pptx()

    for p in (STRIP_SVG, STRIP_PNG, SLIDE_SVG, SLIDE_PDF, SLIDE_PNG, SLIDE_PPTX):
        print(f"Wrote {p.name:42s} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
