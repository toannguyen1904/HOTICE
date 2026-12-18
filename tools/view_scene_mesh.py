"""Interactive 3D view of a scene's obstacle mesh with start/goal markers and metric rulers.

    python tools/view_scene_mesh.py --mesh_file data/assets/TypiObs/bend/obs.obj
"""
import argparse
import numpy as np
import trimesh

# Scene geometry (must match Cfg / PFConfig in random_obstacle.py & pf_modular.py).
# The exported obs.obj is built by marching cubes with spacing=voxel and NO origin
# offset, so the mesh lives in grid-local coords [0,Lx]x[0,Ly]x[0,Lz]. To overlay
# world-frame start/goal we subtract origin_w.
SCENE_EXTENTS = np.array([3.0, 2.0, 1.5])          # Lx, Ly, Lz
ORIGIN_W = np.array([-0.5, -1.0, 0.0])             # world-space origin of the grid
START_W = np.array([0.0, 0.0, 0.75])               # robot start (world frame)
GOAL_W = np.array([2.0, 0.0, 0.75])                # robot goal  (world frame)


def box_outline(extents, transform=None, color=(40, 40, 40, 255)):
    """A Path3D of the 12 edges of an axis-aligned box with the given extents."""
    lo = np.zeros(3)
    hi = np.asarray(extents, dtype=float)
    # 8 corners
    corners = np.array([
        [lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]],
        [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
        [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]],
        [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]],
    ])
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),   # bottom
        (4, 5), (5, 6), (6, 7), (7, 4),   # top
        (0, 4), (1, 5), (2, 6), (3, 7),   # verticals
    ]
    entities = [trimesh.path.entities.Line(np.array(e)) for e in edges]
    path = trimesh.path.Path3D(entities=entities, vertices=corners)
    if transform is not None:
        path.apply_transform(transform)
    path.colors = np.tile(np.array(color, dtype=np.uint8), (len(entities), 1))
    return path


def marker(center, radius, color):
    """A colored sphere placed at `center`."""
    sph = trimesh.creation.icosphere(subdivisions=3, radius=radius)
    sph.apply_translation(np.asarray(center, dtype=float))
    sph.visual.vertex_colors = np.tile(np.array(color, dtype=np.uint8), (len(sph.vertices), 1))
    return sph


def polylines_path(polylines, color):
    """Bundle a list of (N,3) point arrays into a single colored Path3D."""
    verts, entities = [], []
    for pl in polylines:
        pl = np.asarray(pl, dtype=float)
        entities.append(trimesh.path.entities.Line(np.arange(len(pl)) + len(verts)))
        verts.extend(pl)
    path = trimesh.path.Path3D(entities=entities, vertices=np.array(verts, dtype=float))
    path.colors = np.tile(np.array(color, dtype=np.uint8), (len(entities), 1))
    return path


# Minimal stroke font: each glyph is a list of polylines in a unit cell
# x in [0, 0.6], y in [0, 1]. The viewer cannot render text entities, so
# tick labels are drawn as line geometry.
_GLYPHS = {
    "0": [[(0, 0), (0.6, 0), (0.6, 1), (0, 1), (0, 0)]],
    "1": [[(0.1, 0.8), (0.3, 1), (0.3, 0)]],
    "2": [[(0, 1), (0.6, 1), (0.6, 0.5), (0, 0.5), (0, 0), (0.6, 0)]],
    "3": [[(0, 1), (0.6, 1), (0.6, 0), (0, 0)], [(0.15, 0.5), (0.6, 0.5)]],
    "4": [[(0, 1), (0, 0.5), (0.6, 0.5)], [(0.6, 1), (0.6, 0)]],
    "5": [[(0.6, 1), (0, 1), (0, 0.5), (0.6, 0.5), (0.6, 0), (0, 0)]],
    "6": [[(0.6, 1), (0, 1), (0, 0), (0.6, 0), (0.6, 0.5), (0, 0.5)]],
    "7": [[(0, 1), (0.6, 1), (0.2, 0)]],
    "8": [[(0, 0), (0.6, 0), (0.6, 1), (0, 1), (0, 0)], [(0, 0.5), (0.6, 0.5)]],
    "9": [[(0.6, 0.5), (0, 0.5), (0, 1), (0.6, 1), (0.6, 0), (0, 0)]],
    ".": [[(0.2, 0), (0.36, 0), (0.36, 0.14), (0.2, 0.14), (0.2, 0)]],
    "-": [[(0.05, 0.5), (0.55, 0.5)]],
    "m": [[(0, 0.5), (0, 0)], [(0, 0.42), (0.15, 0.5), (0.3, 0.42), (0.3, 0)],
          [(0.3, 0.42), (0.45, 0.5), (0.6, 0.42), (0.6, 0)]],
    " ": [],
}


def text_polylines(text, origin, right, up, height):
    """Lay out `text` as 3D polylines starting at `origin`, spanning the
    `right`/`up` unit vectors, with the given cap height in metres."""
    origin = np.asarray(origin, dtype=float)
    right = np.asarray(right, dtype=float)
    up = np.asarray(up, dtype=float)
    out, pen = [], 0.0
    for ch in text:
        for stroke in _GLYPHS.get(ch, []):
            pts = np.asarray(stroke, dtype=float) * height
            out.append(origin + np.outer(pts[:, 0] + pen, right) + np.outer(pts[:, 1], up))
        pen += 0.8 * height
    return out


def ruler(length, axis, tick_dir, label_right, label_up, minor, major,
          tick_len, label_height, color, align="center", offset=0.0):
    """Tick-marked ruler along `axis` from 0 to `length`, starting at the origin.

    Ticks stick out along `tick_dir`, doubled in length at every `major` step.
    Labels are drawn just past the major ticks, in the plane spanned by
    `label_right` / `label_up`; pick the two so that right x up points at the
    viewer, otherwise the glyphs come out mirrored. `align` is "center" (text
    straddles the tick, for text running along the ruler) or "end" (text ends
    at the tick, for text running perpendicular to it). `offset` is added to
    every printed value, so the ruler can read out world-frame coordinates
    while the tick geometry itself still runs from local 0 to `length`.
    """
    axis = np.asarray(axis, dtype=float)
    tick_dir = np.asarray(tick_dir, dtype=float)
    label_right = np.asarray(label_right, dtype=float)
    label_up = np.asarray(label_up, dtype=float)
    lines = [[np.zeros(3), axis * length]]

    def add_label(text, at):
        width = 0.8 * label_height * len(text)
        start = at + tick_dir * (tick_len * 2.4)
        start = start - label_right * (0.5 * width if align == "center" else width)
        # Keep the glyph box on the tick side of the ruler: shift it fully back
        # when "up" points at the ruler, and center it when "up" is parallel to it.
        drop = 1.0 if np.dot(label_up, tick_dir) < -1e-9 else 0.5
        start = start - label_up * (drop * label_height)
        lines.extend(text_polylines(text, start, label_right, label_up, label_height))

    # The far end always gets a labeled tick; if it is not itself a major tick,
    # the end label is drawn separately and nearby major labels are suppressed.
    end_text = f"{length + offset:g}m"
    end_is_major = abs(length / major - round(length / major)) < 1e-6
    if np.allclose(np.abs(label_right), np.abs(axis)):
        clear = 0.8 * label_height * len(end_text)   # text runs along the ruler
    else:
        clear = 1.3 * label_height                   # text stacks across it

    n_minor = int(round(length / minor))
    for i in range(n_minor + 1):
        d = i * minor
        is_major = abs(d / major - round(d / major)) < 1e-6
        lines.append([axis * d, axis * d + tick_dir * tick_len * (2.0 if is_major else 1.0)])
        if is_major and d > 1e-9 and (end_is_major or length - d > clear):
            add_label(end_text if abs(d - length) < 1e-6 else f"{d + offset:g}", axis * d)

    if not end_is_major:
        lines.append([axis * length, axis * length + tick_dir * tick_len * 2.0])
        add_label(end_text, axis * length)
    return polylines_path(lines, color)


def ground_grid(extents, spacing, color=(170, 170, 170, 255)):
    """Grid lines on the z=0 plane over [0,Lx] x [0,Ly]."""
    lx, ly = float(extents[0]), float(extents[1])
    lines = []
    for x in np.arange(0.0, lx + 1e-6, spacing):
        lines.append([[x, 0.0, 0.0], [x, ly, 0.0]])
    for y in np.arange(0.0, ly + 1e-6, spacing):
        lines.append([[0.0, y, 0.0], [lx, y, 0.0]])
    return polylines_path(lines, color)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh_file", required=True)
    parser.add_argument("--minor", type=float, default=0.1, help="minor tick spacing [m]")
    parser.add_argument("--major", type=float, default=0.5, help="labeled tick spacing [m]")
    parser.add_argument("--grid", type=float, default=0.5, help="ground grid spacing [m]; 0 disables")
    args = parser.parse_args()
    mesh_file = args.mesh_file
    mesh = trimesh.load(mesh_file, force="mesh")
    print(f"Loaded: {mesh_file}")
    print(f"  Vertices : {len(mesh.vertices)}")
    print(f"  Faces    : {len(mesh.faces)}")
    print(f"  Bounds   : {mesh.bounds.tolist()}")
    print(f"  Size (m) : {mesh.extents.tolist()}")

    axis_length = float(mesh.bounding_box.extents.max())
    axes = trimesh.creation.axis(origin_size=axis_length * 0.01, axis_length=axis_length)

    # Rulers along the three scene edges, so any feature can be measured in metres.
    span = np.maximum(SCENE_EXTENTS, np.maximum(mesh.bounds[1], 0.0))
    tick_len = 0.02 * float(span.max())
    label_h = 0.05 * float(span.max())
    rulers = [
        # X ruler: ticks toward -Y, labels flat on the ground, read from above.
        ruler(span[0], (1, 0, 0), (0, -1, 0), (1, 0, 0), (0, 1, 0), args.minor, args.major,
              tick_len, label_h, (200, 40, 40, 255), offset=ORIGIN_W[0]),
        # Y ruler: ticks toward -X, labels flat on the ground, right-aligned to the ticks.
        ruler(span[1], (0, 1, 0), (-1, 0, 0), (1, 0, 0), (0, 1, 0), args.minor, args.major,
              tick_len, label_h, (40, 160, 40, 255), align="end", offset=ORIGIN_W[1]),
        # Z ruler: ticks toward -X, labels standing in the XZ plane, reading along +X.
        ruler(span[2], (0, 0, 1), (-1, 0, 0), (1, 0, 0), (0, 0, 1), args.minor, args.major,
              tick_len, label_h, (40, 40, 200, 255), align="end", offset=ORIGIN_W[2]),
    ]
    if args.grid > 0:
        rulers.append(ground_grid(span, args.grid))

    # Scene boundary box (grid-local frame: origin at 0, extents = Lx,Ly,Lz).
    boundary = box_outline(SCENE_EXTENTS)

    # Start / goal converted from world frame into the mesh's grid-local frame.
    start_local = START_W - ORIGIN_W
    goal_local = GOAL_W - ORIGIN_W
    print(f"  Start (local): {start_local.tolist()}  Goal (local): {goal_local.tolist()}")
    r = axis_length * 0.03
    start_marker = marker(start_local, r, color=(0, 200, 0, 255))    # green = start
    goal_marker = marker(goal_local, r, color=(200, 0, 0, 255))      # red   = goal

    scene = trimesh.Scene([mesh, axes, boundary, start_marker, goal_marker] + rulers)
    scene.show()
