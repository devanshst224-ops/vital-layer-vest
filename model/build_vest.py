"""
Vital Layer v1 - parametric 3D model of the athlete vitals vest.

Builds every part from simple math (no CAD program needed) and exports:
  vest.glb  - colored model, one node per part (used by the web viewer)
  vest.stl  - single mesh, renders directly on GitHub

Axes (glTF convention): X = athlete's left/right, Y = up, Z = forward (front of chest).
Units: meters.

Run:  pip install trimesh numpy
      python model/build_vest.py
"""
import os
import numpy as np
import trimesh

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- torso shape
H = 0.56           # hem (y=0) to top of shoulder
Z_ARM = 0.36       # armhole starts here
Z_NECK_FRONT = 0.43
Z_NECK_BACK = 0.51
EXP = 2.6          # superellipse exponent (2 = ellipse, higher = boxier)


def half_width(y):
    """Lateral half-width a(y): waist -> chest -> narrows to shoulders."""
    t = y / H
    return 0.150 + 0.025 * np.sin(np.pi * np.clip(t / 0.7, 0, 1)) - 0.035 * np.clip((t - 0.75) / 0.25, 0, 1)


def half_depth(y):
    """Front-to-back half-depth b(y): closes to ~0 at the shoulder seam."""
    t = y / H
    base = 0.105 + 0.015 * np.sin(np.pi * np.clip(t / 0.7, 0, 1))
    close = np.clip((t - 0.80) / 0.20, 0, 1)
    return base * (1 - 0.62 * close ** 1.5)


def surf(theta, y, off=0.0):
    """Point on the torso surface. theta=0 is the chest center, pi/2 the left side."""
    a, b = half_width(y), half_depth(y)
    c, s = np.cos(theta), np.sin(theta)
    x = a * np.sign(s) * np.abs(s) ** (2 / EXP)
    z = b * np.sign(c) * np.abs(c) ** (2 / EXP)
    p = np.stack([x, np.full_like(x, y) if np.ndim(x) else y, z], axis=-1)
    if off:
        # push outward along the horizontal normal of the cross-section
        n = np.stack([x / max(a, 1e-6) ** 2, np.zeros_like(x), z / max(b, 1e-6) ** 2], axis=-1)
        n = n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12)
        p = p + off * n
    return p


def strap_limits(y, front):
    """Allowed |x| range in the upper vest (armholes + neckline)."""
    a = half_width(y)
    if y < Z_ARM:
        return 0.0, a + 1
    t = (y - Z_ARM) / (H - Z_ARM)
    outer = a - (a - 0.115) * np.sin(t * np.pi / 2) ** 0.8      # armhole curve
    neck0 = Z_NECK_FRONT if front else Z_NECK_BACK
    if y < neck0:
        inner = 0.0
    else:
        u = (y - neck0) / (H - neck0)
        inner = 0.068 * np.sqrt(np.clip(u, 0, 1))                 # neckline scoop
    return inner, outer


def keep(theta, y):
    x = surf(theta, y)[0]
    front = np.cos(theta) > 0
    lo, hi = strap_limits(y, front)
    return lo <= abs(x) <= hi


def surface_patch(theta_range, y_range, off, nt=120, ny=60, mask=None):
    """Grid-mesh a region of the torso surface, keeping cells where mask is true."""
    ts = np.linspace(*theta_range, nt + 1)
    ys = np.linspace(*y_range, ny + 1)
    verts = np.array([[surf(t, y, off) for t in ts] for y in ys]).reshape(-1, 3)
    idx = lambda i, j: i * (nt + 1) + j
    faces = []
    for i in range(ny):
        for j in range(nt):
            tc, yc = (ts[j] + ts[j + 1]) / 2, (ys[i] + ys[i + 1]) / 2
            if mask is not None and not mask(tc, yc):
                continue
            a, b, c, d = idx(i, j), idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)
            faces += [[a, b, c], [a, c, d]]
    m = trimesh.Trimesh(verts, np.array(faces), process=True)
    m.remove_unreferenced_vertices()
    return m


def thicken(m, t=0.003):
    """Give a surface a real wall thickness so it reads as fabric and exports as a solid."""
    m.fix_normals()
    n = m.vertex_normals
    outer = trimesh.Trimesh(m.vertices + n * t / 2, m.faces)
    inner = trimesh.Trimesh(m.vertices - n * t / 2, m.faces[:, ::-1])
    return trimesh.util.concatenate([outer, inner])


def tube(path, r=0.0025, sections=10):
    """Round tube along a 3D polyline (rings carried along the path without twisting)."""
    path = np.asarray(path, dtype=float)
    tang = np.gradient(path, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-12
    ref = np.array([0.0, 1.0, 0.0]) if abs(tang[0][1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(tang[0], ref); u /= np.linalg.norm(u)
    ang = np.linspace(0, 2 * np.pi, sections, endpoint=False)
    verts, faces = [], []
    for k, (p, t) in enumerate(zip(path, tang)):
        u = u - np.dot(u, t) * t; u /= np.linalg.norm(u) + 1e-12
        v = np.cross(t, u)
        verts += [p + r * (np.cos(a) * u + np.sin(a) * v) for a in ang]
        if k:
            b0, b1 = (k - 1) * sections, k * sections
            for s in range(sections):
                s2 = (s + 1) % sections
                faces += [[b0 + s, b0 + s2, b1 + s2], [b0 + s, b1 + s2, b1 + s]]
    return trimesh.Trimesh(np.array(verts), np.array(faces))


def color(m, rgba):
    m.visual.face_colors = np.tile(np.array(rgba, dtype=np.uint8), (len(m.faces), 1))
    return m


TWO_PI = (-np.pi, np.pi)
parts = {}

# 1) Vest body: compression knit shell, built as clean grids so the
#    neckline and armholes have smooth edges (no stair-steps).
def theta_of_x(x, y):
    """Front-side theta (0..pi/2) whose surface point has lateral |x|."""
    a = half_width(y)
    s = np.clip(abs(x) / a, 0, 1) ** (EXP / 2)
    return np.arcsin(np.clip(s, 0, 1))


def grid(rows, off=0.0, wrap=False):
    """rows: list of (y, array of thetas), all the same length -> mesh."""
    n = len(rows[0][1])
    verts = np.array([surf(t, y, off) for y, ts in rows for t in ts])
    faces = []
    for i in range(len(rows) - 1):
        for j in range(n - 1 + (1 if wrap else 0)):
            j2 = (j + 1) % n
            a, b, c, d = i * n + j, i * n + j2, (i + 1) * n + j2, (i + 1) * n + j
            faces += [[a, b, c], [a, c, d]]
    return trimesh.Trimesh(verts, np.array(faces), process=False)


NT = 64                       # samples across a half (front or back)
pieces = []
# lower ring (hem to armholes), full circle
ring_t = np.linspace(-np.pi, np.pi, 4 * NT, endpoint=False)
pieces.append(grid([(y, ring_t) for y in np.linspace(0, Z_ARM, 60)], wrap=True))

for front in (True, False):
    neck = Z_NECK_FRONT if front else Z_NECK_BACK
    flip = (lambda t: t) if front else (lambda t: np.pi - t)
    # panel between armholes, below the neckline
    rows = []
    for y in np.linspace(Z_ARM, neck, 24):
        tmax = theta_of_x(strap_limits(y, front)[1], y)
        rows.append((y, flip(np.linspace(-tmax, tmax, 2 * NT + 1))))
    pieces.append(grid(rows))
    # two shoulder straps above the neckline
    for side in (1, -1):
        rows = []
        for y in np.linspace(neck, H, 40):
            lo, hi = strap_limits(y, front)
            ts = np.linspace(theta_of_x(lo, y), theta_of_x(hi, y), NT + 1) * side
            rows.append((y, flip(ts)))
        pieces.append(grid(rows))

CAP_STEPS = 6


def shoulder_arc(pf, pb, lift=0.028):
    """Rounded path over the shoulder from a front point to the matching back point."""
    out = []
    for k in range(1, CAP_STEPS + 1):
        u = k / (CAP_STEPS + 1)
        p = pf * (1 - u) + pb * u
        p = p + np.array([0, lift * np.sin(np.pi * u), 0])
        out.append(p)
    return out


# cap over each shoulder joining the front strap top to the back strap top
lo, hi = strap_limits(H, True)
for side in (1, -1):
    ts = np.linspace(theta_of_x(lo, H), theta_of_x(hi, H), NT + 1) * side
    pf = [surf(t, H) for t in ts]
    pb = [surf(np.pi - t, H) for t in ts]
    arc = [shoulder_arc(p, q) for p, q in zip(pf, pb)]
    v = np.array(pf + [a for row in zip(*arc) for a in row] + pb); n = len(ts); f = []
    for r in range(CAP_STEPS + 1):
        for j in range(n - 1):
            a, b, c, d = r * n + j, r * n + j + 1, (r + 1) * n + j + 1, (r + 1) * n + j
            f += [[a, b, c], [a, c, d]]
    pieces.append(trimesh.Trimesh(v, np.array(f), process=False))

body = trimesh.util.concatenate(pieces)
body.merge_vertices(digits_vertex=5)
parts["body_compression_knit"] = color(thicken(body, 0.003), (30, 42, 51, 255))

# 2) Open 3D spacer-mesh panels: both sides + spine channel
side_mask = lambda t, y: 0.02 < y < 0.30
for name, rng in [("mesh_panel_left", (1.15, 1.95)), ("mesh_panel_right", (-1.95, -1.15)),
                  ("mesh_spine_channel", (np.pi - 0.22, np.pi + 0.22))]:
    ylim = (0.02, 0.30) if "panel" in name else (0.02, 0.44)
    t0, t1 = rng
    if "spine" in name:
        m1 = surface_patch((np.pi - 0.22, np.pi), ylim, 0.0025, nt=20, ny=40)
        m2 = surface_patch((-np.pi, -np.pi + 0.22), ylim, 0.0025, nt=20, ny=40)
        m = trimesh.util.concatenate([m1, m2])
    else:
        m = surface_patch((t0, t1), ylim, 0.0025, nt=40, ny=40)
    parts[name] = color(m, (91, 107, 119, 255))

# 3) Silicone grip chest band (holds ECG electrodes on the skin)
band = surface_patch(TWO_PI, (0.29, 0.335), 0.002, nt=180, ny=6)
parts["chest_grip_band"] = color(band, (51, 67, 79, 255))

# 4) Textile ECG electrodes (2 chest + 1 reference on left ribs)
def electrode(theta_c, y_c, w=0.40, h=0.032):
    return surface_patch((theta_c - w / 2, theta_c + w / 2), (y_c - h / 2, y_c + h / 2), 0.0045, nt=12, ny=6)

ecg = trimesh.util.concatenate([electrode(0.32, 0.312), electrode(-0.32, 0.312)])
parts["ecg_electrodes"] = color(ecg, (201, 209, 214, 255))
parts["ecg_reference_electrode"] = color(electrode(1.05, 0.20, w=0.28, h=0.026), (201, 209, 214, 255))

# 5) Respiratory inductance bands (zigzag insulated wire): chest + belly
def zigzag_band(y0, amp=0.007, n=36, off=0.006):
    ts = np.linspace(-np.pi, np.pi, n * 8 + 1)
    pts = []
    for t in ts:
        frac = (t + np.pi) / (2 * np.pi) * n
        tri = 2 * abs(frac - np.floor(frac) - 0.5)          # triangle wave 0..1
        pts.append(surf(t, y0 + amp * (tri - 0.5) * 2, off))
    return tube(pts, r=0.0022)

parts["rip_band_chest"] = color(zigzag_band(0.355), (96, 165, 250, 255))
parts["rip_band_belly"] = color(zigzag_band(0.15), (96, 165, 250, 255))

# 6) Skin temperature sensor (left side panel)
p = surf(1.35, 0.29, 0.006)
temp = trimesh.creation.cylinder(radius=0.008, height=0.005, sections=24)
temp.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], [p[0], 0, p[2]]))
temp.apply_translation(p)
parts["skin_temp_sensor"] = color(temp, (253, 186, 116, 255))

# 7) Sensor pod between the shoulder blades (70 x 40 x 13 mm)
pod_y = 0.455
pp = surf(np.pi - 1e-3, pod_y, 0.0)
pod = trimesh.creation.box(extents=[0.070, 0.040, 0.013])
pod.apply_translation([0, pod_y, pp[2] - 0.0065 - 0.004])
parts["sensor_pod"] = color(pod, (16, 24, 32, 255))
led = trimesh.creation.icosphere(subdivisions=2, radius=0.0035)
led.apply_translation([0, pod_y, pp[2] - 0.0145])
parts["pod_status_led"] = color(led, (74, 222, 128, 255))

# 8) Stretchable conductive traces: electrodes -> over shoulders -> pod
def strap_center_theta(y, front, side):
    lo, hi = strap_limits(y, front)
    t = theta_of_x((lo + hi) / 2, y) * side
    return t if front else side * np.pi - t


def trace(theta_start, y_start, side):
    """Electrode -> up the front strap center -> over the shoulder -> down the back to the pod."""
    pts = []
    for k, y in enumerate(np.linspace(y_start, H, 50)):
        u = min(1.0, k / 12)                      # ease from electrode onto the strap line
        t = (1 - u) * theta_start + u * strap_center_theta(y, True, side)
        pts.append(surf(t, y, 0.005))
    pf = surf(strap_center_theta(H, True, side), H, 0.005)
    pb = surf(strap_center_theta(H, False, side), H, 0.005)
    pts += shoulder_arc(pf, pb, lift=0.033)
    for k, y in enumerate(np.linspace(H, pod_y + 0.012, 30)):
        u = k / 29
        t = (1 - u) * strap_center_theta(y, False, side) + u * side * (np.pi - 0.12)
        pts.append(surf(t, y, 0.005))
    return tube(pts, r=0.0016)


def ref_trace():
    """Reference electrode (left ribs) -> joins the left strap trace above the chest band."""
    pts = []
    for k, y in enumerate(np.linspace(0.215, 0.36, 30)):
        u = k / 29
        t = (1 - u) * 1.05 + u * strap_center_theta(0.36, True, 1)
        pts.append(surf(t, y, 0.005))
    return tube(pts, r=0.0016)


traces = trimesh.util.concatenate([trace(0.32, 0.33, 1), trace(-0.32, 0.33, -1), ref_trace()])
parts["conductive_traces"] = color(traces, (194, 65, 12, 255))

# ---------------------------------------------------------------- export
scene = trimesh.Scene()
for name, mesh in parts.items():
    scene.add_geometry(mesh, node_name=name, geom_name=name)
scene.export(os.path.join(OUT, "vest.glb"), include_normals=True)

combined = trimesh.util.concatenate(list(parts.values()))
combined.export(os.path.join(OUT, "vest.stl"))

bb = combined.bounds
print("parts:", len(parts))
for n, m in parts.items():
    print(f"  {n:28s} faces={len(m.faces)}")
print("size (m): W=%.3f H=%.3f D=%.3f" % tuple(bb[1] - bb[0]))
