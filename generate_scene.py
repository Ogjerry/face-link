"""Vectorized numpy ray tracer — generates 100 training frames in ~30 seconds."""
import numpy as np
import json
import os
from PIL import Image

OUT_DIR = "/home/zirui/Desktop/face-link/nerf_hotdog"
W, H = 800, 800
FOCAL = 1111.11
N_TRAIN = 100
RADIUS = 4.0

os.makedirs(f"{OUT_DIR}/train", exist_ok=True)

def normalize(v, axis=-1):
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(n, 1e-8)

def shade(normals, color):
    sun = normalize(np.array([1.0, 2.0, 1.5]))
    diff = np.maximum(0, (normals * sun).sum(-1, keepdims=True))
    return np.clip(color * (0.15 + 0.85 * diff), 0, 1)

def render_frame(c2w):
    # Build ray grid
    px = np.arange(W)
    py = np.arange(H)
    gx, gy = np.meshgrid(px, py)
    x_cam = (gx + 0.5 - W/2) / FOCAL
    y_cam = -(gy + 0.5 - H/2) / FOCAL
    z_cam = -np.ones_like(x_cam)
    d_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)  # (H,W,3)
    d_cam = normalize(d_cam)

    R = c2w[:3,:3]; t = c2w[:3,3]
    rd = (R[None,None,:,:] @ d_cam[...,None])[...,0]  # (H,W,3)
    ro = np.broadcast_to(t[None,None,:], (H,W,3)).copy()

    depth = np.full((H,W), np.inf)
    color = np.zeros((H,W,3))
    hit = np.zeros((H,W), bool)

    # --- Plate: disk at y=-0.5, r=1.2 ---
    yd = rd[...,1]
    safe_yd = np.where(np.abs(yd) > 1e-8, yd, 1e-8)
    t_disk = (-0.5 - ro[...,1]) / safe_yd
    px_d = ro[...,0] + t_disk * rd[...,0]
    pz_d = ro[...,2] + t_disk * rd[...,2]
    mask = (t_disk > 0.001) & (px_d**2 + pz_d**2 <= 1.44)  # r=1.2
    normal_disk = np.where(yd[...,None] > 0,
                           np.array([ 0., -1., 0.]), np.array([0., 1., 0.]))
    normal_disk = np.broadcast_to(normal_disk, (H,W,3))
    update = mask & (t_disk < depth)
    depth[update] = t_disk[update]
    color[update] = shade(normal_disk, np.array([0.95,0.93,0.85]))[update]
    hit |= update

    # --- Bun: vertical cylinder center (0,0) base y=-0.5, r=0.7, h=0.5 ---
    dxz = rd[..., [0,2]]; oxz = ro[..., [0,2]]
    a = (dxz**2).sum(-1)
    b = 2*(oxz*dxz).sum(-1)
    c_ = (oxz**2).sum(-1) - 0.49  # r=0.7
    disc = b*b - 4*a*c_
    safe_a = np.where(a > 1e-8, a, 1e-8)
    t_cyl = (-b - np.sqrt(np.maximum(0, disc))) / (2*safe_a)
    yh = ro[...,1] + t_cyl * rd[...,1]
    mask = (disc >= 0) & (t_cyl > 0.001) & (a > 1e-8) & (yh >= -0.5) & (yh <= 0.0)
    nx = ro[...,0] + t_cyl * rd[...,0]
    nz = ro[...,2] + t_cyl * rd[...,2]
    n_bun = normalize(np.stack([nx, np.zeros_like(nx), nz], -1))
    update = mask & (t_cyl < depth)
    depth[update] = t_cyl[update]
    color[update] = shade(n_bun, np.array([0.72, 0.45, 0.18]))[update]
    hit |= update

    # --- Sausage: sphere center (0, 0.1, 0) r=0.45 ---
    oc = ro - np.array([0., 0.1, 0.])
    b2 = 2*(oc*rd).sum(-1)
    c2 = (oc**2).sum(-1) - 0.2025
    disc2 = b2*b2 - 4*c2
    t_sph = (-b2 - np.sqrt(np.maximum(0, disc2))) / 2
    mask = (disc2 >= 0) & (t_sph > 0.001)
    p_sph = ro + t_sph[...,None]*rd
    n_sph = normalize(p_sph - np.array([0., 0.1, 0.]))
    update = mask & (t_sph < depth)
    depth[update] = t_sph[update]
    color[update] = shade(n_sph, np.array([0.65, 0.08, 0.05]))[update]
    hit |= update

    # Compose RGBA
    img = np.zeros((H, W, 4), dtype=np.float32)
    img[hit, :3] = color[hit]
    img[hit,  3] = 1.0
    return img

# Build camera poses — upper hemisphere
frames = []
rng = np.random.default_rng(42)
for i in range(N_TRAIN):
    theta = rng.uniform(0, 2*np.pi)
    phi   = rng.uniform(0.15, 0.75)
    x = RADIUS * np.cos(phi)*np.cos(theta)
    y = RADIUS * np.sin(phi)
    z = RADIUS * np.cos(phi)*np.sin(theta)
    origin = np.array([x, y, z])
    fwd = normalize((-origin))
    right = normalize(np.cross(fwd, [0,1,0]))
    up    = np.cross(right, fwd)
    c2w = np.eye(4)
    c2w[:3,0]=right; c2w[:3,1]=up; c2w[:3,2]=-fwd; c2w[:3,3]=origin

    img = render_frame(c2w)
    fname = f"train/r_{i}"
    u8 = (img*255).clip(0,255).astype(np.uint8)
    Image.fromarray(u8).save(f"{OUT_DIR}/{fname}.png")
    if (i+1) % 10 == 0:
        print(f"  {i+1}/{N_TRAIN} done", flush=True)
    frames.append({"file_path": f"./{fname}", "transform_matrix": c2w.tolist()})

transforms = {
    "camera_angle_x": 2*np.arctan(W/(2*FOCAL)),
    "w": W, "h": H, "fl_x": FOCAL, "fl_y": FOCAL,
    "cx": W/2.0, "cy": H/2.0,
    "frames": frames
}
with open(f"{OUT_DIR}/transforms_train.json","w") as f:
    json.dump(transforms, f, indent=2)

print(f"Done. {N_TRAIN} frames → {OUT_DIR}/")
