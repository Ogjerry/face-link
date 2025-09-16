import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

def parse_poses(filename="poses.txt"):
    with open(filename, "r") as f:
        lines = f.readlines()

    aabb_min = np.array([0.0, 0.0, 0.0])
    aabb_max = np.array([0.0, 0.0, 0.0])
    centers = []
    forward_vecs = []

    for line in lines:
        parts = line.strip().split()
        if not parts:
            continue
            
        if parts[0] == "aabb":
            aabb_min = np.array([float(x) for x in parts[1:4]])
            aabb_max = np.array([float(x) for x in parts[4:7]])
        elif parts[0] == "c2w":
            # Parse 4x4 matrix (flattened in file)
            # The C++ code writes: m[0]...m[15] row-major
            mat_vals = [float(x) for x in parts[1:]]
            c2w = np.array(mat_vals).reshape(4, 4)
            
            # Extract Camera Position (Translation)
            # Last column: indices [0,3], [1,3], [2,3]
            center = c2w[:3, 3]
            centers.append(center)

            # Extract Forward Vector (Z-axis of rotation)
            # Usually column 2 (indices [0,2], [1,2], [2,2]) implies "Look At" direction
            # In NeRF conventions (OpenGL), camera looks down -Z. 
            # So the forward vector is -1 * column 2.
            forward = -1 * c2w[:3, 2] 
            forward_vecs.append(forward)

    return aabb_min, aabb_max, np.array(centers), np.array(forward_vecs)

def plot_cameras(aabb_min, aabb_max, centers, forwards):
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')

    # 1. Plot Camera Centers
    ax.scatter(centers[:, 0], centers[:, 1], centers[:, 2], c='r', marker='o', s=20, label='Cameras')

    # 2. Plot View Directions (Quivers)
    # Scale arrows for visibility (10% of scene size)
    scene_scale = np.linalg.norm(aabb_max - aabb_min)
    arrow_len = scene_scale * 0.1
    ax.quiver(
        centers[:, 0], centers[:, 1], centers[:, 2],
        forwards[:, 0], forwards[:, 1], forwards[:, 2],
        length=arrow_len, color='b', alpha=0.3, normalize=True
    )

    # 3. Plot Scene AABB (The Box)
    # Corners of the box
    x = [aabb_min[0], aabb_max[0]]
    y = [aabb_min[1], aabb_max[1]]
    z = [aabb_min[2], aabb_max[2]]
    
    # Draw wireframe box
    # Bottom rect
    ax.plot([x[0], x[1], x[1], x[0], x[0]], [y[0], y[0], y[1], y[1], y[0]], [z[0], z[0], z[0], z[0], z[0]], 'g--')
    # Top rect
    ax.plot([x[0], x[1], x[1], x[0], x[0]], [y[0], y[0], y[1], y[1], y[0]], [z[1], z[1], z[1], z[1], z[1]], 'g--')
    # Vertical pillars
    ax.plot([x[0], x[0]], [y[0], y[0]], [z[0], z[1]], 'g--')
    ax.plot([x[1], x[1]], [y[0], y[0]], [z[0], z[1]], 'g--')
    ax.plot([x[1], x[1]], [y[1], y[1]], [z[0], z[1]], 'g--')
    ax.plot([x[0], x[0]], [y[1], y[1]], [z[0], z[1]], 'g--')

    # 4. Plot Origin
    ax.scatter(0, 0, 0, c='k', marker='x', s=50, label='Origin')

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Camera Pose Distribution Check')
    ax.legend()
    
    # Force equal aspect ratio
    max_range = np.array([x[1]-x[0], y[1]-y[0], z[1]-z[0]]).max() / 2.0
    mid_x = (x[0]+x[1]) * 0.5
    mid_y = (y[0]+y[1]) * 0.5
    mid_z = (z[0]+z[1]) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    plt.savefig("camera_distribution.png")
    print("Saved visualization to camera_distribution.png")
    plt.show()

if __name__ == "__main__":
    try:
        bbox_min, bbox_max, cams, vecs = parse_poses()
        print(f"Loaded {len(cams)} cameras.")
        print(f"Scene AABB: {bbox_min} to {bbox_max}")
        plot_cameras(bbox_min, bbox_max, cams, vecs)
    except FileNotFoundError:
        print("Error: 'poses.txt' not found. Run your C++ NeRF training first.")