import json
import numpy as np
import os
import matplotlib.pyplot as plt

# --- IMPORTANT: Set this to the correct path for your dataset ---
# Make sure this points to the JSON file you are using for training.
path_to_json = './lego/transforms_train.json'
# -------------------------------------------------------------

def analyze_transforms(json_path):
    """Loads a NeRF JSON file and prints a summary of camera positions."""
    
    if not os.path.exists(json_path):
        # Fallback for datasets that use different naming
        fallback_path = os.path.join(os.path.dirname(json_path), 'transforms.json')
        if os.path.exists(fallback_path):
            print(f"'{json_path}' not found. Using '{fallback_path}' instead.")
            json_path = fallback_path
        else:
            print(f"FATAL: Could not find JSON file at '{json_path}' or '{fallback_path}'.")
            return

    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error loading JSON file: {e}")
        return

    if 'frames' not in data:
        print("Error: 'frames' key not in JSON file.")
        return

    origins = []
    print("--- Analyzing Camera Origins ---")
    for frame in data['frames']:
        if 'transform_matrix' in frame:
            c2w = np.array(frame['transform_matrix'])
            # The origin is the first 3 elements of the last column
            origin = c2w[:3, 3]
            origins.append(origin)
    
    if not origins:
        print("No camera poses found in the JSON file.")
        return

    origins = np.array(origins)
    min_bounds = np.min(origins, axis=0)
    max_bounds = np.max(origins, axis=0)

    print(f"\n--- Analysis Summary ---")
    print(f"Found {len(origins)} camera poses.")
    print(f"Min camera coordinates (X,Y,Z): ({min_bounds[0]:.2f}, {min_bounds[1]:.2f}, {min_bounds[2]:.2f})")
    print(f"Max camera coordinates (X,Y,Z): ({max_bounds[0]:.2f}, {max_bounds[1]:.2f}, {max_bounds[2]:.2f})")
    print("--------------------------\n")



def visualize_camera_poses(json_file):
    """
    Loads camera poses from a JSON file and visualizes them in a 3D plot.

    Args:
        json_file (str): Path to the transforms.json file.
    """
    try:
        with open(json_file, 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: The file {json_file} was not found.")
        return
    except json.JSONDecodeError:
        print(f"Error: The file {json_file} is not a valid JSON file.")
        return

    frames = data.get('frames', [])
    if not frames:
        print("No frames found in the JSON file.")
        return

    origins = []
    x_axes = []
    y_axes = []
    z_axes = []

    for frame in frames:
        # The transform_matrix is a "camera-to-world" matrix.
        # The last column (without the 1) is the camera's origin.
        # The first three columns form the rotation matrix, representing the camera's axes.
        matrix = np.array(frame['transform_matrix'])
        
        origin = matrix[:3, 3]
        
        # Extract axes from the rotation matrix part
        x_axis = matrix[:3, 0]
        y_axis = matrix[:3, 1]
        z_axis = -1 * matrix[:3, 2] # The Z-axis is the viewing direction

        origins.append(origin)
        x_axes.append(x_axis)
        y_axes.append(y_axis)
        z_axes.append(z_axis)

    origins = np.array(origins)
    x_axes = np.array(x_axes)
    y_axes = np.array(y_axes)
    z_axes = np.array(z_axes)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Plot the camera origins
    ax.scatter(origins[:, 0], origins[:, 1], origins[:, 2], color='k', marker='o', label='Camera Origins')

    # Plot the camera axes as quivers (arrows)
    # The Z-axis (viewing direction) is typically the most important, so we'll make it longer.
    ax.quiver(origins[:, 0], origins[:, 1], origins[:, 2], z_axes[:, 0], z_axes[:, 1], z_axes[:, 2], length=0.5, color='b', label='Z-axis (View Direction)')
    ax.quiver(origins[:, 0], origins[:, 1], origins[:, 2], x_axes[:, 0], x_axes[:, 1], x_axes[:, 2], length=0.2, color='r', label='X-axis (Right)')
    ax.quiver(origins[:, 0], origins[:, 1], origins[:, 2], y_axes[:, 0], y_axes[:, 1], y_axes[:, 2], length=0.2, color='g', label='Y-axis (Up)')

    # Set plot labels and title
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Camera Poses Visualization')
    
    # Set aspect ratio to be equal
    max_range = np.array([origins[:, 0].max()-origins[:, 0].min(), origins[:, 1].max()-origins[:, 1].min(), origins[:, 2].max()-origins[:, 2].min()]).max() / 2.0
    mid_x = (origins[:, 0].max()+origins[:, 0].min()) * 0.5
    mid_y = (origins[:, 1].max()+origins[:, 1].min()) * 0.5
    mid_z = (origins[:, 2].max()+origins[:, 2].min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    ax.legend()
    plt.savefig('camera_poses.png')
    print("Saved camera pose visualization to camera_poses.png")

# Assuming the user has uploaded 'transforms_val.json' to the current directory
visualize_camera_poses(path_to_json)

if __name__ == '__main__':
    analyze_transforms(path_to_json)