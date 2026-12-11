from pathlib import Path
import numpy as np
import trimesh
from smpl_webuser.serialization import load_model
from my_mesh.mesh import myMesh
from smal_fitting import REPO_ROOT


def load_target_mesh(glb_path, export_ply_path=None):
    """Load a .glb target scan, fix normals, and return (myMesh, vertex_normals)."""
    tri_mesh = trimesh.load(glb_path, force="mesh")
    tri_mesh.fix_normals()
    target_normals = np.array(tri_mesh.vertex_normals)

    ply_path = Path(export_ply_path) if export_ply_path else Path("output_scans/_temp_target.ply")
    ply_path.parent.mkdir(parents=True, exist_ok=True)
    tri_mesh.export(str(ply_path))

    target_mesh = myMesh()
    target_mesh.load_from_ply(str(ply_path))
    return target_mesh, target_normals


def load_smal(model_path=None):
    """Load the SMAL model from pickle (defaults to models/smal_model/smal_CVPR2017.pkl)."""
    if model_path is None:
        model_path = REPO_ROOT / "models" / "smal_model" / "smal_CVPR2017.pkl"
    return load_model(str(model_path))


def compute_rainbow_colors(verts):
    """Map initial vertex XYZ coordinates into normalized [0, 1] RGB colors."""
    v = np.asarray(verts)
    v_min = v.min(axis=0)
    v_max = v.max(axis=0)
    return (v - v_min) / (v_max - v_min + 1e-8)


def save_stage(verts, faces, out_path, vc=None, label=None):
    """Save a mesh checkpoint to .ply, creating parent directories if needed."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh = myMesh(v=np.asarray(verts), f=faces, vc=vc)
    mesh.save_ply(str(path))
    if label:
        print(f"Saved {label} -> {path}")


def print_mesh_stats(model, target_mesh):
    """Print vertex/face shapes and bounding boxes for model and target scan."""
    v_model = np.asarray(model.r)
    v_target = np.asarray(target_mesh.v)

    print("Target faces shape:", np.asarray(target_mesh.f).shape)
    print("Model vertices shape:", v_model.shape)
    print("Target vertices shape:", v_target.shape)

    bbox_model = [*v_model.min(axis=0), *v_model.max(axis=0)]
    bbox_target = [*v_target.min(axis=0), *v_target.max(axis=0)]
    print("Model bbox [min_x, min_y, min_z, max_x, max_y, max_z]:", bbox_model)
    print("Target bbox [min_x, min_y, min_z, max_x, max_y, max_z]:", bbox_target)