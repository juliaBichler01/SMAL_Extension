from itertools import permutations, product
import numpy as np
import chumpy as ch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R


def center_meshes(model, target_mesh):
    """Translate both model and target mesh so their centroids sit at the origin."""
    model_center = np.array(model.r).mean(axis=0)
    mesh_center = target_mesh.v.mean(axis=0)

    target_mesh.v -= mesh_center
    model.trans[:] = -model_center


def scale_model(model, target_mesh):
    """Match the SMAL model's RMS radius to the target mesh."""
    v_model = np.array(model.r)
    v_model_centered = v_model - v_model.mean(axis=0)
    v_target_centered = target_mesh.v - target_mesh.v.mean(axis=0)

    model_rms = np.sqrt(np.mean(np.sum(v_model_centered ** 2, axis=1)))
    mesh_rms = np.sqrt(np.mean(np.sum(v_target_centered ** 2, axis=1)))

    # Native Python float prevents np.float64 ufuncs from unwrapping chumpy expressions
    scale_factor = float(mesh_rms / model_rms)
    scale = ch.array([scale_factor])
    scaled_model = model * scale
    return scale, scale_factor, scaled_model


def center_and_scale(model, target_mesh):
    """Center both meshes at the origin and match RMS radius."""
    center_meshes(model, target_mesh)
    return scale_model(model, target_mesh)


def get_pca_axes(verts):
    """Return eigenvectors sorted from largest to smallest variance."""
    centered = verts - verts.mean(axis=0)
    cov = np.cov(centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    return eigvecs[:, order]


def align_pca(model, scaled_model, target_mesh, tree=None):
    """Test all 24 proper PCA axis permutations and apply the lowest-Chamfer rotation."""
    if tree is None:
        tree = cKDTree(target_mesh.v)

    v_centered = np.array(scaled_model.r)
    axes_model = np.eye(3)
    axes_target = get_pca_axes(target_mesh.v)

    best_err = np.inf
    best_rotvec = np.zeros(3)

    for perm in permutations([0, 1, 2]):
        for signs in product([1, -1], repeat=3):
            R_mat = (axes_target[:, perm] * np.array(signs)) @ axes_model.T
            if np.linalg.det(R_mat) < 0:
                continue

            rotvec = R.from_matrix(R_mat).as_rotvec()
            v_rot = v_centered @ R_mat.T

            d_m2t = tree.query(v_rot)[0].mean()
            d_t2m = cKDTree(v_rot).query(target_mesh.v[::4])[0].mean()
            err = d_m2t + d_t2m

            if err < best_err:
                best_err = err
                best_rotvec = rotvec.copy()

    model.pose[:3] = best_rotvec
    model.trans[:] = 0
    v_rot_final = np.array(model.r)
    model.trans[:] = -v_rot_final.mean(axis=0)
    return tree