import numpy as np
import chumpy as ch
import trimesh
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix, diags, eye


def subsample_target(target_verts, target_normals, max_points=4000):
    """Uniformly subsample target vertices and normals."""
    step = max(1, len(target_verts) // max_points)
    return target_verts[::step], target_normals[::step]


def filter_valid_correspondences(
    v_curr,
    faces,
    target_normals,
    target_sub_normals,
    idx_m2t,
    idx_t2m,
    normal_thresh=0.2,
    dists_m2t=None,
    dists_t2m=None,
    max_dist=None,
):
    """Filter bidirectional nearest-neighbor pairs by normal alignment and optional distance."""
    temp_mesh = trimesh.Trimesh(vertices=v_curr, faces=faces, process=False)
    model_normals = np.array(temp_mesh.vertex_normals)

    dots_m2t = np.sum(model_normals * target_normals[idx_m2t], axis=1)
    dots_t2m = np.sum(target_sub_normals * model_normals[idx_t2m], axis=1)

    mask_m2t = dots_m2t > normal_thresh
    mask_t2m = dots_t2m > normal_thresh

    if max_dist is not None and dists_m2t is not None and dists_t2m is not None:
        mask_m2t &= dists_m2t < max_dist
        mask_t2m &= dists_t2m < max_dist

    valid_m2t = np.where(mask_m2t)[0]
    valid_t2m = np.where(mask_t2m)[0]

    if len(valid_m2t) == 0:
        valid_m2t = np.arange(len(v_curr))
    if len(valid_t2m) == 0:
        valid_t2m = np.arange(len(target_sub_normals))

    return valid_m2t, valid_t2m


def fit_rigid_icp(
    model,
    scaled_model,
    scale,
    target_verts,
    tree,
    n_iters=15,
    pose_reg=50.0,
    maxiter=5,
):
    """Optimize global pose, translation, and scale while holding shape and joints stiff."""
    for _ in range(n_iters):
        v_curr = np.array(scaled_model.r)
        _, idx = tree.query(v_curr)
        objectives = {
            "data": scaled_model - target_verts[idx],
            "pose_reg": pose_reg * model.pose[3:],
        }
        ch.minimize(
            objectives,
            x0=[model.pose, model.trans, scale],
            method="dogleg",
            options={"maxiter": maxiter},
        )


def fit_parametric_stage(
    model,
    scaled_model,
    scale,
    scale_factor,
    target_verts,
    target_normals,
    target_sub,
    target_sub_normals,
    tree,
    n_iters=12,
    pose_reg=20.0,
    betas_reg=1.6,
    t2m_weight=0.7,
    normal_thresh=0.2,
    maxiter=5,
):
    """Optimize SMAL shape (betas) and articulated pose with bidirectional normal-filtered Chamfer."""
    inv_scale = 1.0 / scale_factor

    for _ in range(n_iters):
        v_curr = np.array(scaled_model.r)
        _, idx_m2t = tree.query(v_curr)
        _, idx_t2m = cKDTree(v_curr).query(target_sub)

        valid_m2t, valid_t2m = filter_valid_correspondences(
            v_curr,
            model.f,
            target_normals,
            target_sub_normals,
            idx_m2t,
            idx_t2m,
            normal_thresh=normal_thresh,
        )

        objectives = {
            "m2t": (scaled_model[valid_m2t] - target_verts[idx_m2t[valid_m2t]]) * inv_scale,
            "t2m": (scaled_model[idx_t2m[valid_t2m]] - target_sub[valid_t2m]) * (t2m_weight * inv_scale),
            "pose_reg": pose_reg * model.pose[3:],
            "betas_reg": betas_reg * model.betas,
        }
        ch.minimize(
            objectives,
            x0=[model.betas, model.pose, model.trans, scale],
            method="dogleg",
            options={"maxiter": maxiter},
        )


def build_laplacian_and_edges(faces, n_verts):
    """Construct unique undirected edges and the uniform graph Laplacian L."""
    all_edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.unique(np.sort(all_edges, axis=1), axis=0)
    e0, e1 = edges[:, 0], edges[:, 1]

    rows = np.concatenate([e0, e1])
    cols = np.concatenate([e1, e0])
    A = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_verts, n_verts))
    deg = np.array(A.sum(axis=1)).ravel()
    inv_deg = 1.0 / np.maximum(deg, 1)
    L = eye(n_verts, format="csr") - diags(inv_deg) @ A
    return L, e0, e1


def fit_vertex_refinement(
    scaled_model,
    faces,
    target_verts,
    target_normals,
    target_sub,
    target_sub_normals,
    tree,
    scale_factor,
    n_iters=15,
    start_dist_mult=0.18,
    end_dist_mult=0.07,
    t2m_weight=0.4,
    laplacian_weight=4.0,
    edge_weight=1.2,
    offset_weight=0.02,
    normal_thresh=0.2,
    maxiter=5,
):
    """Per-vertex free-form offset refinement with Laplacian and edge-length regularization."""
    offsets = ch.zeros(scaled_model.shape)
    refined_model = scaled_model + offsets

    L, e0, e1 = build_laplacian_and_edges(faces, scaled_model.shape[0])
    laplacian_diff = ch.vstack([L.dot(offsets[:, 0]), L.dot(offsets[:, 1]), L.dot(offsets[:, 2])]).T

    for it in range(n_iters):
        progress = it / max(1, n_iters - 1)
        dist_mult = start_dist_mult - progress * (start_dist_mult - end_dist_mult)
        max_dist = dist_mult * scale_factor

        v_curr = np.array(refined_model.r)
        dists_m2t, idx_m2t = tree.query(v_curr)
        dists_t2m, idx_t2m = cKDTree(v_curr).query(target_sub)

        valid_m2t, valid_t2m = filter_valid_correspondences(
            v_curr,
            faces,
            target_normals,
            target_sub_normals,
            idx_m2t,
            idx_t2m,
            normal_thresh=normal_thresh,
            dists_m2t=dists_m2t,
            dists_t2m=dists_t2m,
            max_dist=max_dist,
        )

        objectives = {
            "m2t": refined_model[valid_m2t] - target_verts[idx_m2t[valid_m2t]],
            "t2m": (refined_model[idx_t2m[valid_t2m]] - target_sub[valid_t2m]) * t2m_weight,
            "laplacian_reg": laplacian_weight * laplacian_diff,
            "edge_reg": edge_weight * (offsets[e0] - offsets[e1]),
            "offset_reg": offset_weight * offsets,
        }
        ch.minimize(
            objectives,
            x0=[offsets],
            method="dogleg",
            options={"maxiter": maxiter},
        )

    return refined_model, offsets