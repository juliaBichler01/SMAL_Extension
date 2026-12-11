import smal_fitting  # Registers models/ paths automatically
from smal_fitting.io import (
    load_target_mesh,
    load_smal,
    compute_rainbow_colors,
    save_stage,
    print_mesh_stats,
)
from smal_fitting.initialization import center_meshes, scale_model, align_pca
from smal_fitting.optimization import (
    subsample_target,
    fit_rigid_icp,
    fit_parametric_stage,
    fit_vertex_refinement,
)

# --- Experiment Configuration ---
INPUT_GLB = "input_scans/hippo_model.glb"
OUT_DIR = "output_scans"


def main():
    # 1. Load target scan & SMAL template
    target_mesh, target_normals = load_target_mesh(INPUT_GLB, f"{OUT_DIR}/output.ply")
    model = load_smal()
    print_mesh_stats(model, target_mesh)

    color_map = compute_rainbow_colors(model.r)
    save_stage(model.r, model.f, f"{OUT_DIR}/model_colored.ply", vc=color_map, label="colored model")

    # 2. Center, scale, and PCA rotation alignment
    center_meshes(model, target_mesh)
    save_stage(model.r, model.f, f"{OUT_DIR}/model_centered.ply", vc=color_map, label="centered model")
    save_stage(target_mesh.v, target_mesh.f, f"{OUT_DIR}/mesh_centered.ply", label="centered target")

    scale, scale_factor, scaled_model = scale_model(model, target_mesh)
    save_stage(scaled_model.r, model.f, f"{OUT_DIR}/model_scaled.ply", vc=color_map, label="scaled model")

    tree = align_pca(model, scaled_model, target_mesh)
    save_stage(scaled_model.r, model.f, f"{OUT_DIR}/model_rotated.ply", vc=color_map, label="rotated model")

    # 3. Rigid ICP alignment
    fit_rigid_icp(
        model,
        scaled_model,
        scale,
        target_mesh.v,
        tree,
        n_iters=15,
        pose_reg=50.0,
        maxiter=5,
    )
    save_stage(scaled_model.r, model.f, f"{OUT_DIR}/model_rigid.ply", vc=color_map, label="rigid model")

    # 4. Non-rigid parametric shape & pose fitting (Phase 1 & Phase 2)
    target_sub, target_sub_normals = subsample_target(target_mesh.v, target_normals, max_points=4000)

    fit_parametric_stage(
        model,
        scaled_model,
        scale,
        scale_factor,
        target_mesh.v,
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
    )
    save_stage(scaled_model.r, model.f, f"{OUT_DIR}/model_phase1.ply", vc=color_map, label="phase 1 model")

    fit_parametric_stage(
        model,
        scaled_model,
        scale,
        scale_factor,
        target_mesh.v,
        target_normals,
        target_sub,
        target_sub_normals,
        tree,
        n_iters=12,
        pose_reg=5.0,
        betas_reg=1.6,
        t2m_weight=0.7,
        normal_thresh=0.2,
        maxiter=5,
    )
    save_stage(scaled_model.r, model.f, f"{OUT_DIR}/model_phase2.ply", vc=color_map, label="phase 2 model")

    # 5. Per-vertex Laplacian refinement (Phase 3)
    refined_model, _ = fit_vertex_refinement(
        scaled_model,
        model.f,
        target_mesh.v,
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
    )
    save_stage(refined_model.r, model.f, f"{OUT_DIR}/model_refined.ply", vc=color_map, label="refined model")


if __name__ == "__main__":
    main()