# SMAL Extension — 3D Animal Mesh Fitting Pipeline

Automated 3D alignment and non-rigid parametric fitting of the **SMAL** (Skinned Multi-Animal Linear) model to target 3D scans (`.glb` / `.ply`), including rainbow vertex-color correspondence tracking across all optimization stages.

## Project Structure

```text
SMAL_Extension/
├── models/
│   ├── smal_model/
│   │   ├── my_mesh/
│   │   │   └── mesh.py              # PLY I/O wrapper with vertex color support
│   │   └── smal_CVPR2017.pkl        # Pretrained SMAL model weights (ignored in Git)
│   └── smpl_model/
│       └── smpl/
│           └── smpl_webuser/        # Python 3-adapted SMPL serialization & LBS modules
├── smal_fitting/
│   ├── __init__.py                  # Resolves models/ paths automatically
│   ├── io.py                        # Target scan loading, rainbow colormap, PLY checkpoints
│   ├── initialization.py            # Centroid alignment, RMS scaling, 24-axis PCA rotation
│   └── optimization.py              # Rigid ICP, parametric fitting, Laplacian refinement
├── input_scans/                     # Target 3D scans (e.g., hippo_model.glb)
├── output_scans/                    # Generated stage checkpoints (.ply, ignored in Git)
├── match_general_rainbow.py         # Baseline fitting script & template for new experiments
└── requirements.txt                 # Python dependencies
```

## Setup & Installation

### 1. Create a Python 3.10 Virtual Environment

```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

Because the Python 3 fork of `chumpy` uses a legacy `setup.py` that imports `six` during build metadata generation and expects NumPy `<2.0`, install `six` and `numpy<2.0` first, then install `requirements.txt` with `--no-build-isolation`:

```bash
pip install six "numpy<2.0"
pip install --no-build-isolation -r requirements.txt
```

### 3. Model Files

Place the SMAL model file at:

```text
models/smal_model/smal_CVPR2017.pkl
```

_(Large `.pkl` files, scan directories, and `output_scans/` are excluded via `.gitignore`.)_

## Fitting Pipeline

The pipeline in `smal_fitting/` aligns the SMAL template mesh to a target scan in five stages:

1. **Initialization (`smal_fitting/initialization.py`)**
   - Translates both the SMAL template and target scan centroids to the origin (`center_meshes`).
   - Matches the template's RMS radius to the target scan (`scale_model`).
   - Evaluates all 24 proper PCA axis permutations and selects the rotation minimizing bidirectional Chamfer distance (`align_pca`).
2. **Rigid ICP (`fit_rigid_icp`)**
   - Optimizes global root orientation (`pose[:3]`), translation (`trans`), and uniform `scale` while keeping body joints stiff (`pose[3:]` regularization).
3. **Parametric Fitting — Phase 1 & Phase 2 (`fit_parametric_stage`)**
   - Jointly optimizes SMAL shape parameters (`betas`), articulated joint rotations (`pose`), `trans`, and `scale` using bidirectional normal-filtered nearest-neighbor correspondences (`dots > 0.2`), relaxing `pose_reg` from `20.0` in Phase 1 to `5.0` in Phase 2.
4. **Per-Vertex Laplacian Refinement (`fit_vertex_refinement`)**
   - Optimizes free-form per-vertex `offsets` on top of the fitted SMAL surface with annealed distance thresholds (`0.18` to `0.07 * scale_factor`), graph Laplacian smoothing, edge-length regularization, and L2 offset regularization.

## Usage

### Run the Baseline Script

```bash
python match_general_rainbow.py
```

### Create a New Experiment

1. Duplicate `match_general_rainbow.py` (e.g., `cp match_general_rainbow.py exp_custom_scan.py`).
2. Update `INPUT_GLB` and `OUT_DIR` at the top of the new script so outputs are written to an isolated directory:
   ```python
   INPUT_GLB = "input_scans/your_scan.glb"
   OUT_DIR = "output_scans/exp_custom_scan"
   ```
3. Adjust stage iteration counts, regularization weights (`pose_reg`, `betas_reg`, `laplacian_weight`, `edge_weight`), or add/remove `fit_parametric_stage(...)` calls as needed.

## Output Checkpoints

Each run exports intermediate `.ply` meshes to `OUT_DIR` with RGB vertex colors encoding initial SMAL template coordinates for visual correspondence inspection in CloudCompare or MeshLab:

| File                                       | Stage                                              |
| :----------------------------------------- | :------------------------------------------------- |
| `output.ply`                               | Converted target scan with fixed normals           |
| `model_colored.ply`                        | Unaligned SMAL template with rainbow vertex colors |
| `model_centered.ply` / `mesh_centered.ply` | Origin-centered template and target scan           |
| `model_scaled.ply`                         | RMS-scaled SMAL template                           |
| `model_rotated.ply`                        | Coarse PCA-aligned template                        |
| `model_rigid.ply`                          | Result after rigid ICP alignment                   |
| `model_phase1.ply`                         | Parametric fit (stiff joint regularization)        |
| `model_phase2.ply`                         | Parametric fit (relaxed joint regularization)      |
| `model_refined.ply`                        | Final per-vertex Laplacian-refined mesh            |
