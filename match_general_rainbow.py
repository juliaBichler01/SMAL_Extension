import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "models" / "smpl_model" / "smpl"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "models" / "smal_model"))

from models.smpl_model.smpl.smpl_webuser.serialization import load_model
from models.smal_model.my_mesh.mesh import myMesh
import pickle as pkl
import chumpy as ch

from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

import trimesh

from itertools import permutations, product
from scipy.sparse import csr_matrix, diags, eye

# Load the .glb file (force='mesh' merges multiple sub-meshes into one)
mesh = trimesh.load("scans/input_scans/hippo_model.glb", force="mesh")

# Calculate the target normals
mesh.fix_normals()
target_normals = np.array(mesh.vertex_normals)

# Export to .ply (defaults to binary; use encoding='ascii' if needed)
Path("scans/output_scans").mkdir(parents=True, exist_ok=True)
mesh.export("scans/output_scans/output.ply") 

# Load the SMAL model 
model_path = 'models/smal_model/smal_CVPR2017.pkl'
model = load_model(model_path)
print("Loaded the model")

print("---------------------------------") 
m = myMesh(v=model.r, f=model.f)
m.save_ply('scans/output_scans/smal_mean_shape.ply')
print("saved mean shape")
 
# Load PLY 
print("---------------------------------")    
m.load_from_ply('./scans/output_scans/output.ply')
print("Loaded the mesh")

print("Target faces shape:", np.array(m.f).shape)

# Compare Vertex Numbers
print("---------------------------------") 
print("Compare mesh shapes:")
print("Model:", np.array(model.r).shape)
print("Mesh:", np.array(m.v).shape)

# Compare Bounding Boxes
print("---------------------------------") 
print("Compare bounding boxes:")
min_x_model = model.r[:,0].min()
min_y_model = model.r[:,1].min()
min_z_model = model.r[:,2].min()
max_x_model = model.r[:,0].max()
max_y_model = model.r[:,1].max()
max_z_model = model.r[:,2].max()

min_x_mesh = m.v[:,0].min()
min_y_mesh = m.v[:,1].min()
min_z_mesh = m.v[:,2].min()
max_x_mesh = m.v[:,0].max()
max_y_mesh = m.v[:,1].max()
max_z_mesh = m.v[:,2].max()

v_min_model = np.array([min_x_model, min_y_model, min_z_model])
v_max_model = np.array([max_x_model, max_y_model, max_z_model])

v_min_mesh = np.array([min_x_mesh, min_y_mesh, min_z_mesh])
v_max_mesh = np.array([max_x_mesh, max_y_mesh, max_z_mesh])

print("Model:", [min_x_model, min_y_model, min_z_model, max_x_model, max_y_model, max_z_model])
print("Mesh:", [min_x_mesh, min_y_mesh, min_z_mesh, max_x_mesh, max_y_mesh, max_z_mesh])

# Create Color Map
initial_vertices = np.array(model.r)
color_map = (initial_vertices - v_min_model) / (v_max_model - v_min_model + 1e-8)

m_color = myMesh(v=model.r, f=model.f, vc=color_map)
m_color.save_ply('scans/output_scans/model_colored.ply')
print("saved colored model")

# Center Model and Target
print("---------------------------------") 
print("Center Model and Target:")
model_center = initial_vertices.mean(axis=0)
mesh_center = m.v.mean(axis=0)

m.v -= mesh_center
model.trans[:] = -model_center

model_centered = myMesh(v=model.r, f=model.f, vc=color_map)
model_centered.save_ply('scans/output_scans/model_centered.ply')
print("saved centered model")

mesh_centered = myMesh(v=m.v, f=m.f)
mesh_centered.save_ply('scans/output_scans/mesh_centered.ply')
print("saved centered mesh")

# Fix General Scale
print("---------------------------------") 
print("Fix General Scale:")
model_rms = np.sqrt(np.mean(np.sum((initial_vertices - model_center) ** 2, axis=1)))
mesh_rms = np.sqrt(np.mean(np.sum(m.v ** 2, axis=1)))
scale_factor = float(mesh_rms / model_rms)
scale = ch.array([scale_factor])

scaled_model = model * scale

model_scaled = myMesh(v=scaled_model.r, f=model.f, vc=color_map)
model_scaled.save_ply('scans/output_scans/model_scaled.ply')
print("saved scaled model")

# Fix General Rotation
print("---------------------------------") 
print("Fix General Rotation:")

# Get first three PCA axes
def get_pca_axes(verts):
  centered = verts - verts.mean(axis=0)
  cov = np.cov(centered, rowvar=False) 
  eigvals, eigvecs = np.linalg.eigh(cov)
  # Sort from largest variance to smallest variance
  order = np.argsort(eigvals)[::-1]
  return eigvecs[:, order]

tree = cKDTree(m.v)
v_centered = np.array(scaled_model.r)

axes_model = np.eye(3)
axes_target = get_pca_axes(m.v)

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
    d_t2m = cKDTree(v_rot).query(m.v[::4])[0].mean()
    
    err = d_m2t + d_t2m

    if err < best_err:
      best_err = err
      best_rotvec = rotvec.copy()
      
model.pose[:3] = best_rotvec
model.trans[:] = 0
v_rot_final = np.array(model.r)

model.trans[:] = -v_rot_final.mean(axis=0)

model_rotated = myMesh(v=scaled_model.r, f=model.f, vc=color_map)
model_rotated.save_ply('scans/output_scans/model_rotated.ply')
print("saved rotated model")

# Rigid ICP Alignment
print("---------------------------------") 
print("Rigid ICP Alignment:")

for it in range(15):
  v_curr = np.array(scaled_model.r)
  _, idx = tree.query(v_curr)
  objectives = {'data': scaled_model - m.v[idx], 'pose_reg': 50.0 * model.pose[3:]}
  
  ch.minimize(objectives, x0=[model.pose, model.trans, scale], method='dogleg', options={'maxiter': 5})
  
model_rigid = myMesh(v=scaled_model.r, f=model.f, vc=color_map)
model_rigid.save_ply('scans/output_scans/model_rigid.ply')
print("saved rigid model")

# Non-Rigid Shape and Pose Fitting
print("---------------------------------") 
print("Non-Rigid Shape and Pose Fitting:")
step = max(1, len(m.v) // 4000)
target_sub = m.v[::step]
target_sub_normals = target_normals[::step]

# Phase 1:
for it in range(12):
  v_curr = np.array(scaled_model.r)
  _, idx_m2t = tree.query(v_curr)
  _, idx_t2m = cKDTree(v_curr).query(target_sub)
  
  temp_mesh = trimesh.Trimesh(vertices=v_curr, faces=model.f, process=False)
  model_normals = np.array(temp_mesh.vertex_normals)
  
  dots_m2t = np.sum(model_normals * target_normals[idx_m2t], axis=1)
  valid_m2t = np.where(dots_m2t > 0.2)[0]
  dots_t2m = np.sum(target_sub_normals * model_normals[idx_t2m], axis=1)
  valid_t2m = np.where(dots_t2m > 0.2)[0]
  
  if len(valid_m2t) == 0: valid_m2t = np.arange(len(v_curr))
  if len(valid_t2m) == 0: valid_t2m = np.arange(len(target_sub))
  
  objectives = {'m2t': (scaled_model[valid_m2t] - m.v[idx_m2t[valid_m2t]]) * (1.0 / scale_factor),
                't2m': (scaled_model[idx_t2m[valid_t2m]] - target_sub[valid_t2m]) * (0.7 / scale_factor),
                'pose_reg': 20.0 * model.pose[3:], 
                'betas_reg': 1.6 * model.betas}
  
  ch.minimize(objectives, x0=[model.betas, model.pose, model.trans, scale], method='dogleg', options={'maxiter': 5})
  
model_phase1 = myMesh(v=scaled_model.r, f=model.f, vc=color_map)
model_phase1.save_ply('scans/output_scans/model_phase1.ply')
print("saved phase1 model")

# Phase 2:
for it in range(12):
  v_curr = np.array(scaled_model.r)
  _, idx_m2t = tree.query(v_curr)
  _, idx_t2m = cKDTree(v_curr).query(target_sub)
  
  temp_mesh = trimesh.Trimesh(vertices=v_curr, faces=model.f, process=False)
  model_normals = np.array(temp_mesh.vertex_normals)
  
  dots_m2t = np.sum(model_normals * target_normals[idx_m2t], axis=1)
  valid_m2t = np.where(dots_m2t > 0.2)[0]
  dots_t2m = np.sum(target_sub_normals * model_normals[idx_t2m], axis=1)
  valid_t2m = np.where(dots_t2m > 0.2)[0]
  
  if len(valid_m2t) == 0: valid_m2t = np.arange(len(v_curr))
  if len(valid_t2m) == 0: valid_t2m = np.arange(len(target_sub))
  
  objectives = {'m2t': (scaled_model[valid_m2t] - m.v[idx_m2t[valid_m2t]]) * (1.0 / scale_factor), 
                't2m': (scaled_model[idx_t2m[valid_t2m]] - target_sub[valid_t2m]) * (0.7 / scale_factor),
                'pose_reg': 5.0 * model.pose[3:], 
                'betas_reg': 1.6 * model.betas}
  
  ch.minimize(objectives, x0=[model.betas, model.pose, model.trans, scale], method='dogleg', options={'maxiter': 5})
  
model_phase2 = myMesh(v=scaled_model.r, f=model.f, vc=color_map)
model_phase2.save_ply('scans/output_scans/model_phase2.ply')
print("saved phase2 model")

# Phase 3:
offsets = ch.zeros(scaled_model.shape)
refined_model = scaled_model + offsets

all_edges = np.vstack([model.f[:, [0, 1]], model.f[:, [1, 2]], model.f[:, [2, 0]]])
sorted_edges = np.sort(all_edges, axis=1)
edges = np.unique(sorted_edges, axis=0)
e0 = edges[:, 0]
e1 = edges[:, 1]

# Calculate the Sparse Laplacian Matrix
n_verts = scaled_model.shape[0]
rows = np.concatenate([e0, e1])
cols = np.concatenate([e1, e0])
A = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_verts, n_verts))
deg = np.array(A.sum(axis=1)).ravel()
inv_deg = 1.0 / np.maximum(deg, 1)
L = eye(n_verts, format='csr') - diags(inv_deg) @ A
laplacian_diff = ch.vstack([L.dot(offsets[:, 0]), L.dot(offsets[:, 1]), L.dot(offsets[:, 2])]).T

for it in range(15):
  progress = it / 14.0
  dist_mult = 0.18 - progress * (0.18 - 0.07)
  max_dist = dist_mult * scale_factor
  
  v_curr = np.array(refined_model.r)
  dists_m2t, idx_m2t = tree.query(v_curr)
  dists_t2m, idx_t2m = cKDTree(v_curr).query(target_sub)
  
  temp_mesh = trimesh.Trimesh(vertices=v_curr, faces=model.f, process=False)
  model_normals = np.array(temp_mesh.vertex_normals)
  
  dots_m2t = np.sum(model_normals * target_normals[idx_m2t], axis=1)
  valid_m2t = np.where((dots_m2t > 0.2) & (dists_m2t < max_dist))[0]
  dots_t2m = np.sum(target_sub_normals * model_normals[idx_t2m], axis=1)
  valid_t2m = np.where((dots_t2m > 0.2) & (dists_t2m < max_dist))[0]
  
  if len(valid_m2t) == 0: valid_m2t = np.arange(len(v_curr))
  if len(valid_t2m) == 0: valid_t2m = np.arange(len(target_sub))
  
  objectives = {'m2t': refined_model[valid_m2t] - m.v[idx_m2t[valid_m2t]], 
                't2m': (refined_model[idx_t2m[valid_t2m]] - target_sub[valid_t2m]) * 0.4,
                'laplacian_reg': 4.0 * laplacian_diff, 
                'edge_reg': 1.2 * (offsets[e0] - offsets[e1]),
                'offset_reg': 0.02 * offsets}
  
  ch.minimize(objectives, x0=[offsets], method='dogleg', options={'maxiter': 5})
  
model_refined = myMesh(v=refined_model.r, f=model.f, vc=color_map)
model_refined.save_ply('scans/output_scans/model_refined.ply')
print("saved refined model")