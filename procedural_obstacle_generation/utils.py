import numpy as np
from skimage import measure
import trimesh

def marching_cubes_mesh(occ, spacing):
    if occ.sum() == 0:
        raise ValueError("occupancy is empty.")
    verts, faces, normals, _ = measure.marching_cubes(occ.astype(np.uint8), level=0.5, spacing=spacing)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals, process=True)
    return mesh
