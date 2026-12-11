__all__ = ["myMesh"]
from plyfile import PlyData, PlyElement
import numpy as np


class myMesh(object):
    """
    Attributes:
        v: Vx3 array of vertices
        f: Fx3 array of faces
        vc: Vx3 array of vertex colors
    """
    def __init__(self, v=None, f=None, filename=None, vc=None):
        self.v = None
        self.f = None
        self.vc = np.array([1.0, 0.0, 0.0])

        if v is not None:
            self.v = np.array(v, dtype=np.float64)
        if f is not None:
            self.f = np.require(f, dtype=np.uint32)

        if filename is not None:
            self.load_from_ply(filename)

        if vc is not None:
            vc_arr = np.asarray(vc)
            if vc_arr.ndim == 2 and vc_arr.shape[1] == 4:
                vc_arr = vc_arr[:, :3]  # Drop alpha channel if RGBA
            elif vc_arr.ndim == 1 and vc_arr.size >= 3 and self.v is not None:
                vc_arr = np.tile(vc_arr[:3], (len(self.v), 1))
            self.vc = vc_arr

        self.vn = None
        self.fn = None
        self.vf = None
        self.v_indexed_by_faces = None

    def load_from_ply(self, filename):
        plydata = PlyData.read(filename)
        self.plydata = plydata

        self.f = np.vstack(plydata['face'].data['vertex_indices'])
        v_data = plydata['vertex'].data
        x = v_data['x']
        y = v_data['y']
        z = v_data['z']
        self.v = np.zeros([x.size, 3])
        self.v[:, 0] = x
        self.v[:, 1] = y
        self.v[:, 2] = z

        prop_names = v_data.dtype.names or ()
        if {'red', 'green', 'blue'}.issubset(prop_names):
            self.vc = np.column_stack([v_data['red'], v_data['green'], v_data['blue']]) / 255.0

    def save_ply(self, filename):
        if self.vc is not None and self.vc.ndim == 2 and len(self.vc) == len(self.v):
            if np.issubdtype(self.vc.dtype, np.floating) and self.vc.max() <= 1.0:
                colors = np.clip(self.vc * 255.0, 0, 255).astype(np.uint8)
            else:
                colors = np.clip(self.vc, 0, 255).astype(np.uint8)

            vertex = np.array(
                [(*v, *c) for v, c in zip(self.v, colors)],
                dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                       ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
            )
            face = np.array(
                [(tuple(i),) for i in self.f],
                dtype=[('vertex_indices', 'i4', (3,))]
            )
        else:
            vertex = np.array([tuple(i) for i in self.v], dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4')])
            face = np.array(
                [(tuple(i), 255, 255, 255) for i in self.f],
                dtype=[('vertex_indices', 'i4', (3,)),
                       ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
            )

        el = PlyElement.describe(vertex, 'vertex')
        el2 = PlyElement.describe(face, 'face')
        plydata = PlyData([el, el2])
        plydata.write(filename)