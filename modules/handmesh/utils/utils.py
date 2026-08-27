import torch
import os
import numpy as np

try:
    import openmesh as om
except ImportError:
    om = None


def makedirs(folder):
    if not os.path.exists(folder):
        os.makedirs(folder)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def to_edge_index(mat):
    return torch.LongTensor(np.vstack(mat.nonzero()))


def to_sparse(spmat):
    return torch.sparse.FloatTensor(
        torch.LongTensor([spmat.tocoo().row,
                          spmat.tocoo().col]),
        torch.FloatTensor(spmat.tocoo().data), torch.Size(spmat.tocoo().shape))


def preprocess_spiral(face, seq_length, vertices=None, dilation=1):
    from .generate_spiral_seq import extract_spirals, extract_spirals_from_face_vertices
    assert face.shape[1] == 3
    if om is not None:
        if vertices is not None:
            mesh = om.TriMesh(np.array(vertices), np.array(face))
        else:
            n_vertices = face.max() + 1
            mesh = om.TriMesh(np.ones([n_vertices, 3]), np.array(face))
        spirals = torch.tensor(
            extract_spirals(mesh, seq_length=seq_length, dilation=dilation))
    else:
        spirals = torch.tensor(
            extract_spirals_from_face_vertices(
                np.array(face),
                np.array(vertices) if vertices is not None else np.ones([face.max() + 1, 3]),
                seq_length=seq_length,
                dilation=dilation,
            )
        )
    return spirals

