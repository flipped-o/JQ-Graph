import math

try:
    import openmesh as om
except ImportError:
    om = None
from sklearn.neighbors import KDTree
import numpy as np


def _next_ring(mesh, last_ring, other):
    res = []

    def is_new_vertex(idx):
        return (idx not in last_ring and idx not in other and idx not in res)

    for vh1 in last_ring:
        vh1 = om.VertexHandle(vh1)
        after_last_ring = False
        for vh2 in mesh.vv(vh1):
            if after_last_ring:
                if is_new_vertex(vh2.idx()):
                    res.append(vh2.idx())
            if vh2.idx() in last_ring:
                after_last_ring = True
        for vh2 in mesh.vv(vh1):
            if vh2.idx() in last_ring:
                break
            if is_new_vertex(vh2.idx()):
                res.append(vh2.idx())
    return res


def extract_spirals(mesh, seq_length, dilation=1):
    if om is None:
        raise ImportError("openmesh is required for mesh-based spiral extraction")
    # output: spirals.size() = [N, seq_length]
    spirals = []
    for vh0 in mesh.vertices():
        reference_one_ring = []
        for vh1 in mesh.vv(vh0):
            reference_one_ring.append(vh1.idx())
        spiral = [vh0.idx()]
        one_ring = list(reference_one_ring)
        last_ring = one_ring
        next_ring = _next_ring(mesh, last_ring, spiral)
        spiral.extend(last_ring)
        while len(spiral) + len(next_ring) < seq_length * dilation:
            if len(next_ring) == 0:
                break
            last_ring = next_ring
            next_ring = _next_ring(mesh, last_ring, spiral)
            spiral.extend(last_ring)
        if len(next_ring) > 0:
            spiral.extend(next_ring)
        else:
            kdt = KDTree(mesh.points(), metric='euclidean')
            spiral = kdt.query(np.expand_dims(mesh.points()[spiral[0]],
                                              axis=0),
                               k=seq_length * dilation,
                               return_distance=False).tolist()
            spiral = [item for subspiral in spiral for item in subspiral]
        spirals.append(spiral[:seq_length * dilation][::dilation])
    return spirals


def _build_adjacency(face, n_vertices):
    adjacency = [set() for _ in range(n_vertices)]
    for tri in np.asarray(face, dtype=np.int64):
        a, b, c = tri.tolist()
        adjacency[a].update([b, c])
        adjacency[b].update([a, c])
        adjacency[c].update([a, b])
    return adjacency


def _vertex_normal(vidx, vertices, face, adjacency):
    verts = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(face, dtype=np.int64)
    normal = np.zeros(3, dtype=np.float32)
    for tri in faces:
        if vidx not in tri:
            continue
        p0, p1, p2 = verts[tri]
        normal += np.cross(p1 - p0, p2 - p0)
    norm = np.linalg.norm(normal)
    if norm < 1e-8:
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return (normal / norm).astype(np.float32)


def _ordered_neighbors(vidx, adjacency, vertices, face):
    neighbors = list(adjacency[vidx])
    if not neighbors:
        return []

    center = np.asarray(vertices, dtype=np.float32)[vidx]
    normal = _vertex_normal(vidx, vertices, face, adjacency)
    ref = None
    for nb in neighbors:
        vec = np.asarray(vertices, dtype=np.float32)[nb] - center
        vec = vec - np.dot(vec, normal) * normal
        norm = np.linalg.norm(vec)
        if norm > 1e-8:
            ref = vec / norm
            break
    if ref is None:
        neighbors.sort(key=lambda i: (np.linalg.norm(np.asarray(vertices, dtype=np.float32)[i] - center), i))
        return neighbors

    ortho = np.cross(normal, ref)
    ortho_norm = np.linalg.norm(ortho)
    if ortho_norm < 1e-8:
        neighbors.sort(key=lambda i: (np.linalg.norm(np.asarray(vertices, dtype=np.float32)[i] - center), i))
        return neighbors
    ortho = ortho / ortho_norm

    def angle(nb):
        vec = np.asarray(vertices, dtype=np.float32)[nb] - center
        vec = vec - np.dot(vec, normal) * normal
        norm = np.linalg.norm(vec)
        if norm < 1e-8:
            return (math.pi, 0.0, nb)
        vec = vec / norm
        return (math.atan2(np.dot(vec, ortho), np.dot(vec, ref)), norm, nb)

    neighbors.sort(key=angle)
    return neighbors


def _next_ring_from_adjacency(adjacency, ordered_neighbors_cache, last_ring, other):
    result = []
    seen = set(other)
    for vidx in last_ring:
        for nb in ordered_neighbors_cache[vidx]:
            if nb in seen:
                continue
            seen.add(nb)
            result.append(nb)
    return result


def extract_spirals_from_face_vertices(face, vertices, seq_length, dilation=1):
    face = np.asarray(face, dtype=np.int64)
    vertices = np.asarray(vertices, dtype=np.float32)
    n_vertices = vertices.shape[0]
    adjacency = _build_adjacency(face, n_vertices)
    ordered_neighbors_cache = {
        idx: _ordered_neighbors(idx, adjacency, vertices, face)
        for idx in range(n_vertices)
    }

    spirals = []
    for center_idx in range(n_vertices):
        spiral = [center_idx]
        one_ring = list(ordered_neighbors_cache[center_idx])
        last_ring = one_ring
        next_ring = _next_ring_from_adjacency(adjacency, ordered_neighbors_cache, last_ring, spiral)
        spiral.extend(last_ring)
        while len(spiral) + len(next_ring) < seq_length * dilation:
            if len(next_ring) == 0:
                break
            last_ring = next_ring
            next_ring = _next_ring_from_adjacency(adjacency, ordered_neighbors_cache, last_ring, spiral)
            spiral.extend(last_ring)
        if len(next_ring) > 0:
            spiral.extend(next_ring)
        else:
            kdt = KDTree(vertices, metric="euclidean")
            spiral = kdt.query(
                np.expand_dims(vertices[spiral[0]], axis=0),
                k=seq_length * dilation,
                return_distance=False,
            ).tolist()
            spiral = [item for subspiral in spiral for item in subspiral]
        spirals.append(spiral[: seq_length * dilation][::dilation])
    return spirals
