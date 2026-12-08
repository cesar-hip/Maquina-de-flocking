"""Spline resampling, PCA/spectral clustering, low-support rejection and matching."""
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.distance import cdist
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.cluster.vq import kmeans2
from scipy.optimize import linear_sum_assignment


# RESULTADOS DEL AGRUPAMIENTO
# Mantener juntas las trayectorias, sus etiquetas, los indicadores de conservación y los representantes.
@dataclass
class Clusters:
    paths: list
    labels: np.ndarray
    keep: np.ndarray
    representatives: list
    representative_keep: np.ndarray


# REPRESENTACIÓN COMPARABLE DE LAS TRAYECTORIAS
# Interpolar al mismo número de puntos antes de comparar sus formas mediante PCA.
def resample(path, count):
    path = np.asarray(path, dtype=float)
    if len(path) == 1:
        return np.repeat(path, count, axis=0)
    return CubicSpline(np.linspace(0, 1, len(path)), path)(np.linspace(0, 1, count))


def pca(data, variance=0.999, max_components=20):
    mean = data.mean(axis=0)
    centered = data - mean
    u, s, vt = np.linalg.svd(centered, full_matrices=False)
    if np.sum(s*s) < 1e-20:
        return np.zeros((len(data), 1)), data.copy()
    q = min(max_components, len(s), int(np.searchsorted(
        np.cumsum(s*s) / np.sum(s*s), variance)) + 1)
    scores = u[:, :q] * s[:q]
    return scores, scores @ vt[:q] + mean


# AGRUPAMIENTO ESPECTRAL
# Convertir similitudes en un grafo y usar su Laplaciano para estimar y separar los grupos.
def _spectral(scores, sigma, threshold, rng, squared):
    if len(scores) <= 2 or np.max(np.ptp(scores, axis=0)) < 1e-12:
        return np.zeros(len(scores), dtype=int)
    distance = cdist(scores, scores, metric='sqeuclidean' if squared else 'euclidean')
    adjacency = np.exp(-distance / (2*sigma*sigma))
    np.fill_diagonal(adjacency, 0)
    laplacian = np.diag(adjacency.sum(axis=1)) - adjacency
    eigenvalues, eigenvectors = np.linalg.eigh(laplacian)
    k = max(1, int(np.sum(eigenvalues < threshold)))
    if k == 1:
        return np.zeros(len(scores), dtype=int)
    if k == len(scores):
        return np.arange(k)
    # Multiple starts replace MATLAB kmeans(..., 'Replicates', 500).
    features = eigenvectors[:, :k]
    best, best_error = None, np.inf
    for _ in range(20):
        centres, labels = kmeans2(features, k, iter=100, minit='++',
                                 seed=int(rng.integers(2**31-1)))
        error = np.sum((features-centres[labels])**2)
        if error < best_error:
            best, best_error = labels, error
    return best


def cluster_paths(paths, mode='legacy', min_fraction=None, endpoint_distance=2.0,
                  sigma=1.8, eigen_threshold=None, random_seed=0):
    """legacy: endpoint single-linkage + shape PCA/SC + per-group reconstruction.

    paper: global 99%-variance PCA and squared-distance Gaussian affinity.
    Both use unnormalized L=D-A, its smallest eigenvectors and k-means.
    Output labels index resampled paths in input order, including rejected groups.
    """
    if mode not in ('legacy', 'paper'):
        raise ValueError('mode must be legacy or paper')
    fraction = (0.03 if mode == 'legacy' else 0.05) if min_fraction is None else min_fraction
    threshold = (0.1 if mode == 'legacy' else 0.3) if eigen_threshold is None else eigen_threshold
    if not 0 <= fraction <= 1 or sigma <= 0 or threshold <= 0 or endpoint_distance <= 0:
        raise ValueError('Invalid clustering parameters')
    if not paths:
        return Clusters([], np.empty(0, int), np.empty(0, bool), [], np.empty(0, bool))
    for path in paths:
        if np.asarray(path).ndim != 2 or np.asarray(path).shape[1] != 3 or not len(path):
            raise ValueError('Each path must have shape (N,3), N>0')
        if not np.all(np.isfinite(path)):
            raise ValueError('Paths must be finite')
    # Igualar el número de puntos; legacy separa primero por extremos y paper analiza el conjunto.
    size = max(map(len, paths))
    curves = np.array([resample(p, size) for p in paths])
    flat = curves.reshape(len(curves), -1)
    rng = np.random.default_rng(random_seed)
    if mode == 'legacy' and len(paths) > 2:
        groups = fcluster(linkage(curves[:, -1], method='single'),
                          endpoint_distance, criterion='distance')
    else:
        groups = np.ones(len(paths), dtype=int)
    # Extraer características de forma con PCA y asignar las etiquetas de los grupos.
    labels = np.zeros(len(paths), int)
    offset = 0
    for group in np.unique(groups):
        ids = np.flatnonzero(groups == group)
        scores, _ = pca(flat[ids], variance=0.999 if mode == 'legacy' else 0.99,
                        max_components=20 if mode == 'legacy' else min(flat[ids].shape))
        sublabels = _spectral(scores, sigma, threshold, rng, squared=mode == 'paper')
        labels[ids] = sublabels + offset
        offset += int(sublabels.max()) + 1
    # Evaluar el soporte de cada grupo y calcular sus trayectorias representativas.
    # En legacy también se reconstruyen mediante PCA los grupos de más de dos fibras.
    representatives, supported = [], []
    keep = np.zeros(len(paths), dtype=bool)
    for label in np.unique(labels):
        ids = np.flatnonzero(labels == label)
        if mode == 'legacy' and len(ids) > 2:
            _, reconstructed = pca(flat[ids])
            curves[ids] = reconstructed.reshape(len(ids), size, 3)
        ok = len(ids) / len(paths) >= fraction
        keep[ids] = ok
        representatives.append(curves[ids].mean(axis=0))
        supported.append(ok)
    return Clusters(list(curves), labels, keep, representatives, np.array(supported))


def match_halves(forward, backward):
    """MATLAB matching: Hungarian assignment of starts, nearest reuse for excess.

    Corresponding seed voxels must be processed separately. Preserve unpaired
    one-sided bundles if an entire direction was rejected.
    """
    if not forward:
        return [p.copy() for p in backward]
    if not backward:
        return [p.copy() for p in forward]
    if len(forward) < len(backward):
        return [p[::-1].copy() for p in match_halves(backward, forward)]
    # Emparejar por proximidad de los puntos iniciales mediante asignación húngara.
    # Si sobran trayectorias, reutilizar la contraparte más cercana.
    distance = cdist(np.array([p[0] for p in forward]), np.array([p[0] for p in backward]))
    row, col = linear_sum_assignment(distance)
    pairing = distance.argmin(axis=1)
    pairing[row] = col
    # Invertir el sentido de la mitad negativa y concatenarla con la positiva.
    joined = []
    for i, j in enumerate(pairing):
        b = backward[j][::-1]
        f = forward[i]
        # Remove the seed only when the actual positions coincide.
        joined.append(np.vstack((b, f[1:] if np.allclose(b[-1], f[0]) else f)))
    return joined
