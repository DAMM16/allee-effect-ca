"""Vecindades de los tercios: geometría calculada una vez, fuera de la simulación."""
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from ca_model import neighborhood_offsets
from fragmentation import barrier_columns


class GrowingNeighborhoods(NamedTuple):
    # Layout [altura-1, vecino, celda] para lecturas contiguas entre hilos GPU.
    indices: np.ndarray
    degrees: np.ndarray


@lru_cache(maxsize=16)
def growing_neighborhoods(L, radius=1, kind='moore'):
    """Listas de vecinos para alturas 1..L-1; sin estado ni regla B/S.

    Los índices son locales a una réplica. Las entradas no utilizadas son -1.
    Se reutilizan entre todas las reglas, densidades iniciales y réplicas.
    Altura L no necesita tabla: se actualizan tres franjas con borde cero.
    """
    walls = barrier_columns(L, 'vertical_thirds')
    offsets = neighborhood_offsets(radius, kind)
    area, z = L * L, len(offsets)
    if area > np.iinfo(np.int32).max:
        raise ValueError('La grilla excede el rango de los índices precalculados')
    row, col = np.indices((L, L), dtype=np.int64).reshape(2, area)
    neighbors = np.full((z, area), -1, dtype=np.int32)
    first_blocked = np.full((z, area), L + 1, dtype=np.int64)
    for k, (di, dj) in enumerate(offsets):
        i, j = row + di, col + dj
        valid = (i >= 0) & (i < L) & (j >= 0) & (j < L)
        neighbors[k, valid] = i[valid] * L + j[valid]
        if dj == 0:
            continue
        # Orientar siempre de izquierda a derecha mantiene denominador positivo.
        lc, lr = (col, row) if dj > 0 else (j, i)
        rr = i if dj > 0 else row
        width = abs(dj)
        for wall in walls:
            crossing = valid & ((col < wall) != (j < wall))
            numerator = ((2 * lr + 1) * width
                         + (rr - lr) * (2 * wall - 2 * lc - 1))
            # Bloquea únicamente si altura > y_intersección; tocar punta permitido.
            blocked_at = numerator // (2 * width) + 1
            first_blocked[k, crossing] = np.minimum(
                first_blocked[k, crossing], blocked_at[crossing])
    indices = np.full((L - 1, z, area), -1, dtype=np.int32)
    degrees = np.empty((L - 1, area), dtype=np.int32)
    cell_indices = np.broadcast_to(np.arange(area), (z, area))
    for h in range(1, L):
        allowed = (neighbors >= 0) & (h < first_blocked)
        slot = np.cumsum(allowed, axis=0) - 1
        indices[h - 1, slot[allowed], cell_indices[allowed]] = neighbors[allowed]
        degrees[h - 1] = allowed.sum(axis=0)
    indices.setflags(write=False)
    degrees.setflags(write=False)
    return GrowingNeighborhoods(indices, degrees)
