"""Referencia CPU para barreras verticales crecientes, centrales o en tercios."""
import numpy as np

from ca_model import neighborhood_offsets


def barrier_columns(L, fragmentation='vertical'):
    """Posiciones entre columnas: x=k separa columnas k-1 y k (base cero)."""
    if fragmentation not in {'none', 'vertical', 'vertical_thirds'}:
        raise ValueError('fragmentation debe ser none, vertical o vertical_thirds')
    minimum = {'none': 1, 'vertical': 2, 'vertical_thirds': 3}[fragmentation]
    if not isinstance(L, (int, np.integer)) or L < minimum:
        raise ValueError(f'{fragmentation} requiere L entero >= {minimum}')
    if fragmentation == 'none':
        return ()
    if fragmentation == 'vertical':
        return (L // 2,)
    return (L // 3, (2 * L) // 3)


def count_neighbors_vertical(grid, height, radius=1, kind='moore', fragmentation='vertical'):
    """Borde cero; tocar el extremo inferior del muro no bloquea.

    Centros de celdas (col+0.5, row+0.5). Muros 0<=y<height.
    vertical: x=L//2. vertical_thirds: x=L//3 y x=(2*L)//3.
    Se bloquea el vecino si el segmento cruza cualquiera de los muros.
    Implementación directa de referencia, no optimizada.
    """
    grid = np.asarray(grid)
    if grid.ndim != 2 or grid.shape[0] != grid.shape[1] or grid.shape[0] < 2:
        raise ValueError('Se requiere una grilla cuadrada con L>=2')
    L = len(grid)
    if not isinstance(height, (int, np.integer)) or not 0 <= height <= L:
        raise ValueError('height debe ser entero entre 0 y L')
    walls = barrier_columns(L, fragmentation)
    counts = np.zeros_like(grid, dtype=np.int64)
    offsets = neighborhood_offsets(radius, kind)
    for row in range(L):
        for col in range(L):
            for di, dj in offsets:
                i, j = row + di, col + dj
                if not (0 <= i < L and 0 <= j < L):
                    continue
                blocked = False
                for wall in walls:
                    if (col < wall) != (j < wall):
                        fraction = (wall - (col + .5)) / (j - col)
                        crossing_y = row + .5 + fraction * (i - row)
                        if crossing_y < height:
                            blocked = True
                            break
                if not blocked:
                    counts[row, col] += grid[i, j]
    return counts


def step_vertical(grid, rule, height, radius=1, kind='moore', fragmentation='vertical'):
    counts = count_neighbors_vertical(grid, height, radius, kind, fragmentation)
    return np.where(grid, np.isin(counts, list(rule.survival)),
                    np.isin(counts, list(rule.birth))).astype(np.uint8)
