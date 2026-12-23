"""Backend PyCUDA: un hilo por celda, conteo y actualización fusionados."""
from functools import lru_cache

import numpy as np

from ca_model import BSRule, neighborhood_size
from fragmentation import barrier_columns


@lru_cache(maxsize=1)
def _runtime():
    import pycuda.autoprimaryctx  # Mantiene vivo el contexto durante el proceso.
    import pycuda.driver as cuda
    import pycuda.gpuarray as ga
    from pycuda.compiler import SourceModule

    module = SourceModule(r'''
    __global__ void advance(const unsigned char *src, unsigned char *dst,
                            const unsigned char *birth, const unsigned char *survival,
                            int L, long long total, int radius, int von_neumann,
                            int periodic, int barrier_height) {
        long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total) return;
        long long area = (long long)L * L;
        long long base = (idx / area) * area;
        int row = (idx % area) / L, col = idx % L;
        int count = 0;
        for (int di = -radius; di <= radius; ++di) {
            for (int dj = -radius; dj <= radius; ++dj) {
                if ((di == 0 && dj == 0) ||
                    (von_neumann && abs(di) + abs(dj) > radius)) continue;
                int i = row + di, j = col + dj;
                if (periodic) {
                    i = ((i % L) + L) % L;
                    j = ((j % L) + L) % L;
                } else if (i < 0 || i >= L || j < 0 || j >= L) continue;
                // Solo el caso original de un muro central usa esta geometría.
                int middle = L / 2;
                if (barrier_height > 0 && ((col < middle) != (j < middle))) {
                    int lc = col < middle ? col : j;
                    int lr = col < middle ? row : i;
                    int rc = col < middle ? j : col;
                    int rr = col < middle ? i : row;
                    long long width = rc - lc;
                    long long crossing = (2LL * lr + 1) * width
                        + (long long)(rr - lr) * (2LL * middle - 2LL * lc - 1);
                    if (crossing < 2LL * barrier_height * width) continue;
                }
                count += src[base + (long long)i * L + j];
            }
        }
        dst[idx] = src[idx] ? survival[count] : birth[count];
    }

    __global__ void advance_thirds_growing(
            const unsigned char *src, unsigned char *dst,
            const unsigned char *birth, const unsigned char *survival,
            const int *neighbors, const int *degrees,
            int area, int z, int height, long long total) {
        long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total) return;
        int cell = idx % area;
        long long base = idx - cell;
        long long slice = (long long)(height - 1) * area;
        int degree = degrees[slice + cell];
        long long start = slice * z + cell;
        int count = 0;
        // No hay cruces geométricos, decisiones de lado ni bordes en este bucle.
        for (int k = 0; k < degree; ++k)
            count += src[base + neighbors[start + (long long)k * area]];
        dst[idx] = src[idx] ? survival[count] : birth[count];
    }

    __global__ void advance_thirds_complete(
            const unsigned char *src, unsigned char *dst,
            const unsigned char *birth, const unsigned char *survival,
            int L, long long total, int radius, int von_neumann,
            int wall0, int wall1) {
        long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total) return;
        long long area = (long long)L * L;
        long long base = (idx / area) * area;
        int row = (idx % area) / L, col = idx % L;
        // Elegir la franja una sola vez por celda. Cada franja tiene borde cero.
        int left = col < wall0 ? 0 : (col < wall1 ? wall0 : wall1);
        int right = col < wall0 ? wall0 : (col < wall1 ? wall1 : L);
        int di0 = max(-radius, -row), di1 = min(radius, L - 1 - row);
        int dj0 = max(-radius, left - col), dj1 = min(radius, right - 1 - col);
        int count = 0;
        for (int di = di0; di <= di1; ++di) {
            for (int dj = dj0; dj <= dj1; ++dj) {
                if ((di == 0 && dj == 0) ||
                    (von_neumann && abs(di) + abs(dj) > radius)) continue;
                count += src[base + (long long)(row + di) * L + col + dj];
            }
        }
        dst[idx] = src[idx] ? survival[count] : birth[count];
    }

    __global__ void density(const unsigned char *grid, float *history,
                            long long area, int stride, int t) {
        __shared__ unsigned long long sums[256];
        unsigned long long sum = 0;
        long long base = (long long)blockIdx.x * area;
        for (long long i = threadIdx.x; i < area; i += blockDim.x)
            sum += grid[base + i];
        sums[threadIdx.x] = sum;
        __syncthreads();
        for (int offset = 128; offset > 0; offset /= 2) {
            if (threadIdx.x < offset) sums[threadIdx.x] += sums[threadIdx.x + offset];
            __syncthreads();
        }
        if (threadIdx.x == 0)
            history[(long long)blockIdx.x * stride + t] = (float)sums[0] / area;
    }
    ''')
    return cuda, ga, module


@lru_cache(maxsize=16)
def _thirds_tables(L, radius, kind):
    """Una transferencia por geometría; caché compartida por reglas y réplicas."""
    from thirds_neighborhoods import growing_neighborhoods
    plan = growing_neighborhoods(L, radius, kind)
    _, ga, _ = _runtime()
    return ga.to_gpu(plan.indices), ga.to_gpu(plan.degrees)


def _thirds_launcher(L, radius, kind, total):
    """Preparar argumentos una vez por lote; la altura decide el kernel."""
    _, _, module = _runtime()
    neighbors, degrees = _thirds_tables(L, radius, kind)
    growing = module.get_function('advance_thirds_growing')
    complete = module.get_function('advance_thirds_complete')
    wall0, wall1 = barrier_columns(L, 'vertical_thirds')
    launch = dict(block=(256, 1, 1), grid=((total + 255) // 256, 1, 1))
    growing_args = (neighbors, degrees, np.int32(L * L),
                    np.int32(neighborhood_size(radius, kind)))
    complete_args = (np.int32(L), np.int64(total), np.int32(radius),
                     np.int32(kind == 'von_neumann'), np.int32(wall0), np.int32(wall1))

    def advance_thirds(current, following, birth, survival, height):
        if height < L:
            growing(current, following, birth, survival, *growing_args,
                    np.int32(height), np.int64(total), **launch)
        else:
            complete(current, following, birth, survival, *complete_args, **launch)
    return advance_thirds


def gpu_info():
    cuda, _, _ = _runtime()
    device = cuda.Context.get_device()
    free, total = cuda.mem_get_info()
    device_id = next(i for i in range(cuda.Device.count())
                     if cuda.Device(i).pci_bus_id() == device.pci_bus_id())
    return dict(device_id=device_id, name=device.name(),
                free_memory_GB=free / 1024**3, total_memory_GB=total / 1024**3)


def simulate_batch_gpu(L: int, rule: BSRule, rho0: float, steps: int,
                       replicates: int, radius: int = 1, kind: str = "moore",
                       seed: int | None = None, tail: int = 50,
                       eps: float = 1e-2, record_trajectories: bool = False,
                       boundary: str = "zero", initial_grids: np.ndarray | None = None,
                       fragmentation: str = "none"):
    """Misma interfaz y métricas que ca_gpu; estados uint8 residentes en GPU.

    Inicializa con NumPy. La misma semilla no implica las mismas grillas
    que CuPy, que utiliza otro generador. Las densidades se transfieren
    al terminar; las métricas finales se calculan en CPU.
    vertical: muro entre columnas L//2-1 y L//2, altura min(t,L)
    antes de producir el estado t (t>=1). Solo admite borde cero y L>=2.
    vertical_thirds: dos muros x=L//3 y x=(2*L)//3, misma altura min(t,L),
    que crecen simultáneamente. Solo admite borde cero y L>=3.
    Durante el crecimiento consulta vecindades precalculadas; desde t=L
    actualiza tres franjas independientes sin geometría de intersecciones.
    """
    if L < 1 or replicates < 1 or steps < 0 or tail < 1:
        raise ValueError("L, replicates y tail deben ser positivos; steps >= 0")
    if not 0 <= rho0 <= 1:
        raise ValueError("rho0 debe estar entre 0 y 1")
    if boundary not in {"zero", "periodic"}:
        raise ValueError("boundary debe ser 'zero' o 'periodic'")
    walls = barrier_columns(L, fragmentation)
    if walls and boundary != "zero":
        raise ValueError("Las barreras verticales requieren boundary='zero'")
    z = neighborhood_size(radius, kind)
    cuda, ga, module = _runtime()
    rng = np.random.default_rng(seed)
    if initial_grids is None:
        initial = (rng.random((replicates, L, L)) < rho0).astype(np.uint8)
    else:
        initial = np.asarray(initial_grids)
        if initial.shape != (replicates, L, L) or not np.isin(initial, [0, 1]).all():
            raise ValueError("initial_grids debe tener forma (replicates, L, L) y estados 0/1")
        initial = np.ascontiguousarray(initial, dtype=np.uint8)
    current = ga.to_gpu(initial)
    following = ga.empty_like(current)
    tables = []
    for values in (rule.birth, rule.survival):
        table = np.zeros(z + 1, dtype=np.uint8)
        for value in values:
            if 0 <= value <= z:
                table[value] = 1
        tables.append(ga.to_gpu(table))
    history = ga.empty((replicates, steps + 1), np.float32)
    advance = module.get_function("advance")
    density = module.get_function("density")
    total = replicates * L * L
    thirds = (_thirds_launcher(L, radius, kind, total)
              if fragmentation == 'vertical_thirds' and steps > 0 else None)
    for t in range(steps + 1):
        density(current, history, np.int64(L * L), np.int32(steps + 1),
                np.int32(t), block=(256, 1, 1), grid=(replicates, 1, 1))
        if t < steps:
            if thirds is not None:
                thirds(current, following, *tables, min(t + 1, L))
            else:
                advance(current, following, *tables, np.int32(L), np.int64(total),
                        np.int32(radius), np.int32(kind == "von_neumann"),
                        np.int32(boundary == "periodic"),
                        np.int32(min(t + 1, L) if fragmentation == 'vertical' else 0),
                        block=(256, 1, 1),
                        grid=((total + 255) // 256, 1, 1))
            current, following = following, current
    trajectories = history.get()
    tail_values = trajectories[:, -min(tail, steps + 1):]
    means = tail_values.mean(axis=1)
    result = dict(survived=(means > eps).astype(np.uint8),
                  rho_final_mean=means, rho_final_sd=tail_values.std(axis=1),
                  rho_min=trajectories.min(axis=1), rho_max=trajectories.max(axis=1),
                  rho0_realized=trajectories[:, 0].copy())
    if record_trajectories:
        result["trajectories"] = trajectories
    return result
