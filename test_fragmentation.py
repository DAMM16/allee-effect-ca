"""Geometría del muro y comparación completa CPU/GPU por paso."""
import unittest
import numpy as np

from ca_model import BSRule, count_neighbors
from fragmentation import barrier_columns, count_neighbors_vertical, step_vertical
from thirds_neighborhoods import growing_neighborhoods


class Geometry(unittest.TestCase):
    def test_thirds_positions(self):
        for L, expected in [(3, (1, 2)), (10, (3, 6)), (20, (6, 13)),
                            (30, (10, 20)), (40, (13, 26))]:
            self.assertEqual(barrier_columns(L, 'vertical_thirds'), expected)
        with self.assertRaises(ValueError):
            barrier_columns(2, 'vertical_thirds')

    def test_thirds_tip_at_each_wall(self):
        for wall in barrier_columns(10, 'vertical_thirds'):
            grid = np.zeros((10, 10), dtype=np.uint8)
            grid[0, wall] = 1
            counts = count_neighbors_vertical(grid, 1, fragmentation='vertical_thirds')
            self.assertEqual(counts[0, wall-1], 0)
            self.assertEqual(counts[1, wall-1], 1)
            counts = count_neighbors_vertical(grid, 2, fragmentation='vertical_thirds')
            self.assertEqual(counts[1, wall-1], 0)

    def test_thirds_long_segment_must_check_both_walls(self):
        # L=6: x=2 y x=4. El segmento cruza a alturas 3 y 1.
        for target, neighbor in [((3, 1), (0, 4)), ((0, 4), (3, 1))]:
            grid = np.zeros((6, 6), dtype=np.uint8)
            grid[neighbor] = 1
            self.assertEqual(count_neighbors_vertical(grid, 1, 3,
                             fragmentation='vertical_thirds')[target], 1)
            self.assertEqual(count_neighbors_vertical(grid, 2, 3,
                             fragmentation='vertical_thirds')[target], 0)

    def test_thirds_no_wall_and_complete_walls(self):
        for L in [3, 5, 6, 10]:
            grid = (np.random.default_rng(L).random((L, L)) < .5).astype(np.uint8)
            walls = barrier_columns(L, 'vertical_thirds')
            for r in [1, 2, 3]:
                for kind in ['moore', 'von_neumann']:
                    np.testing.assert_array_equal(
                        count_neighbors_vertical(grid, 0, r, kind, 'vertical_thirds'),
                        count_neighbors(grid, r, kind))
                    expected = np.concatenate([count_neighbors(part, r, kind)
                                               for part in np.split(grid, walls, axis=1)], axis=1)
                    np.testing.assert_array_equal(
                        count_neighbors_vertical(grid, L, r, kind, 'vertical_thirds'), expected)

    def test_tip_and_horizontal(self):
        grid = np.zeros((8, 8), dtype=np.uint8)
        grid[0, 4] = 1
        counts = count_neighbors_vertical(grid, 1)
        self.assertEqual(counts[0, 3], 0)
        self.assertEqual(counts[1, 3], 1)  # Diagonal que toca el extremo.
        self.assertEqual(count_neighbors_vertical(grid, 2)[1, 3], 0)

    def test_long_diagonals(self):
        grid = np.zeros((8, 8), dtype=np.uint8)
        grid[0, 5] = 1
        self.assertEqual(count_neighbors_vertical(grid, 1, 3)[1, 3], 1)
        self.assertEqual(count_neighbors_vertical(grid, 2, 3)[1, 3], 0)

    def test_no_wall_and_complete_wall(self):
        for L in [5, 6]:
            grid = (np.random.default_rng(L).random((L, L)) < .5).astype(np.uint8)
            for r in [1, 2, 3]:
                for kind in ['moore', 'von_neumann']:
                    np.testing.assert_array_equal(count_neighbors_vertical(grid, 0, r, kind),
                                                  count_neighbors(grid, r, kind))
                    middle = L // 2
                    expected = np.concatenate([count_neighbors(grid[:, :middle], r, kind),
                                               count_neighbors(grid[:, middle:], r, kind)], axis=1)
                    np.testing.assert_array_equal(count_neighbors_vertical(grid, L, r, kind), expected)


class GrowingTables(unittest.TestCase):
    def test_lists_match_geometry_for_every_source_cell(self):
        # Bases unitarias: verifica cada arista dirigida, no solo sumas aleatorias.
        L = 5
        for radius in [1, 2, 3]:
            for kind in ['moore', 'von_neumann']:
                plan = growing_neighborhoods(L, radius, kind)
                self.assertIs(plan, growing_neighborhoods(L, radius, kind))
                for height in range(1, L):
                    indices = plan.indices[height-1]
                    degree = plan.degrees[height-1]
                    for cell in range(L*L):
                        active = indices[:degree[cell], cell]
                        self.assertEqual(len(active), len(set(active)))
                        self.assertTrue(np.all((0 <= active) & (active < L*L)))
                        self.assertTrue(np.all(indices[degree[cell]:, cell] == -1))
                    for source in range(L*L):
                        grid = np.zeros((L, L), dtype=np.uint8)
                        grid.flat[source] = 1
                        counts = (indices == source).sum(axis=0).reshape(L, L)
                        expected = count_neighbors_vertical(grid, height, radius, kind,
                                                             'vertical_thirds')
                        np.testing.assert_array_equal(counts, expected)

    def test_requested_sizes_and_final_growth_step(self):
        for L in [10, 20, 30, 40]:
            grid = (np.random.default_rng(L).random((L, L)) < .5).astype(np.uint8)
            for radius in [1, 2, 3]:
                plan = growing_neighborhoods(L, radius)
                for height in [1, L//2, L-1]:
                    indices = plan.indices[height-1]
                    counts = (grid.ravel()[np.maximum(indices, 0)] * (indices >= 0)).sum(axis=0)
                    expected = count_neighbors_vertical(grid, height, radius,
                                                         fragmentation='vertical_thirds')
                    np.testing.assert_array_equal(counts.reshape(L, L), expected)


class GPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import pycuda.driver as cuda
            cuda.init()
            if not cuda.Device.count():
                raise unittest.SkipTest('No hay GPU CUDA')
        except (ImportError, RuntimeError) as exc:
            raise unittest.SkipTest(str(exc))

    def test_states_and_trajectories(self):
        from ca_pycuda import _runtime, simulate_batch_gpu
        _, ga, module = _runtime()
        advance = module.get_function('advance')
        rule = BSRule.from_iterables([0, 2, 3], [1, 2, 3, 5])
        for L in [2, 5, 6]:
            for radius in [1, 2, 3]:
                for kind in ['moore', 'von_neumann']:
                    with self.subTest(L=L, radius=radius, kind=kind):
                        initial = (np.random.default_rng(42).random((2, L, L)) < .5).astype(np.uint8)
                        cpu = initial.copy()
                        current = ga.to_gpu(initial)
                        following = ga.empty_like(current)
                        tables = [ga.to_gpu(np.isin(np.arange((2*radius+1)**2), list(values)).astype(np.uint8))
                                  for values in [rule.birth, rule.survival]]
                        history = [cpu.mean(axis=(1, 2))]
                        for t in range(L+2):
                            height = min(t+1, L)
                            cpu = np.stack([step_vertical(g, rule, height, radius, kind) for g in cpu])
                            advance(current, following, *tables, np.int32(L), np.int64(initial.size),
                                    np.int32(radius), np.int32(kind == 'von_neumann'), np.int32(0),
                                    np.int32(height),
                                    block=(256, 1, 1), grid=(1, 1, 1))
                            np.testing.assert_array_equal(following.get(), cpu)
                            current, following = following, current
                            history.append(cpu.mean(axis=(1, 2)))
                        result = simulate_batch_gpu(L, rule, .5, L+2, 2, radius, kind,
                                                    initial_grids=initial, fragmentation='vertical',
                                                    record_trajectories=True)
                        np.testing.assert_allclose(result['trajectories'], np.array(history).T, atol=1e-7)

    def test_thirds_states_and_trajectories(self):
        from ca_pycuda import _runtime, _thirds_launcher, simulate_batch_gpu
        _, ga, module = _runtime()
        rule = BSRule.from_iterables([0, 2, 3], [1, 2, 3, 5])
        for L in [3, 5, 6, 10]:
            for radius in [1, 2, 3]:
                for kind in ['moore', 'von_neumann']:
                    with self.subTest(L=L, radius=radius, kind=kind):
                        initial = (np.random.default_rng(42).random((2, L, L)) < .5).astype(np.uint8)
                        cpu = initial.copy()
                        current = ga.to_gpu(initial)
                        following = ga.empty_like(current)
                        advance_thirds = _thirds_launcher(L, radius, kind, initial.size)
                        tables = [ga.to_gpu(np.isin(np.arange((2*radius+1)**2), list(values)).astype(np.uint8))
                                  for values in [rule.birth, rule.survival]]
                        history = [cpu.mean(axis=(1, 2))]
                        for t in range(L+2):
                            height = min(t+1, L)
                            cpu = np.stack([step_vertical(g, rule, height, radius, kind,
                                                          'vertical_thirds') for g in cpu])
                            advance_thirds(current, following, *tables, height)
                            np.testing.assert_array_equal(following.get(), cpu)
                            current, following = following, current
                            history.append(cpu.mean(axis=(1, 2)))
                        result = simulate_batch_gpu(L, rule, .5, L+2, 2, radius, kind,
                                                    initial_grids=initial, fragmentation='vertical_thirds',
                                                    record_trajectories=True)
                        np.testing.assert_allclose(result['trajectories'], np.array(history).T, atol=1e-7)


if __name__ == '__main__':
    unittest.main()
