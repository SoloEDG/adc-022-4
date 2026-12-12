import time
import tracemalloc
import unittest

import numpy as np

from dptrain import grads as grads_mod
from dptrain import noise as noise_mod
from dptrain import norms as norms_mod
from dptrain import reference as ref
from dptrain import tied as tied_mod
from dptrain.data import synthetic, tied_synthetic
from dptrain.engine import Engine, EngineConfig
from dptrain.plan import FixedBatchSampler
from dptrain.tied_engine import TiedEngine, TiedEngineConfig

# Fixed acceptance workload: 16 classes, 8 dims, 256 records, fixed seeds.
CLASSES = 16
DIM = 8
N = 256
DATA_SEED = 11
PARAM_SEED = 5
ENGINE_SEED = 9


def _workload():
    data = tied_synthetic(n=N, classes=CLASSES, dim=DIM, seed=DATA_SEED)
    params = tied_mod.init_tied(CLASSES, DIM, seed=PARAM_SEED)
    return data, params


def _plan(batch=64):
    sampler = FixedBatchSampler(N, batch, seed=ENGINE_SEED)
    return sampler.plan(0)


class TestTiedGradient(unittest.TestCase):
    def setUp(self):
        self.data, self.params = _workload()
        self.flat = self.params.flat()

    def test_analytic_matches_finite_difference(self):
        for record in (0, 5, 17, 200):
            a = ref.tied_sample_gradient(record, self.flat, self.data, CLASSES, DIM)
            b = ref.finite_difference_tied(record, self.flat, self.data, CLASSES, DIM)
            self.assertLess(float(np.max(np.abs(a - b))), 1e-7)

    def test_vectorized_matches_loop(self):
        tokens = self.data.tokens[:40]
        y = self.data.y[:40]
        g_vec, _ = tied_mod.per_sample_grads(self.params, tokens, y)
        for i in range(tokens.shape[0]):
            _, g_loop = tied_mod.loss_and_grad_single(self.params, int(tokens[i]), int(y[i]))
            self.assertLess(float(np.max(np.abs(g_vec[i] - g_loop))), 1e-12)

    def test_net_gradient_summed_before_norm(self):
        # The point of the integration: the shared table is normed once on the
        # NET gradient, not as two separately-normed contributions.
        token = int(self.data.tokens[3])
        y = int(self.data.y[3])
        g_proj, g_emb, g_bias, _ = tied_mod.gradient_contributions(self.params, token, y)
        net = np.concatenate([(g_proj + g_emb).ravel(), g_bias])
        naive = np.concatenate([g_proj.ravel(), g_emb.ravel(), g_bias])
        net_norm = float(np.linalg.norm(net))
        naive_norm = float(np.linalg.norm(naive))
        # The engine/reference gradient is the net gradient.
        _, grad = tied_mod.loss_and_grad_single(self.params, token, y)
        self.assertAlmostEqual(float(np.linalg.norm(grad)), net_norm, places=12)
        # A naive split layout is a genuinely different (and wrong) semantics.
        self.assertGreater(abs(naive_norm - net_norm), 1e-6)


class TestTiedNormsAndShards(unittest.TestCase):
    """Acceptance on the fixed 16-class / 8-dim / 256-record workload."""

    def setUp(self):
        self.data, self.params = _workload()
        self.flat = self.params.flat()
        self.clip = 0.5
        self.sigma = 0.3

    def _engine(self, **kw):
        base = dict(steps=1, batch=64, clip=self.clip, sigma=self.sigma,
                    lr=0.5, seed=ENGINE_SEED)
        base.update(kw)
        return TiedEngine(self.data, self.flat, TiedEngineConfig(**base))

    def test_per_sample_norms_match_reference(self):
        plan = _plan()
        ref_norms = ref.dense_sample_norms_tied(plan, self.flat, self.data, CLASSES, DIM)
        p = tied_mod.unflatten_tied(self.flat, CLASSES, DIM)
        rec = np.asarray(plan.records(), dtype=np.int64)
        g, _ = tied_mod.per_sample_grads(p, self.data.tokens[rec], self.data.y[rec])
        eng_norms = np.sqrt(np.einsum("ij,ij->i", g, g))
        self.assertLess(float(np.max(np.abs(eng_norms - ref_norms))), 1e-10)

    def test_shard_norms_invariant_to_shard_count(self):
        # Re-sharding must not split or double-count the shared table's net
        # contribution: the whole-table norm is identical for 1, 2, 3 shards.
        plan = _plan()
        ref_norms = ref.dense_sample_norms_tied(plan, self.flat, self.data, CLASSES, DIM)
        for workers in (1, 2, 3):
            eng = self._engine(mode="shard", workers=workers)
            norms, _ = eng._global_shard_norms(plan, workers)
            self.assertLess(float(np.max(np.abs(norms - ref_norms))), 1e-10)

    def test_clipped_update_matches_across_shards(self):
        plan = _plan()
        updates = []
        for workers in (1, 2, 3):
            eng = self._engine(mode="shard", workers=workers)
            res = eng.run_step(plan, workers=workers, mode="shard")
            updates.append(res.update)
        for u in updates[1:]:
            self.assertLess(float(np.max(np.abs(u - updates[0]))), 1e-12)

    def test_shard_update_matches_reference(self):
        plan = _plan()
        eng = self._engine(mode="shard", workers=2)
        res = eng.run_step(plan, workers=2, mode="shard")
        mean = ref.dense_clipped_mean_tied(plan, self.flat, self.data, self.clip, CLASSES, DIM)
        noise = noise_mod.noise_vector(ENGINE_SEED, plan.local_step, self.flat.size)
        expected = mean + noise * (self.sigma * self.clip)
        self.assertLess(float(np.max(np.abs(res.update - expected))), 1e-10)


class TestTiedTraining(unittest.TestCase):
    def test_training_reduces_loss(self):
        data, params = _workload()
        eng = TiedEngine(data, params.flat(), TiedEngineConfig(
            steps=5, batch=64, clip=1.0, sigma=0.0, lr=0.5, seed=ENGINE_SEED))
        losses = []
        for _ in range(8):
            r = eng.run_step(eng.next_plan())
            losses.append(r.loss)
        self.assertLess(losses[-1], losses[0])


class TestTiedPerformance(unittest.TestCase):
    """Same-scale budgets: 16 classes, 8 dims, 256 records, full-data step."""

    def test_step_time_within_3x_linear_baseline(self):
        data_lin = synthetic(n=N, dim=DIM, classes=CLASSES, seed=DATA_SEED)
        params_lin = grads_mod.init_params(CLASSES, DIM, seed=PARAM_SEED).flat()
        data_tied, tied_params = _workload()
        params_tied = tied_params.flat()

        def lin_step():
            e = Engine(data_lin, params_lin, EngineConfig(
                steps=1, batch=N, clip=0.5, sigma=0.0, lr=0.5, seed=ENGINE_SEED))
            e.run_step(e.next_plan())

        def tied_step():
            e = TiedEngine(data_tied, params_tied, TiedEngineConfig(
                steps=1, batch=N, clip=0.5, sigma=0.0, lr=0.5, seed=ENGINE_SEED))
            e.run_step(e.next_plan())

        def median_time(fn, repeat=7):
            fn()  # warmup
            times = []
            for _ in range(repeat):
                t = time.perf_counter()
                fn()
                times.append(time.perf_counter() - t)
            times.sort()
            return times[len(times) // 2]

        t_lin = median_time(lin_step)
        t_tied = median_time(tied_step)
        self.assertLess(t_tied, 3.0 * t_lin)

    def test_peak_memory_within_48_mib(self):
        data_tied, tied_params = _workload()
        eng = TiedEngine(data_tied, tied_params.flat(), TiedEngineConfig(
            steps=1, batch=N, clip=0.5, sigma=0.0, lr=0.5, seed=ENGINE_SEED))
        plan = eng.next_plan()
        tracemalloc.start()
        eng.run_step(plan)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.assertLess(peak, 48 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
