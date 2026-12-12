"""End-to-end DP training for the tied embedding/projection model.

The chain is identical to the linear engine (sampling plan -> per-sample
gradients -> cross-parameter norms -> clipped contribution -> cross-process
merge -> noisy optimizer commit -> privacy ledger); only the per-sample
gradient differs.  Because the shared table appears exactly once in the flat
layout and each per-sample gradient is the *net* gradient (embedding-side and
projection-side contributions summed), the whole table is normed and clipped
once per sample, and no parameter sharding can split or double-count its
contribution.
"""
import multiprocessing
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import clip as clip_mod
from . import merge as merge_mod
from . import noise as noise_mod
from . import norms as norms_mod
from . import tied as tied_mod
from .account import Accountant
from .commit import SGD
from .data import TiedDataset
from .engine import InjectedFailure
from .plan import FixedBatchSampler
from .state import load as load_checkpoint_file
from .state import save as save_checkpoint_file
from .types import Contribution, StepPlan, StepResult


@dataclass
class TiedEngineConfig:
    steps: int = 8
    batch: int = 64
    chunk_size: int = 0
    workers: int = 1
    mode: str = "replica"  # replica | shard
    sigma: float = 0.1
    clip: float = 1.0
    lr: float = 0.5
    beta: float = 0.0
    delta: float = 1e-5
    seed: int = 7


class TiedEngine:
    def __init__(self, dataset: TiedDataset, params: np.ndarray, config: TiedEngineConfig,
                 accountant: Optional[Accountant] = None):
        self.dataset = dataset
        self.config = config
        self.optimizer = SGD(params, lr=config.lr, beta=config.beta, step=0)
        self.sampler = FixedBatchSampler(len(dataset), config.batch, config.seed)
        self.accountant = accountant or Accountant(
            delta=config.delta, sigma=config.sigma, q_default=float(config.batch) / len(dataset)
        )

    # ------------------------------------------------------------------
    # plans and workers
    # ------------------------------------------------------------------
    def next_plan(self) -> StepPlan:
        return self.sampler.plan(self.optimizer.step)

    def _replica_payloads(self, plan: StepPlan, workers: int):
        payloads = []
        for w in range(workers):
            refs = plan.shard(workers, w)
            if not refs:
                records = np.zeros(0, dtype=np.int64)
            else:
                records = np.asarray([s.record for s in refs], dtype=np.int64)
            payloads.append({
                "records": records,
                "params": self.optimizer.params,
                "tokens": self.dataset.tokens,
                "y": self.dataset.y,
                "classes": self.dataset.classes,
                "dim": self.dataset.dim,
                "clip": self.config.clip,
                "chunk_size": self.config.chunk_size,
            })
        return payloads

    def _shard_bounds(self, workers: int):
        size = self.optimizer.params.size
        base = size // workers
        rem = size % workers
        bounds = []
        start = 0
        for w in range(workers):
            stop = start + base + (1 if w < rem else 0)
            bounds.append((start, stop))
            start = stop
        return bounds

    def _shard_payload(self, plan, records, start, stop, phase, factors=None):
        return {
            "records": records,
            "params": self.optimizer.params,
            "tokens": self.dataset.tokens,
            "y": self.dataset.y,
            "classes": self.dataset.classes,
            "dim": self.dataset.dim,
            "clip": self.config.clip,
            "start": start,
            "stop": stop,
            "phase": phase,
            "factors": factors,
            "seed": self.config.seed,
            "key": plan.local_step,
            "size": self.optimizer.params.size,
            "sigma": self.config.sigma,
        }

    # ------------------------------------------------------------------
    # one logical step
    # ------------------------------------------------------------------
    def run_step(self, plan: StepPlan, workers: Optional[int] = None,
                 mode: Optional[str] = None, failpoint: Optional[str] = None) -> StepResult:
        workers = int(workers or self.config.workers)
        mode = mode or self.config.mode
        if workers < 1:
            raise ValueError("workers must be positive")
        if mode == "replica":
            result = self._step_replica(plan, workers)
        elif mode == "shard":
            if workers > self.optimizer.params.size:
                raise ValueError("too many shards for the parameter vector")
            result = self._step_shard(plan, workers)
        else:
            raise ValueError("unknown mode: %r" % (mode,))
        return self._commit(plan, result, failpoint)

    def _step_replica(self, plan: StepPlan, workers: int):
        payloads = self._replica_payloads(plan, workers)
        if workers == 1:
            outs = [_tied_replica_worker(payloads[0])]
        else:
            ctx = multiprocessing.get_context("spawn")
            with ctx.Pool(processes=workers) as pool:
                outs = pool.map(_tied_replica_worker, payloads)
        means = [o["mean"] for o in outs if o["count"] > 0]
        grad = merge_mod.merge_replica_means(
            [Contribution(plan.step, i, 0, 0, 0, m, 0) for i, m in enumerate(means)]
        )
        loss_sum = sum(o["loss_sum"] for o in outs)
        return {
            "grad": grad,
            "noise": None,
            "noise_included": False,
            "loss": loss_sum / float(max(1, sum(o["count"] for o in outs))),
            "batch": sum(o["count"] for o in outs),
            "clip_factors": np.asarray([], dtype=np.float64),
        }

    def _global_shard_norms(self, plan: StepPlan, workers: int):
        """Phase 1: per-sample whole-table norms via a cross-shard reduction.

        The net gradient is formed per sample *before* any shard slice is
        taken, so summing the disjoint shard squared-norm partials yields the
        exact whole-table norm once.  Changing the shard count repartitions
        the slices but cannot split or double-count the shared table's
        contribution, so the norms are invariant to the shard layout.
        """
        bounds = self._shard_bounds(workers)
        all_records = np.asarray([s.record for s in plan.samples], dtype=np.int64)
        payloads = [self._shard_payload(plan, all_records, a, b, 1) for (a, b) in bounds]
        if workers == 1:
            outs = [_tied_shard_worker(payloads[0])]
        else:
            ctx = multiprocessing.get_context("spawn")
            with ctx.Pool(processes=workers) as pool:
                outs = pool.map(_tied_shard_worker, payloads)
        parts = [np.asarray(o["norm_sq"], dtype=np.float64) for o in outs]
        total_sq = norms_mod.combine_shard_norms_sq(parts)
        return np.sqrt(np.maximum(total_sq, 0.0)), outs

    def _step_shard(self, plan: StepPlan, workers: int):
        norms, outs1 = self._global_shard_norms(plan, workers)
        factors = np.where(
            norms <= self.config.clip,
            1.0,
            self.config.clip / np.maximum(norms, 1e-300),
        )
        bounds = self._shard_bounds(workers)
        all_records = np.asarray([s.record for s in plan.samples], dtype=np.int64)
        payloads = [self._shard_payload(plan, all_records, a, b, 2, factors) for (a, b) in bounds]
        if workers == 1:
            outs2 = [_tied_shard_worker(payloads[0])]
        else:
            ctx = multiprocessing.get_context("spawn")
            with ctx.Pool(processes=workers) as pool:
                outs2 = pool.map(_tied_shard_worker, payloads)
        full = np.zeros(self.optimizer.params.size, dtype=np.float64)
        for o in outs2:
            full[int(o["start"]):int(o["stop"])] += np.asarray(o["values"], dtype=np.float64)
        batch = int(outs1[0]["count"])
        loss_sum = float(outs1[0]["loss_sum"])
        return {
            "grad": full,
            "noise": None,
            "noise_included": True,
            "loss": loss_sum / float(max(1, batch)),
            "batch": batch,
            "clip_factors": factors,
        }

    def _commit(self, plan: StepPlan, result, failpoint):
        noise = noise_mod.noise_vector(self.config.seed, plan.local_step, self.optimizer.params.size)
        # Same release convention as the linear engine: noise is scaled for the
        # clipped sum and then added to the averaged gradient.
        if result.get("noise_included"):
            update = result["grad"]
        else:
            update = result["grad"] + noise * (self.config.sigma * self.config.clip)
        self.accountant.charge(plan.q)
        if failpoint == "after_charge":
            raise InjectedFailure("injected after charge")
        if failpoint == "before_apply":
            raise InjectedFailure("injected before apply")
        self.optimizer.apply(update)
        if failpoint == "after_apply":
            raise InjectedFailure("injected after apply")
        return StepResult(
            step=plan.step,
            batch=int(result["batch"]),
            loss=float(result["loss"]),
            grad=np.asarray(result["grad"], dtype=np.float64),
            update=update,
            noise=noise,
            clip_factors=result["clip_factors"],
            epsilon=self.accountant.epsilon(),
            params_norm=float(np.linalg.norm(self.optimizer.params)),
        )

    # ------------------------------------------------------------------
    # checkpoint / report
    # ------------------------------------------------------------------
    def save(self, path) -> None:
        save_checkpoint_file(
            path,
            params=self.optimizer.params,
            step=self.optimizer.step,
            spent_epsilon=self.accountant.epsilon(),
            extra={"seed": self.config.seed, "batch": self.config.batch, "model": "tied"},
        )

    def load(self, path) -> dict:
        state = load_checkpoint_file(path)
        self.optimizer.params = np.asarray(state["params"], dtype=np.float64).copy()
        self.optimizer.step = int(state["step"])
        self.optimizer.version += 1
        return state

    def report(self) -> dict:
        rep = self.accountant.report()
        rep.update({
            "step": self.optimizer.step,
            "params_norm": float(np.linalg.norm(self.optimizer.params)),
            "sampler_epoch": self.sampler._epoch,
            "sampler_pos": self.sampler._pos,
        })
        return rep


# ----------------------------------------------------------------------
# top-level worker functions (spawn-safe)
# ----------------------------------------------------------------------
def _tied_replica_worker(payload):
    params = tied_mod.unflatten_tied(payload["params"], payload["classes"], payload["dim"])
    records = np.asarray(payload["records"], dtype=np.int64)
    if records.size == 0:
        size = payload["params"].size
        return {"mean": np.zeros(size, dtype=np.float64), "count": 0, "loss_sum": 0.0}
    tokens = payload["tokens"][records]
    y = payload["y"][records]
    g, losses = tied_mod.per_sample_grads(params, tokens, y)
    chunk_sums = []
    counts = []
    for start, stop in clip_mod.chunk_bounds(g.shape[0], payload["chunk_size"]):
        gg = g[start:stop]
        if gg.shape[0] == 0:
            continue
        factors = norms_mod.clip_factors(gg, payload["clip"])
        chunk_sums.append(clip_mod.clipped_sum(gg, factors))
        counts.append(gg.shape[0])
    return {
        "mean": clip_mod.mean_of_chunk_means(chunk_sums, counts),
        "count": int(g.shape[0]),
        "loss_sum": float(np.sum(losses)),
    }


def _tied_shard_worker(payload):
    params = tied_mod.unflatten_tied(payload["params"], payload["classes"], payload["dim"])
    records = np.asarray(payload["records"], dtype=np.int64)
    start = int(payload["start"])
    stop = int(payload["stop"])
    if records.size == 0:
        return {
            "norm_sq": np.zeros(0, dtype=np.float64),
            "count": 0,
            "loss_sum": 0.0,
            "values": np.zeros(max(0, stop - start), dtype=np.float64),
            "start": start,
            "stop": stop,
        }
    tokens = payload["tokens"][records]
    y = payload["y"][records]
    g, losses = tied_mod.per_sample_grads(params, tokens, y)
    local = g[:, start:stop]
    if payload["phase"] == 1:
        return {
            "norm_sq": norms_mod.shard_norm_sq_partials(local),
            "count": int(g.shape[0]),
            "loss_sum": float(np.sum(losses)),
            "values": None,
            "start": start,
            "stop": stop,
        }
    factors = np.asarray(payload["factors"], dtype=np.float64)
    local_sum = clip_mod.clipped_sum(local, factors)
    noise = noise_mod.noise_for_range(
        int(payload["seed"]), int(payload["key"]), int(payload["size"]), start, stop
    )
    values = local_sum / float(max(1, int(records.size))) + noise * (
        float(payload["sigma"]) * float(payload["clip"])
    )
    return {
        "norm_sq": None,
        "count": int(g.shape[0]),
        "loss_sum": float(np.sum(losses)),
        "values": values,
        "start": start,
        "stop": stop,
    }
