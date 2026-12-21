# schedforge

[![CI](https://github.com/vishals-3/schedforge/actions/workflows/ci.yml/badge.svg)](https://github.com/vishals-3/schedforge/actions/workflows/ci.yml)

A deterministic cluster-scheduler simulator in dependency-free
Python 3.11+: the Borg / Kubernetes / Kueue scheduling layer, modelled
tick by tick so policies can be compared exactly, seed by seed.

## What's implemented

- **Multi-resource placement** (CPU / memory / GPU) with three
  placement scorers: first-fit, best-fit (pack), spread (balance).
- **Dominant Resource Fairness (DRF)** across tenants, ordered by
  *cumulative* dominant-share service — instantaneous share resets
  when synchronized jobs finish in waves and lets a hog tenant
  re-grab the cluster (there is a regression test for exactly that).
- **Gang scheduling**: all-or-nothing placement for distributed
  training jobs, so a job never holds 3 of 4 GPUs while waiting.
- **Backfill** vs head-of-line blocking, **priority preemption**
  (evict strictly-lower-priority tasks only if the gang job then
  fits; victims restart with backoff, they are not killed), and
  **aging** so low-priority jobs are not starved by fresh arrivals.
- **Quotas** per tenant, **anti-affinity** (tasks on distinct nodes),
  **taints/tolerations**, and **node selectors** (e.g. GPU pool).
- **Node failure** rescheduling with exponential backoff and a retry
  budget; exhausted retries mark the task failed.
- **Metrics + invariant checker**: makespan, wait/turnaround,
  per-resource utilization, Jain fairness, fragmentation,
  preemption/reschedule counts; invariants assert no node is over
  capacity, allocation bookkeeping never drifts, anti-affinity and
  quotas hold.

## Quickstart

```python
import sys; sys.path.insert(0, "src")
from schedforge import Job, Resources, Scheduler, make_cluster, make_workload

s = Scheduler(ordering="drf", placement="bestfit")  # or fifo/priority
for node in make_cluster(20, seed=7):   # 5 GPU nodes (tainted), 15 CPU
    s.add_node(node)
for job in make_workload(200, seed=7):  # gang GPU + batch + services
    s.submit(job)
s.run()
s.check_invariants()
print(s.metrics())
```

## Tests and benchmarks

```bash
python3 -m unittest discover -s tests -v   # 12 tests
python3 bench/bench.py                     # 200 jobs; arg = job count
```

Measured (seed 7, 20 nodes, 200 jobs, all jobs complete under every
policy; GPU is the bottleneck resource, hence low CPU utilization):

| Policy | Makespan | Mean wait | Max wait | CPU util | GPU util |
|---|---:|---:|---:|---:|---:|
| fifo + first-fit, no backfill | 553 | 249.2 | 501 | 0.20 | 0.50 |
| fifo + first-fit + backfill | 613 | 62.3 | 561 | 0.18 | 0.46 |
| priority + best-fit | 613 | 53.3 | 561 | 0.18 | 0.46 |
| **drf + best-fit** | **515** | **52.4** | **463** | **0.21** | **0.54** |
| drf + spread | 592 | 63.4 | 540 | 0.18 | 0.47 |

Head-of-line blocking packs the GPU pool slightly better than
backfill (makespan 553 vs 613) at the cost of 4x mean wait — the
classic utilization/latency trade. DRF + best-fit wins both here by
keeping tenants' dominant shares balanced instead of letting one
tenant's gang jobs fragment the GPU nodes.

Tests cover: gang all-or-nothing, backfill vs head-of-line, DRF
beating FIFO for a small tenant behind a hog, preemption (urgent
gang job evicts, victims later complete), quota caps, anti-affinity
+ taints, node-failure reschedule and retry exhaustion, aging
against a stream of higher-priority arrivals, best-fit packing
tighter than spread, and the seeded workload under all orderings.

## Honest limits

- Simulator, not a real scheduler: no kubelet/container runtime, no
  network, tasks restart from scratch after preemption/failure
  (no checkpointing).
- Preemption is gang-job-triggered with a per-job cooldown; there is
  no preemption budget or victim PDB-style protection yet.
- One scheduler replica, no HA/leader election (see raftforge for
  that layer), no topology-aware (rack/zone) scoring beyond labels.
- DRF fairness is over cumulative dominant share; weighted DRF and
  hierarchical quotas are not implemented.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the scheduling pass design.
