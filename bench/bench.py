import sys
sys.path.insert(0, "src")
from schedforge import Scheduler, make_cluster, make_workload

POLICIES = [
    ("fifo+firstfit, no backfill", dict(ordering="fifo", placement="firstfit",
                                        backfill=False, preemption=False)),
    ("fifo+firstfit+backfill", dict(ordering="fifo", placement="firstfit",
                                    backfill=True, preemption=False)),
    ("priority+bestfit", dict(ordering="priority", placement="bestfit")),
    ("drf+bestfit", dict(ordering="drf", placement="bestfit")),
    ("drf+spread", dict(ordering="drf", placement="spread")),
]


def run(name, kw, n_jobs=200, seed=7):
    s = Scheduler(**kw)
    for n in make_cluster(20, seed=seed):
        s.add_node(n)
    for j in make_workload(n_jobs, seed=seed):
        s.submit(j)
    s.run(max_ticks=10000)
    s.check_invariants()
    m = s.metrics()
    print(f"{name:28s} makespan={m['makespan']:5d} done={m['jobs_done']}/{m['jobs_total']} "
          f"mean_wait={m['mean_wait']:6.1f} max_wait={m['max_wait']:4d} "
          f"util_cpu={m['util_cpu']:.2f} util_gpu={m['util_gpu']:.2f} "
          f"jain_wait={m['jain_wait']:.3f} frag={m['fragmentation']:.2f} "
          f"preempt={m['preemptions']}")
    return m


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    for name, kw in POLICIES:
        run(name, kw, n_jobs=n)
