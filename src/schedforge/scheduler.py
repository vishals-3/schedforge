"""schedforge: a deterministic cluster scheduler simulator.

Models the scheduling layer of Borg / Kubernetes / Kueue-style systems:
multi-resource (CPU / memory / GPU) placement, dominant-resource
fairness (DRF) across tenants, gang (all-or-nothing) scheduling,
backfill, priority preemption, quotas, anti-affinity, taints /
tolerations, node selectors, aging against starvation, and
node-failure rescheduling with exponential backoff.

Everything is tick-driven and seed-deterministic so scheduling policies
can be compared exactly, run by run.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum


@dataclass(frozen=True)
class Resources:
    cpu: float = 0.0
    mem: float = 0.0   # GiB
    gpu: float = 0.0

    def __add__(self, o: "Resources") -> "Resources":
        return Resources(self.cpu + o.cpu, self.mem + o.mem, self.gpu + o.gpu)

    def __sub__(self, o: "Resources") -> "Resources":
        return Resources(self.cpu - o.cpu, self.mem - o.mem, self.gpu - o.gpu)

    def fits_in(self, cap: "Resources") -> bool:
        return self.cpu <= cap.cpu + 1e-9 and self.mem <= cap.mem + 1e-9 \
            and self.gpu <= cap.gpu + 1e-9

    def dominant_share(self, total: "Resources") -> float:
        """Largest fraction of any single resource (the DRF measure)."""
        shares = []
        if total.cpu > 0:
            shares.append(self.cpu / total.cpu)
        if total.mem > 0:
            shares.append(self.mem / total.mem)
        if total.gpu > 0:
            shares.append(self.gpu / total.gpu)
        return max(shares) if shares else 0.0

    def scaled(self, k: float) -> "Resources":
        return Resources(self.cpu * k, self.mem * k, self.gpu * k)


class TaskState(Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"      # retries exhausted


@dataclass
class Node:
    id: str
    capacity: Resources
    labels: dict = field(default_factory=dict)
    taints: frozenset = frozenset()
    zone: str = "z1"
    alive: bool = True
    allocated: Resources = field(default_factory=Resources)

    @property
    def free(self) -> Resources:
        return self.capacity - self.allocated


@dataclass
class Task:
    job_id: str
    index: int
    demand: Resources
    duration: int                  # ticks of work
    remaining: int = 0
    state: TaskState = TaskState.PENDING
    node_id: str | None = None
    attempts: int = 0
    backoff_until: int = 0
    first_start: int | None = None

    def __post_init__(self):
        if self.remaining == 0:
            self.remaining = self.duration


@dataclass
class Job:
    id: str
    tenant: str
    tasks: int
    demand: Resources              # per task
    duration: int                  # ticks per task
    priority: int = 0              # higher wins; preempts lower
    gang: bool = False             # all tasks or none
    anti_affinity: bool = False    # tasks on distinct nodes
    node_selector: dict = field(default_factory=dict)
    tolerations: frozenset = frozenset()
    max_retries: int = 3
    submit_tick: int = 0
    task_objs: list = field(default_factory=list)

    @property
    def total_demand(self) -> Resources:
        return self.demand.scaled(self.tasks)

    @property
    def done(self) -> bool:
        return all(t.state in (TaskState.DONE, TaskState.FAILED)
                   for t in self.task_objs)

    @property
    def succeeded(self) -> bool:
        return all(t.state is TaskState.DONE for t in self.task_objs)


class Scheduler:
    """One scheduling policy configuration over a fixed cluster.

    ordering:  "fifo" (submit order, head-of-line unless backfill)
               "priority" (effective priority incl. aging)
               "drf" (tenant dominant share asc, then priority)
    placement: "firstfit" | "bestfit" (pack) | "spread" (balance)
    """

    def __init__(self, ordering="drf", placement="bestfit", backfill=True,
                 preemption=True, preempt_margin=1, aging_interval=20,
                 aging_cap=5, quotas=None):
        self.ordering = ordering
        self.placement = placement
        self.backfill = backfill
        self.preemption = preemption
        self.preempt_margin = preempt_margin
        self.aging_interval = aging_interval
        self.aging_cap = aging_cap
        self.quotas = quotas or {}       # tenant -> Resources cap (running)
        self.nodes: dict[str, Node] = {}
        self.jobs: dict[str, Job] = {}
        self.now = 0
        self.preemptions = 0
        self.reschedules = 0
        self._util_samples: list[Resources] = []   # allocated fraction
        self._completion_tick: dict[str, int] = {}
        self._tenant_service: dict[str, float] = {}  # cumulative dominant-share-ticks
        self._dirty = True
        self._last_preempt: dict[str, int] = {}

    # ---- cluster / workload -------------------------------------------
    def add_node(self, node: Node):
        self.nodes[node.id] = node

    def submit(self, job: Job):
        job.submit_tick = self.now
        job.task_objs = [Task(job.id, i, job.demand, job.duration)
                         for i in range(job.tasks)]
        self.jobs[job.id] = job
        self._dirty = True

    @property
    def total_capacity(self) -> Resources:
        t = Resources()
        for n in self.nodes.values():
            if n.alive:
                t = t + n.capacity
        return t

    def tenant_allocated(self, tenant: str) -> Resources:
        t = Resources()
        for j in self.jobs.values():
            if j.tenant != tenant:
                continue
            for task in j.task_objs:
                if task.state is TaskState.RUNNING:
                    t = t + task.demand
        return t

    def dominant_shares(self) -> dict[str, float]:
        """Instantaneous dominant share per tenant (one pass)."""
        cap = self.total_capacity
        alloc: dict[str, Resources] = {}
        for j in self.jobs.values():
            for task in j.task_objs:
                if task.state is TaskState.RUNNING:
                    alloc[j.tenant] = alloc.get(j.tenant, Resources()) + task.demand
        return {t: alloc.get(t, Resources()).dominant_share(cap)
                for t in {j.tenant for j in self.jobs.values()}}

    # ---- placement -----------------------------------------------------
    def _eligible(self, job: Job, node: Node, extra_alloc: dict,
                  placed_nodes: set) -> bool:
        if not node.alive:
            return False
        if not node.taints <= job.tolerations:
            return False
        if any(node.labels.get(k) != v for k, v in job.node_selector.items()):
            return False
        if job.anti_affinity and node.id in placed_nodes:
            return False
        used = node.allocated + extra_alloc.get(node.id, Resources())
        return job.demand.fits_in(node.capacity - used)

    def _score(self, job: Job, node: Node, extra_alloc: dict) -> float:
        used = node.allocated + extra_alloc.get(node.id, Resources())
        free_after = node.capacity - used - job.demand
        if self.placement == "bestfit":
            # pack: minimise dominant leftover fraction
            return free_after.dominant_share(node.capacity)
        if self.placement == "spread":
            # balance: maximise leftover -> minimise negative leftover
            return -free_after.dominant_share(node.capacity)
        return 0.0  # firstfit: node order decides

    def _try_place_job(self, job: Job, extra_alloc: dict,
                       quota_used: dict) -> list | None:
        """Tentatively place all pending tasks of a job.

        Returns [(task, node_id), ...] or None. For gang jobs this is
        all-or-nothing; for regular jobs partial placement is allowed
        and the returned list may be shorter than the pending count.
        Does not mutate scheduler state (extra_alloc/quota_used are
        caller-owned scratch the caller commits on success).
        """
        quota = self.quotas.get(job.tenant)
        pending = [t for t in job.task_objs
                   if t.state is TaskState.PENDING
                   and t.backoff_until <= self.now]
        if not pending:
            return []
        placed, placed_nodes = [], set()
        scratch = dict(extra_alloc)
        q_used = quota_used.get(job.tenant, Resources())
        for task in pending:
            if quota is not None and not (q_used + job.demand).fits_in(quota):
                break
            candidates = [n for n in self.nodes.values()
                          if self._eligible(job, n, scratch, placed_nodes)]
            if not candidates:
                break
            node = min(candidates,
                       key=lambda n: (self._score(job, n, scratch), n.id))
            placed.append((task, node.id))
            placed_nodes.add(node.id)
            scratch[node.id] = scratch.get(node.id, Resources()) + job.demand
            q_used = q_used + job.demand
        if job.gang and len(placed) < len(pending):
            return None
        if not placed:
            return None
        # commit scratch into caller's structures
        extra_alloc.clear()
        extra_alloc.update(scratch)
        quota_used[job.tenant] = q_used
        return placed

    def _commit(self, job: Job, placed: list):
        for task, node_id in placed:
            task.state = TaskState.RUNNING
            task.node_id = node_id
            task.attempts += 1
            if task.first_start is None:
                task.first_start = self.now
            node = self.nodes[node_id]
            node.allocated = node.allocated + task.demand

    def _evict(self, task: Task, backoff: int):
        node = self.nodes[task.node_id]
        node.allocated = node.allocated - task.demand
        task.state = TaskState.PENDING
        task.node_id = None
        task.remaining = task.duration      # no checkpointing: restart
        task.backoff_until = self.now + backoff

    # ---- ordering -------------------------------------------------------
    def _effective_priority(self, job: Job) -> float:
        wait = self.now - job.submit_tick
        aging = min(self.aging_cap, wait // self.aging_interval) \
            if self.aging_interval else 0
        return job.priority + aging

    def _ordered_pending_jobs(self) -> list[Job]:
        pending = [j for j in self.jobs.values() if not j.done and
                   any(t.state is TaskState.PENDING
                       and t.backoff_until <= self.now
                       for t in j.task_objs)]
        if self.ordering == "fifo":
            return sorted(pending, key=lambda j: (j.submit_tick, j.id))
        if self.ordering == "priority":
            return sorted(pending,
                          key=lambda j: (-self._effective_priority(j),
                                         j.submit_tick, j.id))
        # drf: least cumulative service first (instantaneous share
        # resets when synchronized jobs finish in waves), priority ties
        return sorted(pending,
                      key=lambda j: (self._tenant_service.get(j.tenant, 0.0),
                                     -self._effective_priority(j),
                                     j.submit_tick, j.id))

    # ---- preemption -----------------------------------------------------
    def _try_preempt_for(self, job: Job) -> bool:
        """Evict strictly-lower-priority running tasks if that makes the
        (gang) job placeable. Victims chosen lowest priority, then
        largest dominant demand, to minimise victim count."""
        victims = []
        for j in self.jobs.values():
            if j.id == job.id:
                continue
            if self._effective_priority(j) + self.preempt_margin \
                    > self._effective_priority(job):
                continue
            for t in j.task_objs:
                if t.state is TaskState.RUNNING:
                    victims.append((self._effective_priority(j),
                                    -t.demand.dominant_share(
                                        self.total_capacity), t))
        victims.sort(key=lambda x: (x[0], x[1]))
        # Simulate evicting victims one by one until job fits.
        evicted = []
        saved = {nid: n.allocated for nid, n in self.nodes.items()}
        for _, _, task in victims:
            node = self.nodes[task.node_id]
            node.allocated = node.allocated - task.demand
            evicted.append(task)
            quota_used = {job.tenant: self.tenant_allocated(job.tenant)}
            if self._try_place_job(job, {}, quota_used):
                for v in evicted:
                    # _evict recomputes from node.allocated; restore first
                    pass
                for nid, alloc in saved.items():
                    self.nodes[nid].allocated = alloc
                for v in evicted:
                    self._evict(v, backoff=1)
                    self.preemptions += 1
                return True
        for nid, alloc in saved.items():
            self.nodes[nid].allocated = alloc
        return False

    # ---- tick ------------------------------------------------------------
    def fail_node(self, node_id: str):
        self._dirty = True
        node = self.nodes[node_id]
        node.alive = False
        for j in self.jobs.values():
            for t in j.task_objs:
                if t.state is TaskState.RUNNING and t.node_id == node_id:
                    node.allocated = node.allocated - t.demand
                    t.node_id = None
                    self.reschedules += 1
                    if t.attempts > j.max_retries:
                        t.state = TaskState.FAILED
                    else:
                        t.state = TaskState.PENDING
                        t.remaining = t.duration
                        t.backoff_until = self.now + min(2 ** t.attempts, 16)
        node.allocated = Resources()

    def recover_node(self, node_id: str):
        self.nodes[node_id].alive = True
        self._dirty = True

    def schedule_pass(self):
        extra_alloc: dict = {}
        quota_used: dict[str, Resources] = {}
        for j in self.jobs.values():
            for t in j.task_objs:
                if t.state is TaskState.RUNNING:
                    quota_used[j.tenant] = quota_used.get(j.tenant, Resources()) + t.demand
        for job in self._ordered_pending_jobs():
            placed = self._try_place_job(job, extra_alloc, quota_used)
            if placed is None and self.preemption and job.gang and \
                    self.now - self._last_preempt.get(job.id, -10**9) >= 10:
                self._last_preempt[job.id] = self.now
                # Commit what backfill placed so far before preempting,
                # so victim simulation sees true allocations.
                if extra_alloc:
                    self._flush_extra(extra_alloc)
                    extra_alloc = {}
                    quota_used = {}
                    for j in self.jobs.values():
                        for t in j.task_objs:
                            if t.state is TaskState.RUNNING:
                                quota_used[j.tenant] = quota_used.get(j.tenant, Resources()) + t.demand
                if self._try_preempt_for(job):
                    placed = self._try_place_job(job, extra_alloc, quota_used)
            if placed:
                self._commit(job, placed)
                # _commit already added to node.allocated; extra_alloc
                # double-counts if kept, so rebuild it empty and rely on
                # node.allocated for subsequent jobs in this pass.
                extra_alloc = {}
                quota_used[job.tenant] = quota_used.get(job.tenant, Resources()) + job.demand.scaled(len(placed))
            elif not self.backfill:
                break    # head-of-line blocking

    def _flush_extra(self, extra_alloc: dict):
        # extra_alloc only ever mirrors placements already committed via
        # _commit in this implementation, so flushing is a no-op guard.
        extra_alloc.clear()

    def tick(self):
        # With backfill, if nothing completed/submitted/failed and no
        # backoff expires, placement feasibility is unchanged since the
        # last pass (which already tried every pending job).
        backoff_due = any(t.state is TaskState.PENDING
                          and t.backoff_until == self.now
                          for j in self.jobs.values() for t in j.task_objs)
        if self._dirty or backoff_due or not self.backfill:
            self.schedule_pass()
            self._dirty = False
        cap0 = self.total_capacity
        for tenant, share in self.dominant_shares().items():
            self._tenant_service[tenant] = \
                self._tenant_service.get(tenant, 0.0) + share
        cap = self.total_capacity
        alloc = Resources()
        for n in self.nodes.values():
            if n.alive:
                alloc = alloc + n.allocated
        self._util_samples.append(Resources(
            alloc.cpu / cap.cpu if cap.cpu else 0,
            alloc.mem / cap.mem if cap.mem else 0,
            alloc.gpu / cap.gpu if cap.gpu else 0))
        for j in self.jobs.values():
            for t in j.task_objs:
                if t.state is TaskState.RUNNING:
                    t.remaining -= 1
                    if t.remaining <= 0:
                        node = self.nodes[t.node_id]
                        node.allocated = node.allocated - t.demand
                        t.state = TaskState.DONE
                        t.node_id = None
                        self._dirty = True
            if j.done and j.id not in self._completion_tick:
                self._completion_tick[j.id] = self.now + 1
        self.now += 1

    def run(self, max_ticks=100000) -> int:
        while not all(j.done for j in self.jobs.values()):
            if self.now >= max_ticks:
                break
            # Fast-forward over pure backoff waits with nothing running.
            if not any(t.state is TaskState.RUNNING
                       for j in self.jobs.values() for t in j.task_objs):
                waits = [t.backoff_until for j in self.jobs.values()
                         for t in j.task_objs
                         if t.state is TaskState.PENDING
                         and t.backoff_until > self.now]
                placeable = self._ordered_pending_jobs()
                if waits and not placeable:
                    self.now = min(waits)
                    continue
                if not placeable and not waits:
                    break    # unschedulable remainder (e.g. quota=0)
            self.tick()
        return self.now

    # ---- metrics / invariants -------------------------------------------
    def metrics(self) -> dict:
        waits, turnarounds = [], []
        for j in self.jobs.values():
            starts = [t.first_start for t in j.task_objs
                      if t.first_start is not None]
            if starts:
                waits.append(min(starts) - j.submit_tick)
            if j.id in self._completion_tick:
                turnarounds.append(self._completion_tick[j.id] - j.submit_tick)
        n = max(len(self._util_samples), 1)
        util = Resources(
            sum(s.cpu for s in self._util_samples) / n,
            sum(s.mem for s in self._util_samples) / n,
            sum(s.gpu for s in self._util_samples) / n)
        # Jain fairness over tenants' completed dominant work
        cap = self.total_capacity
        work: dict[str, float] = {}
        for j in self.jobs.values():
            done = sum(1 for t in j.task_objs if t.state is TaskState.DONE)
            work[j.tenant] = work.get(j.tenant, 0.0) + \
                j.demand.scaled(done).dominant_share(cap) * j.duration
        xs = list(work.values())
        jain = (sum(xs) ** 2 / (len(xs) * sum(x * x for x in xs))) \
            if xs and sum(xs) > 0 else 1.0
        free_cpu = [n.free.cpu for n in self.nodes.values() if n.alive]
        frag = 1.0 - (max(free_cpu) / sum(free_cpu)) if sum(free_cpu) > 0 else 0.0
        tenant_waits: dict[str, list] = {}
        for j in self.jobs.values():
            starts = [t.first_start for t in j.task_objs if t.first_start is not None]
            if starts:
                tenant_waits.setdefault(j.tenant, []).append(min(starts) - j.submit_tick)
        tw = {t: sum(v) / len(v) for t, v in tenant_waits.items()}
        inv = [1.0 / (1.0 + v) for v in tw.values()]
        jain_wait = (sum(inv) ** 2 / (len(inv) * sum(x * x for x in inv))) if inv else 1.0
        return {
            "tenant_mean_wait": tw,
            "jain_wait": jain_wait,
            "makespan": self.now,
            "jobs_done": sum(1 for j in self.jobs.values() if j.succeeded),
            "jobs_total": len(self.jobs),
            "mean_wait": sum(waits) / len(waits) if waits else 0.0,
            "max_wait": max(waits) if waits else 0,
            "mean_turnaround": (sum(turnarounds) / len(turnarounds)
                                if turnarounds else 0.0),
            "util_cpu": util.cpu, "util_mem": util.mem, "util_gpu": util.gpu,
            "jain_fairness": jain,
            "fragmentation": frag,
            "preemptions": self.preemptions,
            "reschedules": self.reschedules,
        }

    def check_invariants(self):
        for n in self.nodes.values():
            assert n.allocated.fits_in(n.capacity), f"node {n.id} over capacity"
            running = Resources()
            for j in self.jobs.values():
                for t in j.task_objs:
                    if t.state is TaskState.RUNNING and t.node_id == n.id:
                        running = running + t.demand
            assert abs(running.cpu - n.allocated.cpu) < 1e-9 and \
                abs(running.mem - n.allocated.mem) < 1e-9 and \
                abs(running.gpu - n.allocated.gpu) < 1e-9, \
                f"node {n.id} allocation bookkeeping drift"
        for j in self.jobs.values():
            if j.anti_affinity:
                nodes = [t.node_id for t in j.task_objs
                         if t.state is TaskState.RUNNING]
                assert len(nodes) == len(set(nodes)), f"{j.id} anti-affinity"
            quota = self.quotas.get(j.tenant)
            if quota is not None:
                assert self.tenant_allocated(j.tenant).fits_in(quota), \
                    f"tenant {j.tenant} over quota"
        return True


def make_cluster(n_nodes=20, seed=7, gpu_nodes=5) -> list[Node]:
    rng = random.Random(seed)
    nodes = []
    for i in range(n_nodes):
        gpu = 4.0 if i < gpu_nodes else 0.0
        nodes.append(Node(
            id=f"node-{i:02d}",
            capacity=Resources(cpu=rng.choice([16, 32, 32, 64]),
                               mem=rng.choice([64, 128, 128, 256]),
                               gpu=gpu),
            labels={"pool": "gpu" if gpu else "cpu",
                    "arch": rng.choice(["x86", "arm"])},
            taints=frozenset({"gpu"}) if gpu else frozenset(),
            zone=f"z{1 + i % 3}"))
    return nodes


def make_workload(n_jobs=200, seed=7, tenants=("alpha", "beta", "gamma")):
    rng = random.Random(seed)
    jobs = []
    for i in range(n_jobs):
        kind = rng.random()
        if kind < 0.2:        # gang GPU training
            jobs.append(Job(f"job-{i}", rng.choice(tenants),
                            tasks=rng.choice([2, 4]),  # <= gpu_nodes: anti-affinity
                            demand=Resources(8, 32, 1),
                            duration=rng.randint(20, 60), priority=5,
                            gang=True, anti_affinity=True,
                            node_selector={"pool": "gpu"},
                            tolerations=frozenset({"gpu"})))
        elif kind < 0.5:      # batch CPU
            jobs.append(Job(f"job-{i}", rng.choice(tenants),
                            tasks=rng.randint(1, 8),
                            demand=Resources(rng.choice([2, 4, 8]),
                                             rng.choice([4, 8, 16]), 0),
                            duration=rng.randint(5, 40), priority=1))
        else:                 # latency-sensitive service
            jobs.append(Job(f"job-{i}", rng.choice(tenants),
                            tasks=rng.randint(1, 4),
                            demand=Resources(rng.choice([1, 2, 4]),
                                             rng.choice([2, 4, 8]), 0),
                            duration=rng.randint(10, 30), priority=3,
                            anti_affinity=True))
    return jobs
