import sys, unittest
sys.path.insert(0, "src")
from schedforge import (Job, Node, Resources, Scheduler, TaskState,
                        make_cluster, make_workload)


def cluster(s, n=4, cpu=16, mem=64, gpu=0):
    for i in range(n):
        s.add_node(Node(f"n{i}", Resources(cpu, mem, gpu),
                        labels={"pool": "gpu" if gpu else "cpu"},
                        taints=frozenset({"gpu"}) if gpu else frozenset()))


class TestSchedforge(unittest.TestCase):
    def test_basic_completion_and_invariants(self):
        s = Scheduler(); cluster(s)
        s.submit(Job("a", "t1", tasks=4, demand=Resources(4, 8), duration=5))
        s.run(); s.check_invariants()
        self.assertTrue(s.jobs["a"].succeeded)
        self.assertEqual(s.metrics()["jobs_done"], 1)

    def test_gang_all_or_nothing(self):
        s = Scheduler(); cluster(s, n=2, cpu=8)
        s.submit(Job("blocker", "t1", 1, Resources(8, 8), duration=10))
        s.submit(Job("gang", "t2", 2, Resources(8, 8), duration=5, gang=True))
        s.tick()  # blocker takes one node; gang needs both -> waits whole
        states = [t.state for t in s.jobs["gang"].task_objs]
        self.assertEqual(states, [TaskState.PENDING] * 2)
        s.run(); self.assertTrue(s.jobs["gang"].succeeded)

    def test_backfill_vs_head_of_line(self):
        def build(backfill):
            s = Scheduler(ordering="fifo", backfill=backfill, preemption=False)
            cluster(s, n=1, cpu=8)
            s.submit(Job("big", "t", 1, Resources(8, 8), duration=10))
            s.submit(Job("huge", "t", 1, Resources(16, 8), duration=1))
            s.submit(Job("small", "t", 1, Resources(4, 8), duration=2))
            return s
        # huge can never fit; with backfill small runs after big anyway,
        # without backfill the queue stalls behind huge once big finishes
        s = build(True); s.run(max_ticks=50)
        self.assertTrue(s.jobs["small"].succeeded)
        s = build(False); s.run(max_ticks=50)
        self.assertFalse(s.jobs["small"].succeeded)

    def test_drf_fairness_beats_fifo(self):
        def build(ordering):
            s = Scheduler(ordering=ordering, preemption=False)
            cluster(s, n=2, cpu=16)
            for i in range(6):
                s.submit(Job(f"hog{i}", "hog", 2, Resources(8, 8), duration=10))
            s.submit(Job("victim", "small", 2, Resources(8, 8), duration=10))
            s.run(); return s
        fifo, drf = build("fifo"), build("drf")
        wait = lambda s: s.jobs["victim"].task_objs[0].first_start
        self.assertLess(wait(drf), wait(fifo))

    def test_preemption(self):
        s = Scheduler(ordering="priority", preemption=True)
        cluster(s, n=2, cpu=8)
        s.submit(Job("low", "t", 2, Resources(8, 8), duration=50, priority=0))
        s.tick()
        s.submit(Job("urgent", "t", 2, Resources(8, 8), duration=5,
                     priority=10, gang=True))
        s.tick(); s.check_invariants()
        self.assertTrue(all(t.state is TaskState.RUNNING
                            for t in s.jobs["urgent"].task_objs))
        self.assertGreaterEqual(s.preemptions, 1)
        s.run()
        self.assertTrue(s.jobs["urgent"].succeeded)
        self.assertTrue(s.jobs["low"].succeeded)  # rescheduled, not killed

    def test_quota_caps_tenant(self):
        s = Scheduler(quotas={"t1": Resources(16, 64)})
        cluster(s, n=4, cpu=16)
        s.submit(Job("a", "t1", 8, Resources(8, 8), duration=5))
        s.tick(); s.check_invariants()
        running = sum(t.state is TaskState.RUNNING
                      for t in s.jobs["a"].task_objs)
        self.assertEqual(running, 2)  # 2x8cpu = quota
        s.run(); self.assertTrue(s.jobs["a"].succeeded)

    def test_anti_affinity_and_taints(self):
        s = Scheduler(); cluster(s, n=3, cpu=16, gpu=2)
        s.submit(Job("svc", "t", 3, Resources(2, 4), duration=5,
                     anti_affinity=True))
        s.submit(Job("cpu-only", "t", 1, Resources(2, 4), duration=5))
        s.tick()
        # gpu nodes are tainted; svc has no toleration -> cannot place
        self.assertTrue(all(t.state is TaskState.PENDING
                            for t in s.jobs["svc"].task_objs))
        s2 = Scheduler(); cluster(s2, n=3, cpu=16)
        s2.submit(Job("svc", "t", 3, Resources(2, 4), duration=5,
                      anti_affinity=True))
        s2.tick(); s2.check_invariants()
        nodes = {t.node_id for t in s2.jobs["svc"].task_objs}
        self.assertEqual(len(nodes), 3)

    def test_node_failure_reschedule_with_backoff(self):
        s = Scheduler(); cluster(s, n=3, cpu=16)
        s.submit(Job("a", "t", 3, Resources(8, 8), duration=10,
                     anti_affinity=True))
        s.tick()
        victim = s.jobs["a"].task_objs[0].node_id
        s.fail_node(victim)
        self.assertEqual(s.reschedules, 1)
        s.run(); s.check_invariants()
        self.assertTrue(s.jobs["a"].succeeded)

    def test_retries_exhausted_marks_failed(self):
        s = Scheduler(); cluster(s, n=1, cpu=16)
        s.submit(Job("a", "t", 1, Resources(8, 8), duration=10, max_retries=0))
        s.tick(); s.fail_node("n0")
        self.assertEqual(s.jobs["a"].task_objs[0].state, TaskState.FAILED)

    def test_aging_prevents_starvation(self):
        s = Scheduler(ordering="priority", preemption=False, aging_interval=5)
        cluster(s, n=1, cpu=8)
        s.submit(Job("blocker", "t", 1, Resources(8, 8), duration=6, priority=9))
        s.submit(Job("old-low", "t", 1, Resources(8, 8), duration=2, priority=0))
        # high-priority jobs keep arriving later; aging must eventually
        # lift old-low above a fresh arrival instead of starving forever
        s.submit(Job("hi0", "t", 1, Resources(8, 8), duration=6, priority=3))
        for i in range(1, 5):
            for _ in range(6):
                s.tick()
            s.submit(Job(f"hi{i}", "t", 1, Resources(8, 8), duration=6,
                         priority=3))
        s.run()
        self.assertTrue(all(j.succeeded for j in s.jobs.values()))
        # aged job must not be dead last despite lowest base priority
        done_order = sorted(s._completion_tick, key=s._completion_tick.get)
        self.assertNotEqual(done_order[-1], "old-low")

    def test_bestfit_packs_tighter_than_spread(self):
        def build(placement):
            s = Scheduler(placement=placement, preemption=False)
            cluster(s, n=4, cpu=16)
            s.submit(Job("a", "t", 4, Resources(8, 8), duration=5))
            s.tick()
            return sum(1 for n in s.nodes.values() if n.allocated.cpu > 0)
        self.assertLess(build("bestfit"), build("spread"))

    def test_seeded_workload_all_policies(self):
        for ordering in ("fifo", "priority", "drf"):
            s = Scheduler(ordering=ordering)
            for n in make_cluster(20, seed=7):
                s.add_node(n)
            for j in make_workload(120, seed=7):
                s.submit(j)
            s.run(max_ticks=5000); s.check_invariants()
            m = s.metrics()
            self.assertEqual(m["jobs_done"], m["jobs_total"], ordering)
            self.assertGreater(m["util_cpu"], 0)


if __name__ == "__main__":
    unittest.main()
