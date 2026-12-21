# schedforge architecture

## Scheduling pass

Each tick: (1) optionally run a scheduling pass, (2) account tenant
service and utilization, (3) advance running tasks, completing those
whose remaining time hits zero.

A pass orders pending jobs by policy (FIFO / effective priority /
cumulative DRF service), then tentatively places each job's pending
tasks against scratch allocations. Gang jobs commit only if every
task placed; regular jobs may place partially. Quota usage is tracked
incrementally within the pass. With backfill on, a job that cannot
place does not block later jobs; with it off, the pass stops at the
first unplaceable job (head-of-line blocking).

Placement scoring is per task: best-fit minimises the node's dominant
leftover fraction after placement (packing), spread maximises it
(balancing), first-fit takes node order. Eligibility filters run
first: node alive, taints tolerated, selector labels match,
anti-affinity not violated, demand fits free capacity.

## Why cumulative DRF

Ordering by instantaneous dominant share fails under synchronized
completions: when a hog tenant's jobs all finish on the same tick,
its share drops to zero and it wins the next wave ahead of a tenant
that has waited the whole time. schedforge integrates each tenant's
dominant share over ticks (`_tenant_service`) and orders by that, so
fairness is over service received, not a snapshot. The
`test_drf_fairness_beats_fifo` test is the regression case.

## Preemption

Only gang jobs preempt, and only when they cannot place: victims are
running tasks of strictly-lower effective priority (by a margin),
sorted lowest-priority / largest-dominant-demand first to minimise
victim count. Eviction is simulated against node allocations first;
victims are actually evicted only if the gang job then fits, so a
failed preemption attempt never disturbs running work. Victims
restart from scratch after a short backoff. Attempts are cooled down
per job (10 ticks) — without that, every pending gang job re-simulates
evictions every tick and dominates runtime.

## Performance notes

Passes are skipped when nothing changed (no completion, submission,
failure, or backoff expiry) and backfill is on: placement feasibility
cannot have changed. Quota and dominant-share accounting are
single-pass over tasks rather than per-tenant rescans. The seeded
120-job workload runs in ~1.3s per policy; the 200-job bench is
~19s across five policies (FIFO-no-backfill is the slow one, since
head-of-line semantics require a pass every tick).

## Failure model

`fail_node` evicts running tasks, increments attempts, and either
reschedules with exponential backoff (`min(2^attempts, 16)` ticks)
or marks the task failed once the retry budget is exceeded. There is
no checkpointing: remaining work resets to the full duration, which
is the pessimistic assumption for batch/GPU training without
checkpoint support.
