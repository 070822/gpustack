"""Placement is confined to the organization's cards on every path."""

from types import SimpleNamespace

import pytest

from gpustack.policies.base import WorkerFilterChain
from gpustack.policies.gpu_allocation import build_gpu_scope, device_key
from gpustack.policies.worker_filters.cluster_filter import ClusterFilter
from gpustack.policies.worker_filters.gpu_allocation_filter import (
    NO_ALLOCATED_GPUS_MESSAGE,
    GPUAllocationFilter,
    with_gpu_allocation_filter,
)
from gpustack.scheduler.scheduler import _placement_within_gpu_scope
from tests.utils.gpu_devices import gpu, worker

OWNER, ORG_A, ORG_B = 1, 10, 20


@pytest.fixture
def cluster():
    w1 = worker([gpu(i, uuid=f"w1-{i}") for i in range(4)], id=1)
    w2 = worker([gpu(i, uuid=f"w2-{i}") for i in range(4)], id=2)
    w2.name = "node-2"
    allocations = [
        (1, "cuda", device_key(w1.status.gpu_devices[0]), ORG_A),
        (1, "cuda", device_key(w1.status.gpu_devices[1]), ORG_A),
        (2, "cuda", device_key(w2.status.gpu_devices[3]), ORG_A),
        (1, "cuda", device_key(w1.status.gpu_devices[2]), ORG_B),
    ]
    return SimpleNamespace(workers=[w1, w2], allocations=allocations)


def _model(owner, gpu_ids=None):
    return SimpleNamespace(
        cluster_id=1,
        owner_principal_id=owner,
        gpu_selector=SimpleNamespace(gpu_ids=gpu_ids) if gpu_ids else None,
    )


async def _filter(cluster, owner, gpu_ids=None):
    scope = build_gpu_scope(owner, OWNER, cluster.allocations)
    return await GPUAllocationFilter(_model(owner, gpu_ids), scope=scope).filter(
        cluster.workers
    )


@pytest.mark.asyncio
async def test_filter_hands_on_only_the_orgs_cards(cluster):
    workers, messages = await _filter(cluster, ORG_A)
    assert {w.id: [g.index for g in w.status.gpu_devices] for w in workers} == {
        1: [0, 1],
        2: [3],
    }
    assert "3 GPUs" in messages[0]
    # The workers the filter saw are untouched.
    assert len(cluster.workers[0].status.gpu_devices) == 4


@pytest.mark.asyncio
async def test_filter_drops_workers_without_the_orgs_cards(cluster):
    workers, _ = await _filter(cluster, ORG_B)
    assert [(w.id, [g.index for g in w.status.gpu_devices]) for w in workers] == [
        (1, [2])
    ]


@pytest.mark.asyncio
async def test_cluster_owner_keeps_the_unallocated_cards(cluster):
    workers, _ = await _filter(cluster, OWNER)
    assert {w.id: [g.index for g in w.status.gpu_devices] for w in workers} == {
        1: [3],
        2: [0, 1, 2],
    }


@pytest.mark.asyncio
async def test_org_without_cards_gets_a_clear_message(cluster):
    workers, messages = await _filter(cluster, 99)
    assert workers == []
    assert messages == [NO_ALLOCATED_GPUS_MESSAGE]


@pytest.mark.asyncio
async def test_manual_selection_of_a_foreign_card_is_refused(cluster):
    workers, messages = await _filter(
        cluster, ORG_A, gpu_ids=["node-1:cuda:0", "node-1:cuda:2"]
    )
    assert workers == []
    assert "node-1:cuda:2" in messages[0] and "node-1:cuda:0" not in messages[0]


@pytest.mark.asyncio
async def test_messages_count_only_the_orgs_workers(cluster):
    # A third worker of the shared cluster holds none of the org's cards, and a
    # worker of another cluster reuses a name the org's selection names.
    idle = worker([gpu(0, uuid="w3-0")], id=3)
    foreign = worker([gpu(0, uuid="x-0"), gpu(2, uuid="x-2")], id=4)
    foreign.name, foreign.cluster_id = "node-1", 2
    scope = build_gpu_scope(ORG_A, OWNER, cluster.allocations)
    model = _model(ORG_A, gpu_ids=["node-1:cuda:0"])
    chain = await with_gpu_allocation_filter(model, [ClusterFilter(model)], scope)
    workers, messages = await WorkerFilterChain(chain).filter(
        cluster.workers + [idle, foreign]
    )

    assert [(w.id, [g.index for g in w.status.gpu_devices]) for w in workers] == [
        (1, [0, 1]),
        (2, [3]),
    ]
    assert messages[0].startswith("Matched 2 workers holding 3 GPUs")
    assert "Matched 2 workers by cluster selector." in messages


@pytest.mark.asyncio
async def test_unpartitioned_cluster_is_unchanged(cluster):
    scope = build_gpu_scope(ORG_A, OWNER, [])
    workers, messages = await GPUAllocationFilter(_model(ORG_A), scope=scope).filter(
        cluster.workers
    )
    assert workers is cluster.workers and messages == []


def _candidate(worker_id, indexes, subordinates=()):
    return SimpleNamespace(
        worker=SimpleNamespace(id=worker_id),
        gpu_type="cuda",
        gpu_indexes=indexes,
        subordinate_workers=[
            SimpleNamespace(worker_id=wid, gpu_type="cuda", gpu_indexes=idx)
            for wid, idx in subordinates
        ],
    )


@pytest.mark.parametrize(
    "candidate, admitted",
    [
        (_candidate(1, [0, 1]), True),
        (_candidate(1, [0, 2]), False),
        # Distributed: every subordinate binding is checked too.
        (_candidate(1, [0, 1], subordinates=[(2, [3])]), True),
        (_candidate(1, [0, 1], subordinates=[(2, [2])]), False),
        # A worker the search never saw cannot be admitted.
        (_candidate(3, [0]), False),
        # An accelerator-free member must still sit where the org holds cards.
        (_candidate(2, None), True),
    ],
)
def test_admission_rechecks_every_binding(cluster, candidate, admitted):
    scope = build_gpu_scope(ORG_A, OWNER, cluster.allocations)
    locked = {w.id: w for w in cluster.workers}
    assert _placement_within_gpu_scope(scope, [candidate], locked) is admitted


def test_admission_reads_the_locked_devices_not_the_search_copy(cluster):
    """Cards renumbered between search and admission: the locked row wins."""
    scope = build_gpu_scope(ORG_A, OWNER, cluster.allocations)
    w1 = cluster.workers[0]
    devices = w1.status.gpu_devices
    # The Org's card w1-0 is now reported at index 2, and ORG_B's at 0.
    devices[0].uuid, devices[2].uuid = "w1-2", "w1-0"
    locked = {w.id: w for w in cluster.workers}
    assert not _placement_within_gpu_scope(scope, [_candidate(1, [0])], locked)
    assert _placement_within_gpu_scope(scope, [_candidate(1, [2])], locked)


@pytest.mark.asyncio
async def test_unpartitioned_cluster_keeps_the_cluster_filter_first(cluster):
    model = _model(ORG_A)
    rest = [ClusterFilter(model)]
    scope = build_gpu_scope(ORG_A, OWNER, [])
    assert await with_gpu_allocation_filter(model, rest, scope) == rest
    # An empty fleet still gets the cluster filter's own account of it.
    _, messages = await WorkerFilterChain(rest).filter([])
    assert messages == ["Matched 0 workers by cluster selector."]
