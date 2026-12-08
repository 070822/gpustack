"""The single placement rule every scheduling path reads (GPUScope)."""

import pytest
from sqlalchemy import inspect

from gpustack.policies.gpu_allocation import (
    build_gpu_scope,
    card_key,
    describe_scope,
    device_key,
    worker_with_gpu_devices,
)
from tests.utils.gpu_devices import gpu, worker

OWNER = 1
ORG_A = 10
ORG_B = 20


def scope_for(principal, allocations):
    return build_gpu_scope(principal, OWNER, allocations)


def alloc(worker_id, g, owner):
    return (worker_id, g.type, device_key(g), owner)


def test_unpartitioned_cluster_allows_everything():
    w = worker([gpu(0), gpu(1)])
    scope = scope_for(ORG_A, [])
    assert not scope.restricted
    assert scope.allowed_indexes(w) is None
    assert scope.trim(w) is w
    assert scope.disallowed_indexes(w, "cuda", [0, 1, 7]) == []


@pytest.mark.parametrize(
    "principal, expected",
    [
        # The Org sees exactly its own cards.
        (ORG_A, {0, 1}),
        (ORG_B, {2}),
        # The cluster owner keeps only what nobody was granted.
        (OWNER, {3}),
        # Anyone else gets nothing on a partitioned cluster.
        (99, set()),
    ],
)
def test_partitioned_cluster_reserves_cards(principal, expected):
    devices = [gpu(i) for i in range(4)]
    w = worker(devices)
    scope = scope_for(
        principal,
        [
            alloc(1, devices[0], ORG_A),
            alloc(1, devices[1], ORG_A),
            alloc(1, devices[2], ORG_B),
        ],
    )
    assert scope.restricted
    assert scope.allowed_indexes(w) == expected
    assert {g.index for g in scope.trim(w).status.gpu_devices} == expected
    assert scope.has_devices_on(w) == bool(expected)


def test_disallowed_indexes_rejects_foreign_and_unknown_indexes():
    devices = [gpu(0), gpu(1)]
    w = worker(devices)
    scope = scope_for(ORG_A, [alloc(1, devices[0], ORG_A)])
    assert scope.disallowed_indexes(w, "cuda", [0]) == []
    assert scope.disallowed_indexes(w, "cuda", [0, 1]) == [1]
    # An index the worker does not report cannot be proven to be allowed.
    assert scope.disallowed_indexes(w, "cuda", [5]) == [5]
    # Nor can one of a different device type.
    assert scope.disallowed_indexes(w, "cann", [0]) == [0]


def test_allocation_follows_device_identity_across_renumbering():
    before = [gpu(0, uuid="u-a"), gpu(1, uuid="u-b")]
    scope = scope_for(ORG_A, [alloc(1, before[1], ORG_A)])
    # The driver renumbers: the card the Org holds is now index 0.
    after = worker([gpu(0, uuid="u-b"), gpu(1, uuid="u-a")])
    assert scope.allowed_indexes(after) == {0}


def test_device_without_uuid_is_identified_by_card_and_chip():
    die0 = gpu(0, type="cann", uuid=None, device_index=3, chip=0)
    die1 = gpu(1, type="cann", uuid=None, device_index=3, chip=1)
    assert device_key(die0) == "card:3:0"
    assert device_key(die0) != device_key(die1)
    # Both dies of one 910C are one card.
    assert card_key(die0) == card_key(die1) == ("cann", 3)


def test_trim_does_not_touch_the_original_row():
    devices = [gpu(0), gpu(1)]
    w = worker(devices)
    original_status = w.status
    history_before = inspect(w).attrs.status.history
    trimmed = worker_with_gpu_devices(w, devices[:1])
    assert [g.index for g in trimmed.status.gpu_devices] == [0]
    assert [g.index for g in w.status.gpu_devices] == [0, 1]
    # The copy shares SQLAlchemy state with the original; the trimmed status
    # must not register as a change of the original row.
    assert w.status is original_status
    assert inspect(w).attrs.status.history == history_before


def test_describe_scope_counts_the_org_share():
    devices = [gpu(0), gpu(1), gpu(2)]
    w1 = worker(devices, id=1)
    w2 = worker([gpu(0, uuid="other")], id=2)
    scope = scope_for(ORG_A, [alloc(1, devices[0], ORG_A), alloc(1, devices[1], ORG_A)])
    assert describe_scope(scope, [w1, w2]) == (
        "GPUs available to this organization on the cluster: 2 on 1 worker."
    )
