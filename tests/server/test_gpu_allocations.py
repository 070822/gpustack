"""Granting cards to Organizations and taking them back."""

from datetime import datetime, timezone
from typing import List

import pytest
import pytest_asyncio
from sqlalchemy import event
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

import gpustack.schemas  # noqa: F401  (registers every table)
from gpustack.api.exceptions import (
    BadRequestException,
    ConflictException,
    NotFoundException,
)
from gpustack.policies.gpu_allocation import load_gpu_scope
from gpustack.schemas.clusters import Cluster, ClusterProvider
from gpustack.schemas.gpu_allocations import (
    GPUAllocation,
    GPUAllocationAssign,
    GPUAllocationReclaim,
)
from gpustack.schemas.models import DistributedServers, ModelInstance
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.workers import (
    GPUDeviceStatus,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)
from gpustack.server import gpu_allocations as service

PLATFORM = 1
ORG_A = 10
ORG_B = 20
ADMIN = 2


def _cuda(index: int) -> GPUDeviceStatus:
    return GPUDeviceStatus(
        index=index,
        name="RTX",
        vendor="NVIDIA",
        type="cuda",
        uuid=f"GPU-{index}",
        device_index=index,
    )


def _ascend_910c(cards: int) -> List[GPUDeviceStatus]:
    """Two dies per card, no UUID, as the Ascend runtime reports a 910C."""
    return [
        GPUDeviceStatus(
            index=card * 2 + die,
            name="Ascend910",
            vendor="Huawei",
            type="cann",
            device_index=card,
            device_chip_index=die,
        )
        for card in range(cards)
        for die in range(2)
    ]


def _worker(id: int, name: str, devices: List[GPUDeviceStatus]) -> Worker:
    return Worker(
        id=id,
        name=name,
        hostname=name,
        ip=f"192.0.2.{id}",
        ifname="eth0",
        port=10150,
        worker_uuid=name,
        cluster_id=1,
        state=WorkerStateEnum.READY,
        heartbeat_time=datetime.now(timezone.utc),
        status=WorkerStatus(gpu_devices=devices),
    )


@pytest_asyncio.fixture
async def session(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite://")

    @event.listens_for(engine.sync_engine, "connect")
    def _enforce_foreign_keys(dbapi_connection, _record):
        dbapi_connection.execute("PRAGMA foreign_keys=ON")

    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    async with AsyncSession(engine, expire_on_commit=False) as s:
        s.add_all(
            [
                Principal(id=PLATFORM, name="platform", kind=PrincipalType.ORG),
                Principal(id=ADMIN, name="admin", kind=PrincipalType.USER),
                Principal(id=ORG_A, name="team-a", kind=PrincipalType.ORG),
                Principal(id=ORG_B, name="team-b", kind=PrincipalType.ORG),
                Cluster(
                    id=1,
                    name="shared",
                    provider=ClusterProvider.Docker,
                    owner_principal_id=PLATFORM,
                ),
            ]
        )
        await s.commit()
        s.add_all(
            [
                _worker(1, "gpu-1", [_cuda(i) for i in range(8)]),
                _worker(2, "npu-1", _ascend_910c(4)),
            ]
        )
        await s.commit()
        yield s
    await engine.dispose()


@pytest.fixture
def instances(monkeypatch):
    """Model instances the service sees; deletions are recorded, not run."""
    state = {"instances": [], "deleted": []}

    async def _instances_on(session, cluster_ids):
        return list(state["instances"])

    async def _delete_instances(session, doomed):
        state["deleted"].extend(mi.id for mi in doomed)
        return sorted(mi.id for mi in doomed)

    monkeypatch.setattr(service, "_instances_on", _instances_on)
    monkeypatch.setattr(service, "_delete_instances", _delete_instances)
    return state


def _instance(id, owner, worker_id, gpu_indexes, subordinates=None):
    mi = ModelInstance(
        id=id,
        name=f"mi-{id}",
        model_id=1,
        model_name="m",
        cluster_id=1,
        owner_principal_id=owner,
        worker_id=worker_id,
        gpu_indexes=gpu_indexes,
    )
    if subordinates:
        mi.distributed_servers = DistributedServers(
            subordinate_workers=[
                {"worker_id": wid, "gpu_indexes": idx} for wid, idx in subordinates
            ]
        )
    return mi


async def _owners(session) -> dict:
    rows = (await session.exec(select(GPUAllocation))).all()
    return {(r.worker_id, r.gpu_index): r.principal_id for r in rows}


async def _assign(
    session, org, gpu_ids=(), worker_ids=(), force=False, whole_card=True
):
    return await service.assign(
        session,
        GPUAllocationAssign(
            organization_id=org,
            gpu_ids=list(gpu_ids),
            worker_ids=list(worker_ids),
            force=force,
            whole_card=whole_card,
        ),
        granted_by=ADMIN,
    )


@pytest.mark.asyncio
async def test_assign_grants_exactly_the_named_cards(session, instances):
    result = await _assign(session, ORG_A, ["gpu-1:cuda:0", "gpu-1:cuda:1"])
    assert result.allocated == 2
    assert await _owners(session) == {(1, 0): ORG_A, (1, 1): ORG_A}

    # Assigning again is a no-op, not a duplicate.
    again = await _assign(session, ORG_A, ["gpu-1:cuda:1"])
    assert (again.allocated, again.unchanged) == (0, 1)


@pytest.mark.asyncio
async def test_one_die_selects_the_whole_910c_card(session, instances):
    result = await _assign(session, ORG_A, ["npu-1:cann:3"])
    # Index 3 is die 1 of card 1; die 0 (index 2) comes with it.
    assert result.allocated == 2
    assert await _owners(session) == {(2, 2): ORG_A, (2, 3): ORG_A}


@pytest.mark.asyncio
async def test_odd_npu_share_warns(session, instances):
    result = await _assign(
        session, ORG_A, ["npu-1:cann:0", "npu-1:cann:2", "npu-1:cann:4"]
    )
    assert result.allocated == 6
    # Three 910C cards are six devices: no tensor-parallel size uses them all.
    assert any("6 NPU devices" in w for w in result.warnings)
    assert [(n.code, n.worker_name, n.devices) for n in result.notices] == [
        ("npu_not_power_of_two", "npu-1", 6)
    ]


@pytest.mark.asyncio
async def test_card_of_another_org_is_a_conflict_and_nothing_is_written(
    session, instances
):
    await _assign(session, ORG_A, ["gpu-1:cuda:0"])
    with pytest.raises(ConflictException) as err:
        await _assign(session, ORG_B, ["gpu-1:cuda:0", "gpu-1:cuda:1"])
    conflicts = err.value.details["conflicts"]
    assert [c["gpu_id"] for c in conflicts] == ["gpu-1:cuda:0"]
    assert [c["code"] for c in conflicts] == ["allocated_to_other_org"]
    assert conflicts[0]["organization_id"] == ORG_A
    # All-or-nothing: the free card in the same request was not granted.
    assert await _owners(session) == {(1, 0): ORG_A}


@pytest.mark.asyncio
async def test_batch_naming_one_card_twice_is_a_conflict(session, instances):
    with pytest.raises(ConflictException):
        await service.assign_batch(
            session,
            [
                GPUAllocationAssign(organization_id=ORG_A, gpu_ids=["gpu-1:cuda:0"]),
                GPUAllocationAssign(organization_id=ORG_B, gpu_ids=["gpu-1:cuda:0"]),
            ],
            granted_by=ADMIN,
        )
    assert await _owners(session) == {}


@pytest.mark.asyncio
async def test_batch_grants_several_orgs_at_once(session, instances):
    result = await service.assign_batch(
        session,
        [
            GPUAllocationAssign(organization_id=ORG_A, gpu_ids=["gpu-1:cuda:0"]),
            GPUAllocationAssign(organization_id=ORG_B, worker_ids=[2]),
        ],
        granted_by=ADMIN,
    )
    assert result.allocated == 1 + 8
    owners = await _owners(session)
    assert owners[(1, 0)] == ORG_A
    assert {k for k, v in owners.items() if v == ORG_B} == {(2, i) for i in range(8)}


@pytest.mark.asyncio
async def test_card_busy_with_another_owner_needs_force(session, instances):
    instances["instances"] = [_instance(7, PLATFORM, 1, [0, 1])]
    with pytest.raises(ConflictException) as err:
        await _assign(session, ORG_A, ["gpu-1:cuda:1"])
    assert err.value.details["conflicts"][0]["model_instance_ids"] == [7]
    assert err.value.details["conflicts"][0]["code"] == "in_use_by_other_owner"
    assert await _owners(session) == {}

    result = await _assign(session, ORG_A, ["gpu-1:cuda:1"], force=True)
    assert result.deleted_model_instance_ids == [7]
    assert await _owners(session) == {(1, 1): ORG_A}


@pytest.mark.asyncio
async def test_own_instances_do_not_block_assign(session, instances):
    instances["instances"] = [_instance(7, ORG_A, 1, [0])]
    result = await _assign(session, ORG_A, ["gpu-1:cuda:0"])
    assert result.allocated == 1
    assert instances["deleted"] == []


@pytest.mark.parametrize(
    "org, error",
    [
        (PLATFORM, BadRequestException),
        (ADMIN, NotFoundException),
        (999, NotFoundException),
    ],
)
@pytest.mark.asyncio
async def test_assign_target_must_be_another_live_org(session, instances, org, error):
    # The cluster owner needs no allocation, and only Organizations get cards.
    with pytest.raises(error):
        await _assign(session, org, ["gpu-1:cuda:0"])


@pytest.mark.parametrize(
    "gpu_id, error",
    [
        ("gpu-1:cuda:42", NotFoundException),
        ("nowhere:cuda:0", NotFoundException),
        ("garbage", BadRequestException),
    ],
)
@pytest.mark.asyncio
async def test_unknown_gpu_is_rejected(session, instances, gpu_id, error):
    with pytest.raises(error):
        await _assign(session, ORG_A, [gpu_id])


@pytest.mark.asyncio
async def test_reclaim_refuses_cards_in_use_until_forced(session, instances):
    await _assign(session, ORG_A, ["gpu-1:cuda:0", "gpu-1:cuda:1"])
    # A distributed instance holding card 1 as a subordinate binding.
    instances["instances"] = [_instance(8, ORG_A, 99, [0], subordinates=[(1, [1])])]

    with pytest.raises(ConflictException) as err:
        await service.reclaim(session, GPUAllocationReclaim(gpu_ids=["gpu-1:cuda:1"]))
    assert err.value.details["conflicts"][0]["model_instance_ids"] == [8]
    assert err.value.details["conflicts"][0]["code"] == "in_use"
    assert len(await _owners(session)) == 2

    result = await service.reclaim(
        session, GPUAllocationReclaim(gpu_ids=["gpu-1:cuda:1"], force=True)
    )
    assert result.reclaimed == 1
    assert result.deleted_model_instance_ids == [8]
    assert await _owners(session) == {(1, 0): ORG_A}


@pytest.mark.asyncio
async def test_reclaim_by_org_takes_everything_it_holds(session, instances):
    await _assign(session, ORG_A, ["gpu-1:cuda:0"], worker_ids=[2])
    await _assign(session, ORG_B, ["gpu-1:cuda:5"])
    result = await service.reclaim(session, GPUAllocationReclaim(organization_id=ORG_A))
    assert result.reclaimed == 1 + 8
    assert await _owners(session) == {(1, 5): ORG_B}


@pytest.mark.asyncio
async def test_reclaim_by_worker_narrowed_to_one_org(session, instances):
    await _assign(session, ORG_A, ["gpu-1:cuda:0"])
    await _assign(session, ORG_B, ["gpu-1:cuda:1"])
    result = await service.reclaim(
        session, GPUAllocationReclaim(worker_ids=[1], organization_id=ORG_B)
    )
    assert result.reclaimed == 1
    assert await _owners(session) == {(1, 0): ORG_A}


@pytest.mark.asyncio
async def test_reclaiming_one_die_returns_the_whole_card(session, instances):
    await _assign(session, ORG_A, ["npu-1:cann:0"])
    result = await service.reclaim(
        session, GPUAllocationReclaim(gpu_ids=["npu-1:cann:1"])
    )
    assert result.reclaimed == 2
    assert await _owners(session) == {}


@pytest.mark.asyncio
async def test_sync_follows_renumbered_devices(session, instances):
    await _assign(session, ORG_A, ["gpu-1:cuda:0"])
    worker = await Worker.one_by_id(session, 1)
    devices = [_cuda(i) for i in range(8)]
    # The driver swaps indexes 0 and 3: the granted card is now index 3.
    devices[0].uuid, devices[3].uuid = "GPU-3", "GPU-0"
    worker.status = WorkerStatus(gpu_devices=devices)
    assert await service.sync_worker_allocations(session, worker) == 1
    assert await _owners(session) == {(1, 3): ORG_A}

    # A device that disappears is kept, orphaned, rather than dropped.
    worker.status = WorkerStatus(gpu_devices=devices[1:3])
    await service.sync_worker_allocations(session, worker)
    assert await _owners(session) == {(1, None): ORG_A}
    public = await service.to_public(
        session, list((await session.exec(select(GPUAllocation))).all())
    )
    assert public[0].orphaned and public[0].gpu_id is None


@pytest.mark.asyncio
async def test_scope_after_assign_matches_the_grant(session, instances):
    await _assign(session, ORG_A, ["gpu-1:cuda:2", "gpu-1:cuda:3"])
    worker = await Worker.one_by_id(session, 1)
    assert (await load_gpu_scope(session, 1, ORG_A)).allowed_indexes(worker) == {2, 3}
    # The cluster owner keeps the rest; another Org gets none.
    owner_scope = await load_gpu_scope(session, 1, PLATFORM)
    assert owner_scope.allowed_indexes(worker) == {0, 1, 4, 5, 6, 7}
    assert (await load_gpu_scope(session, 1, ORG_B)).allowed_indexes(worker) == set()


@pytest.mark.asyncio
async def test_summary_counts_cards_and_usage(session, instances):
    await _assign(session, ORG_A, ["gpu-1:cuda:0", "gpu-1:cuda:1"], worker_ids=[2])
    instances["instances"] = [_instance(9, ORG_A, 1, [1])]
    [item] = await service.summary(session)
    assert item.organization_id == ORG_A
    assert item.allocated_cards == 2 + 4
    assert item.allocated_devices == 2 + 8
    assert item.in_use_devices == 1
    assert item.model_instances == 1


@pytest.mark.asyncio
async def test_dies_of_one_910c_can_go_to_two_orgs(session, instances):
    """Each die runs models on its own, so splitting a card is allowed on
    request; the default keeps the card together."""
    a = await _assign(session, ORG_A, ["npu-1:cann:0"], whole_card=False)
    b = await _assign(session, ORG_B, ["npu-1:cann:1"], whole_card=False)
    assert (a.allocated, b.allocated) == (1, 1)
    assert await _owners(session) == {(2, 0): ORG_A, (2, 1): ORG_B}
    # A single die is a power-of-two share; no warning.
    assert a.warnings == []

    # Asking for the whole card now collides with the other Org's die.
    with pytest.raises(ConflictException):
        await _assign(session, ORG_A, ["npu-1:cann:0"])


@pytest.mark.asyncio
async def test_reclaiming_one_die_only_when_asked(session, instances):
    await _assign(session, ORG_A, ["npu-1:cann:0"])
    result = await service.reclaim(
        session, GPUAllocationReclaim(gpu_ids=["npu-1:cann:1"], whole_card=False)
    )
    assert result.reclaimed == 1
    assert await _owners(session) == {(2, 0): ORG_A}
