"""Cluster lists for an Organization that holds GPU allocations.

Cluster 1 belongs to the platform and Org A holds two of its cards; cluster 2
belongs to Org A; cluster 3 belongs to the platform and nobody holds cards on
it.
"""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.orm import selectinload
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

import gpustack.schemas  # noqa: F401  (registers every table)
from gpustack.api.gpu_allocation_visibility import scope_cluster_counts
from gpustack.api.tenant import TenantContext
from gpustack.routes.clusters import _cluster_list_check, _cluster_list_conditions
from gpustack.schemas.clusters import Cluster, ClusterProvider, ClusterPublic
from gpustack.schemas.gpu_allocations import GPUAllocation
from gpustack.schemas.principals import OrgRole, Principal, PrincipalType
from gpustack.schemas.workers import (
    GPUDeviceStatus,
    Worker,
    WorkerStateEnum,
    WorkerStatus,
)

PLATFORM = 1
ORG_A = 10
USER_A = 20


def _cuda(index: int) -> GPUDeviceStatus:
    return GPUDeviceStatus(
        index=index,
        name="RTX",
        vendor="NVIDIA",
        type="cuda",
        uuid=f"GPU-{index}",
        device_index=index,
    )


def _worker(id: int, cluster_id: int, owner: int) -> Worker:
    return Worker(
        id=id,
        name=f"w{id}",
        hostname=f"w{id}",
        ip=f"192.0.2.{id}",
        ifname="eth0",
        port=10150,
        worker_uuid=f"w{id}",
        cluster_id=cluster_id,
        owner_principal_id=owner,
        state=WorkerStateEnum.READY,
        heartbeat_time=datetime.now(timezone.utc),
        status=WorkerStatus(gpu_devices=[_cuda(i) for i in range(4)]),
    )


@pytest_asyncio.fixture
async def engine():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    async with AsyncSession(engine, expire_on_commit=False) as s:
        s.add_all(
            [
                Principal(id=PLATFORM, name="platform", kind=PrincipalType.ORG),
                Principal(id=ORG_A, name="team-a", kind=PrincipalType.ORG),
                Principal(id=USER_A, name="alice", kind=PrincipalType.USER),
            ]
        )
        await s.commit()
        s.add_all(
            [
                Cluster(
                    id=1,
                    name="shared",
                    provider=ClusterProvider.Docker,
                    owner_principal_id=PLATFORM,
                ),
                Cluster(
                    id=2,
                    name="own",
                    provider=ClusterProvider.Docker,
                    owner_principal_id=ORG_A,
                ),
                Cluster(
                    id=3,
                    name="other",
                    provider=ClusterProvider.Docker,
                    owner_principal_id=PLATFORM,
                ),
            ]
        )
        await s.commit()
        s.add_all(
            [
                _worker(1, 1, PLATFORM),
                _worker(2, 1, PLATFORM),
                _worker(3, 3, PLATFORM),
            ]
        )
        await s.commit()
        s.add_all(
            [
                GPUAllocation(
                    cluster_id=1,
                    worker_id=1,
                    principal_id=ORG_A,
                    gpu_type="cuda",
                    device_key=f"GPU-{i}",
                    uuid=f"GPU-{i}",
                    device_index=i,
                    gpu_index=i,
                )
                for i in (0, 1)
            ]
        )
        await s.commit()
    yield engine
    await engine.dispose()


def _ctx(role: OrgRole = OrgRole.OWNER) -> TenantContext:
    return TenantContext(
        user=SimpleNamespace(kind=PrincipalType.USER, id=USER_A, name="alice"),
        is_platform_admin=False,
        current_principal_id=ORG_A,
        org_role=role,
        gpu_allocation_cluster_ids={1},
    )


async def _listed(engine, conditions) -> set:
    async with AsyncSession(engine) as s:
        rows = (await s.exec(select(Cluster.id).where(*conditions))).all()
    return set(rows)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role, mine, include_allocated, expected",
    [
        (OrgRole.OWNER, True, False, {2}),
        (OrgRole.OWNER, True, True, {1, 2}),
        (OrgRole.OWNER, False, False, {1, 2}),
        (OrgRole.MEMBER, True, True, {1}),
        (OrgRole.MEMBER, True, False, set()),
    ],
)
async def test_list_includes_allocated_clusters_only_when_asked(
    engine, role, mine, include_allocated, expected
):
    ctx = _ctx(role)
    conditions = _cluster_list_conditions(ctx, mine, include_allocated)

    assert await _listed(engine, conditions) == expected

    check = _cluster_list_check(ctx, mine, include_allocated)
    async with AsyncSession(engine) as s:
        clusters = (await s.exec(select(Cluster))).all()
    assert {c.id for c in clusters if check(c)} == expected


@pytest.mark.asyncio
async def test_platform_admin_view_is_unfiltered(engine):
    ctx = TenantContext(
        user=SimpleNamespace(kind=PrincipalType.USER, id=99, name="admin"),
        is_platform_admin=True,
        current_principal_id=None,
        org_role=None,
    )

    conditions = _cluster_list_conditions(ctx, True, True)

    assert await _listed(engine, conditions) == {1, 2, 3}


@pytest.mark.asyncio
async def test_counts_of_a_loaded_cluster_row_cover_only_the_org_share(engine):
    async with AsyncSession(engine) as s:
        cluster = (await s.exec(select(Cluster).where(Cluster.id == 1))).one()

        await scope_cluster_counts(s, _ctx(), [cluster])

        public = ClusterPublic.model_validate(cluster)
    assert (public.workers, public.ready_workers, public.gpus, public.models) == (
        1,
        1,
        2,
        0,
    )


@pytest.mark.asyncio
async def test_counts_of_an_owned_cluster_are_cluster_wide(engine):
    async with AsyncSession(engine) as s:
        cluster = (
            await s.exec(
                select(Cluster)
                .where(Cluster.id == 3)
                .options(
                    selectinload(Cluster.cluster_workers),
                    selectinload(Cluster.cluster_models),
                )
            )
        ).one()
        ctx = TenantContext(
            user=SimpleNamespace(kind=PrincipalType.USER, id=USER_A, name="alice"),
            is_platform_admin=False,
            current_principal_id=PLATFORM,
            org_role=OrgRole.OWNER,
        )

        await scope_cluster_counts(s, ctx, [cluster])

        public = ClusterPublic.model_validate(cluster)
    assert (public.workers, public.gpus) == (1, 4)
