"""What an Organization sees of the workers it holds GPU allocations on.

Workers, GPU devices and model files carry their cluster owner's
``owner_principal_id``, so the plain tenant filter shows an Organization
nothing of a cluster it only holds cards on. This module widens those reads
for such an Organization — and only as far as its cards reach:

- a worker is listed when the Organization holds a card on it, with
  ``status.gpu_devices`` reduced to those cards;
- a GPU device is listed when it is one of those cards;
- a model file is listed when it sits on such a worker (read-only: writes
  keep requiring ownership).

Everything here is additive to :func:`gpustack.api.tenant.tenant_list_conditions`
and only applies to a resolved Organization context; platform-admin "All"
mode and system principals are untouched.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from sqlalchemy import and_, exists, or_
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.tenant import (
    TenantContext,
    bypass_tenant_filter,
    cluster_scoped_system,
    tenant_stream_filter,
)
from gpustack.policies.gpu_allocation import device_key
from gpustack.schemas.gpu_allocations import GPUAllocation

DeviceIdent = Tuple[str, str]
"""``(gpu_type, device_key)`` within one worker."""

# How long a watch stream trusts the allocation picture it loaded before
# reading it again. Allocation changes are rare, administrator-driven
# events; a stream catching up within this window is acceptable, while
# placement itself never relies on this cache.
_STREAM_VIEW_TTL_SECONDS = 10.0


def allocation_view_applies(ctx: Optional[TenantContext]) -> bool:
    """Whether ``ctx`` is an Organization context holding GPU allocations."""
    return (
        ctx is not None
        and not cluster_scoped_system(ctx)
        and not bypass_tenant_filter(ctx)
        and ctx.current_principal_id is not None
        and bool(ctx.gpu_allocation_cluster_ids)
    )


@dataclass
class AllocationView:
    principal_id: int
    devices: Dict[int, Set[DeviceIdent]] = field(default_factory=dict)

    @property
    def worker_ids(self) -> Set[int]:
        return set(self.devices)

    def is_owner(self, resource: Any) -> bool:
        return getattr(resource, "owner_principal_id", None) == self.principal_id

    def covers_worker(self, worker_id: Optional[int]) -> bool:
        return worker_id in self.devices

    def allows_device(self, worker_id: Optional[int], gpu: Any) -> bool:
        if worker_id not in self.devices:
            return False
        return (getattr(gpu, "type", None) or "", device_key(gpu)) in self.devices[
            worker_id
        ]

    def trim_worker(self, worker: Any) -> None:
        """Reduce ``worker.status.gpu_devices`` to this view's cards.

        A no-op for the worker's owner. The status is replaced by a copy
        rather than edited: projections of one bus event can share their
        nested status object across subscribers.
        """
        if self.is_owner(worker):
            return
        status = getattr(worker, "status", None)
        devices = getattr(status, "gpu_devices", None) if status else None
        if not devices:
            return
        worker_id = getattr(worker, "id", None)
        kept = [gpu for gpu in devices if self.allows_device(worker_id, gpu)]
        trimmed = status.model_copy(update={"gpu_devices": kept})
        if hasattr(worker, "_sa_instance_state"):
            # Never dirty a table row: see worker_with_gpu_devices.
            worker.__dict__["status"] = trimmed
        else:
            worker.status = trimmed

    def worker_visible(self, worker: Any) -> bool:
        return self.is_owner(worker) or self.covers_worker(getattr(worker, "id", None))

    def gpu_device_visible(self, device: Any) -> bool:
        return self.is_owner(device) or self.allows_device(
            getattr(device, "worker_id", None), device
        )

    def model_file_visible(self, model_file: Any) -> bool:
        return self.is_owner(model_file) or self.covers_worker(
            getattr(model_file, "worker_id", None)
        )


async def load_allocation_view(
    session: AsyncSession, ctx: Optional[TenantContext]
) -> Optional[AllocationView]:
    """The Organization's allocated cards, or None when nothing widens."""
    if not allocation_view_applies(ctx):
        return None
    principal_id = ctx.current_principal_id
    rows = (
        await session.exec(
            select(
                GPUAllocation.worker_id,
                GPUAllocation.gpu_type,
                GPUAllocation.device_key,
            ).where(GPUAllocation.principal_id == principal_id)
        )
    ).all()
    view = AllocationView(principal_id=principal_id)
    for worker_id, gpu_type, key in rows:
        view.devices.setdefault(worker_id, set()).add((gpu_type or "", key))
    return view


def worker_list_conditions(
    conditions: List[Any], view: Optional[AllocationView], model
) -> List[Any]:
    """Widen tenant list ``conditions`` to the workers holding the Org's cards.

    ``conditions`` are what ``tenant_list_conditions`` gives for ``model``,
    which is ``Worker`` or ``ModelFile`` (anything with ``owner_principal_id``
    and a worker id column). No conditions means an unfiltered caller, which
    sees everything already.
    """
    if view is None or not view.devices or not conditions:
        return conditions
    worker_column = model.id if model.__name__ == "Worker" else model.worker_id
    return [
        or_(
            and_(*conditions),
            worker_column.in_(view.worker_ids),
        )
    ]


def gpu_device_list_conditions(ctx: TenantContext, view: Optional[AllocationView]):
    """List conditions for ``gpu_devices_view`` including the Org's cards.

    Matches on the logical index recorded on the allocation. Rows are
    re-checked by device identity afterwards (see :func:`filter_gpu_devices`),
    so an index that has not been re-synced yet can hide a card briefly but
    never reveal another Organization's.
    """
    from gpustack.api.tenant import tenant_list_conditions
    from gpustack.schemas.gpu_devices import GPUDevice

    conditions = tenant_list_conditions(ctx, GPUDevice)
    if view is None or not view.devices or not conditions:
        return conditions
    allocated = exists().where(
        GPUAllocation.principal_id == view.principal_id,
        GPUAllocation.worker_id == GPUDevice.worker_id,
        GPUAllocation.gpu_type == GPUDevice.type,
        GPUAllocation.gpu_index == GPUDevice.index,
    )
    return [or_(and_(*conditions), allocated)]


def allocated_cluster_list_conditions(
    ctx: TenantContext, conditions: List[Any], model
) -> List[Any]:
    """Widen cluster list ``conditions`` to the clusters the Org holds cards on.

    Used where a list is otherwise limited to the clusters the caller
    manages: the Org works on its cards there, so such a cluster belongs in
    its cluster, node and deployment views, read-only. No conditions means an
    unfiltered caller, which sees everything already.
    """
    if not conditions or not allocation_view_applies(ctx):
        return conditions
    return [
        or_(
            and_(*conditions),
            model.id.in_(ctx.gpu_allocation_cluster_ids),
        )
    ]


def holds_cards_on_cluster(ctx: Optional[TenantContext], cluster_id: Any) -> bool:
    """Whether the Organization of ``ctx`` holds GPU allocations on the cluster."""
    return allocation_view_applies(ctx) and cluster_id in ctx.gpu_allocation_cluster_ids


def sees_cluster_through_allocation(ctx: TenantContext, cluster: Any) -> bool:
    """Whether ``cluster`` is visible to ``ctx`` only because of allocations.

    Such a viewer gets the cluster's counts reduced to its own share; owners
    and ``cluster_access`` grantees keep the cluster-wide figures.
    """
    if not allocation_view_applies(ctx):
        return False
    cluster_id = getattr(cluster, "id", None)
    return (
        cluster_id in ctx.gpu_allocation_cluster_ids
        and getattr(cluster, "owner_principal_id", None) != ctx.current_principal_id
        and cluster_id not in ctx.accessible_cluster_ids
    )


async def allocation_cluster_counts(
    session: AsyncSession, view: AllocationView, cluster_id: int
) -> Dict[str, int]:
    """``workers`` / ``ready_workers`` / ``gpus`` / ``models`` of one cluster,
    counted over the Organization's share of it."""
    from gpustack.schemas.models import Model
    from gpustack.schemas.workers import Worker, WorkerStateEnum

    workers = await Worker.all_by_fields(
        session,
        fields={"cluster_id": cluster_id, "deleted_at": None},
        extra_conditions=[Worker.id.in_(view.worker_ids or {-1})],
    )
    gpus = 0
    ready = 0
    for worker in workers:
        devices = (worker.status.gpu_devices if worker.status else None) or []
        gpus += sum(1 for gpu in devices if view.allows_device(worker.id, gpu))
        if worker.state == WorkerStateEnum.READY:
            ready += 1
    models = await Model.count_by_fields(
        session,
        {
            "cluster_id": cluster_id,
            "owner_principal_id": view.principal_id,
            "deleted_at": None,
        },
    )
    return {
        "workers": len(workers),
        "ready_workers": ready,
        "gpus": gpus,
        "models": models,
    }


async def scope_cluster_counts(
    session: AsyncSession, ctx: TenantContext, clusters: Any
) -> None:
    """Reduce the counts of allocation-only clusters in ``clusters`` in place.

    Accepts ``Cluster`` rows (whose counts are private overrides) or
    ``ClusterPublic`` objects (plain fields).
    """
    targets = [c for c in clusters if sees_cluster_through_allocation(ctx, c)]
    if not targets:
        return
    view = await load_allocation_view(session, ctx)
    if view is None:
        return
    for cluster in targets:
        counts = await allocation_cluster_counts(session, view, cluster.id)
        for name, value in counts.items():
            _override_count(cluster, name, value)


def _override_count(cluster: Any, name: str, value: int) -> None:
    """Set one count on a ``Cluster`` row or a ``ClusterPublic`` object.

    A ``Cluster`` row exposes its counts as computed properties backed by
    private attributes. A row loaded from the database has no private
    storage yet (``__pydantic_private__`` is None), and reading or writing a
    private attribute then raises ``TypeError`` rather than
    ``AttributeError``, so the storage is created, with the declared
    defaults, before the override is written.
    """
    private_attributes = getattr(type(cluster), "__private_attributes__", {})
    private_name = f"_{name}"
    if private_name not in private_attributes:
        setattr(cluster, name, value)
        return
    if getattr(cluster, "__pydantic_private__", None) is None:
        object.__setattr__(
            cluster,
            "__pydantic_private__",
            {
                key: attribute.get_default()
                for key, attribute in private_attributes.items()
            },
        )
    setattr(cluster, private_name, value)


class LiveAllocationView:
    """An :class:`AllocationView` for a long-lived watch stream.

    Reloads after :data:`_STREAM_VIEW_TTL_SECONDS` so grants and reclaims
    reach open streams without a reconnect.
    """

    def __init__(self, ctx: TenantContext):
        self._ctx = ctx
        self._view: Optional[AllocationView] = None
        self._loaded_at = 0.0

    async def get(self) -> Optional[AllocationView]:
        now = time.monotonic()
        if self._view is None or now - self._loaded_at > _STREAM_VIEW_TTL_SECONDS:
            from gpustack.server.db import async_session

            async with async_session() as session:
                self._view = await load_allocation_view(session, self._ctx)
            self._loaded_at = now
        return self._view


def allocation_stream_filter(
    ctx: TenantContext,
    model: Any,
    live: LiveAllocationView,
    visible: Callable[[AllocationView, Any], bool],
):
    """Tenant stream filter widened by ``visible`` for allocation holders."""
    base = tenant_stream_filter(ctx, model)

    async def predicate(resource: Any) -> bool:
        if base(resource):
            return True
        if not allocation_view_applies(ctx):
            return False
        view = await live.get()
        return view is not None and visible(view, resource)

    return predicate
