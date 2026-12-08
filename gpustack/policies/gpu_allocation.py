"""Which accelerator cards a deployment may be placed on.

A cluster belongs to one principal. GPU allocations
(:class:`~gpustack.schemas.gpu_allocations.GPUAllocation`) grant single cards
of it to other Organizations. For a model owned by principal ``P`` on cluster
``C`` the usable cards are:

- every card when ``C`` has no allocation at all (the unchanged behavior);
- otherwise the cards allocated to ``P``, plus — only when ``P`` owns ``C`` —
  the cards allocated to nobody.

So an allocated card is reserved for its Organization even against the
cluster owner, and an unallocated card of a partitioned cluster stays with the
owner.

Every placement decision reads this one rule: the worker filter that trims
what the candidate selectors see, the admission check run under the Worker
row locks before a placement is written, manual ``gpu_ids`` validation and
direct instance writes. Keeping them on one function is what keeps a
filtered search and its final check from disagreeing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.clusters import Cluster
from gpustack.schemas.gpu_allocations import GPUAllocation
from gpustack.schemas.workers import GPUDeviceInfo, Worker

logger = logging.getLogger(__name__)

DeviceRef = Tuple[int, str, str]
"""``(worker_id, gpu_type, device_key)`` — the stable identity of a device."""


def device_key(gpu: GPUDeviceInfo) -> str:
    """Stable identity of a logical device on its worker.

    The UUID when the runtime reports one; otherwise the card/chip address,
    which survives a renumbering of logical indexes as long as the card stays
    in its slot.
    """
    if gpu.uuid:
        return gpu.uuid
    return f"card:{gpu.device_index}:{gpu.device_chip_index}"


def card_key(gpu: GPUDeviceInfo) -> Tuple[str, int]:
    """Identity of the physical card a logical device sits on, per worker.

    Devices sharing it — the two dies of an Ascend 910C — are allocated
    together unless a request asks for single devices.
    """
    card = gpu.device_index if gpu.device_index is not None else gpu.index
    return (gpu.type or "", card if card is not None else -1)


def gpu_view_id(worker_name: str, gpu: GPUDeviceInfo) -> str:
    """The id ``gpu_devices_view`` lists the device under."""
    return f"{worker_name}:{gpu.type}:{gpu.index}"


def worker_with_gpu_devices(worker: Worker, devices: List[GPUDeviceInfo]) -> Worker:
    """A copy of ``worker`` whose ``status.gpu_devices`` is ``devices``.

    ``model_copy`` of a table model shares the original's SQLAlchemy instance
    state, so assigning an attribute on the copy marks the *original* row
    modified and a later flush would write a stale status back. The status is
    therefore placed in the copy's own ``__dict__``, where attribute reads
    find it, without going through instrumentation.
    """
    status = worker.status.model_copy(update={"gpu_devices": devices})
    trimmed = worker.model_copy()
    trimmed.__dict__["status"] = status
    return trimmed


@dataclass
class GPUScope:
    """The allocation picture of one cluster, seen by one principal."""

    principal_id: Optional[int]
    cluster_owner_id: Optional[int]
    owners: Dict[DeviceRef, int] = field(default_factory=dict)

    @property
    def restricted(self) -> bool:
        """Whether the cluster is partitioned at all."""
        return bool(self.owners)

    @property
    def is_cluster_owner(self) -> bool:
        return (
            self.principal_id is not None and self.principal_id == self.cluster_owner_id
        )

    def owner_of(self, worker_id: int, gpu: GPUDeviceInfo) -> Optional[int]:
        return self.owners.get((worker_id, gpu.type or "", device_key(gpu)))

    def allows(self, worker_id: int, gpu: GPUDeviceInfo) -> bool:
        if not self.restricted:
            return True
        owner = self.owner_of(worker_id, gpu)
        if owner is None:
            return self.is_cluster_owner
        return owner == self.principal_id

    def allowed_devices(self, worker: Worker) -> List[GPUDeviceInfo]:
        devices = (worker.status.gpu_devices if worker.status else None) or []
        return [gpu for gpu in devices if self.allows(worker.id, gpu)]

    def allowed_indexes(
        self, worker: Worker, gpu_type: Optional[str] = None
    ) -> Optional[Set[int]]:
        """Logical indexes usable on ``worker``; ``None`` when unrestricted."""
        if not self.restricted:
            return None
        return {
            gpu.index
            for gpu in self.allowed_devices(worker)
            if gpu_type is None or gpu.type == gpu_type
        }

    def has_devices_on(self, worker: Worker) -> bool:
        if not self.restricted:
            return True
        return bool(self.allowed_devices(worker))

    def trim(self, worker: Worker) -> Worker:
        """A copy of ``worker`` reporting only the devices this scope allows.

        The candidate selectors size and place by ``worker.status.gpu_devices``;
        handing them the trimmed copy makes a card outside the scope invisible
        to every backend's selection logic at once. Resource accounting is
        unaffected: other instances' claims are still read per worker id and
        GPU index.
        """
        if not self.restricted or worker.status is None:
            return worker
        kept = self.allowed_devices(worker)
        if len(kept) == len(worker.status.gpu_devices or []):
            return worker
        return worker_with_gpu_devices(worker, kept)

    def disallowed_indexes(
        self,
        worker: Worker,
        gpu_type: Optional[str],
        indexes: Optional[Iterable[int]],
    ) -> List[int]:
        """The subset of ``indexes`` this scope does not permit on ``worker``.

        An index the worker does not report at all is not permitted either:
        it cannot be proven to be an allowed card.
        """
        if not self.restricted or not indexes:
            return []
        by_index = {
            gpu.index: gpu
            for gpu in ((worker.status.gpu_devices if worker.status else None) or [])
            if gpu_type is None or gpu.type == gpu_type
        }
        return [
            index
            for index in indexes
            if index not in by_index or not self.allows(worker.id, by_index[index])
        ]

    def count_allowed(self, workers: Iterable[Worker]) -> int:
        return sum(len(self.allowed_devices(w)) for w in workers)


def build_gpu_scope(
    principal_id: Optional[int],
    cluster_owner_id: Optional[int],
    allocations: Iterable[Tuple[int, str, str, int]],
) -> GPUScope:
    owners = {
        (worker_id, gpu_type or "", key): owner
        for worker_id, gpu_type, key, owner in allocations
    }
    return GPUScope(
        principal_id=principal_id, cluster_owner_id=cluster_owner_id, owners=owners
    )


async def load_gpu_scope(
    session: AsyncSession,
    cluster_id: Optional[int],
    principal_id: Optional[int],
    cluster_owner_id: Optional[int] = None,
) -> GPUScope:
    """Load the allocation picture of ``cluster_id`` for ``principal_id``."""
    if cluster_id is None:
        return GPUScope(principal_id=principal_id, cluster_owner_id=None)
    if cluster_owner_id is None:
        cluster = await Cluster.one_by_id(session, cluster_id)
        cluster_owner_id = getattr(cluster, "owner_principal_id", None)
    rows = (
        await session.exec(
            select(
                GPUAllocation.worker_id,
                GPUAllocation.gpu_type,
                GPUAllocation.device_key,
                GPUAllocation.principal_id,
            ).where(GPUAllocation.cluster_id == cluster_id)
        )
    ).all()
    return build_gpu_scope(principal_id, cluster_owner_id, rows)


async def load_model_gpu_scope(session: AsyncSession, model) -> GPUScope:
    """The scope a model (or model spec) is placed under."""
    return await load_gpu_scope(
        session,
        getattr(model, "cluster_id", None),
        getattr(model, "owner_principal_id", None),
    )


async def principal_has_allocation(
    session: AsyncSession, cluster_id: int, principal_id: Optional[int]
) -> bool:
    """Whether ``principal_id`` holds at least one card of ``cluster_id``."""
    if principal_id is None:
        return False
    row = (
        await session.exec(
            select(GPUAllocation.id)
            .where(
                GPUAllocation.cluster_id == cluster_id,
                GPUAllocation.principal_id == principal_id,
            )
            .limit(1)
        )
    ).first()
    return row is not None


async def allocated_cluster_ids(
    session: AsyncSession, principal_id: Optional[int]
) -> Set[int]:
    """Clusters on which ``principal_id`` holds at least one card."""
    if principal_id is None:
        return set()
    rows = (
        await session.exec(
            select(GPUAllocation.cluster_id)
            .where(GPUAllocation.principal_id == principal_id)
            .distinct()
        )
    ).all()
    return set(rows)


def describe_scope(scope: GPUScope, workers: Iterable[Worker]) -> str:
    """One line naming the Organization's share, for scheduling messages."""
    workers = list(workers)
    allowed = scope.count_allowed(workers)
    hosts = sum(1 for w in workers if scope.allowed_devices(w))
    return (
        f"GPUs available to this organization on the cluster: {allowed} "
        f"on {hosts} {'worker' if hosts == 1 else 'workers'}."
    )
