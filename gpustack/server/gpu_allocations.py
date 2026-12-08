"""Granting cards to Organizations and taking them back.

Every change runs under ``SELECT … FOR UPDATE`` locks on the affected Worker
rows. The scheduler takes the same locks before it writes a placement (see
``scheduler._lock_scheduling_admission``), so an allocation change and a
placement on the same worker are serialized: a placement either committed
before the change (and is then seen here as an instance holding the card) or
is admitted against the new allocation picture.

Changes are all-or-nothing. A card that cannot change hands — allocated to
another Organization, or still held by a model instance — makes the whole
request fail with a 409 listing every such card, unless ``force`` asks for
the holding instances to be deleted.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import (
    BadRequestException,
    ConflictException,
    InternalServerErrorException,
    NotFoundException,
)
from gpustack.policies.gpu_allocation import card_key, device_key, gpu_view_id
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.gpu_allocations import (
    GPUAllocation,
    GPUAllocationAssign,
    NOTICE_NPU_NOT_POWER_OF_TWO,
    GPUAllocationConflict,
    GPUAllocationConflictCode,
    GPUAllocationNotice,
    GPUAllocationPublic,
    GPUAllocationReclaim,
    GPUAllocationResult,
    GPUAllocationSummaryItem,
)
from gpustack.schemas.models import ModelInstance
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.workers import GPUDeviceStatus, Worker
from gpustack.server.bus import EventType
from gpustack.server.db import async_session
from gpustack.utils.gpu import parse_gpu_id

logger = logging.getLogger(__name__)


@dataclass
class _Card:
    """One physical card: every logical device sharing it on a worker."""

    worker: Worker
    devices: List[GPUDeviceStatus] = field(default_factory=list)

    @property
    def label(self) -> str:
        return gpu_view_id(self.worker.name, self.devices[0])

    @property
    def indexes(self) -> Set[int]:
        return {d.index for d in self.devices if d.index is not None}


def _worker_devices(worker: Worker) -> List[GPUDeviceStatus]:
    return list((worker.status.gpu_devices if worker.status else None) or [])


def _cards_of(worker: Worker) -> Dict[Tuple[str, int], _Card]:
    cards: Dict[Tuple[str, int], _Card] = {}
    for gpu in _worker_devices(worker):
        cards.setdefault(card_key(gpu), _Card(worker=worker)).devices.append(gpu)
    return cards


async def _load_org(session: AsyncSession, organization_id: int) -> Principal:
    org = await Principal.one_by_id(session, organization_id)
    if org is None or org.deleted_at is not None or org.kind != PrincipalType.ORG:
        raise NotFoundException(message=f"Organization {organization_id} not found")
    return org


async def _lock_workers(
    session: AsyncSession,
    cluster_id: Optional[int],
    gpu_ids: Iterable[str],
    worker_ids: Iterable[int],
) -> Dict[int, Worker]:
    """Resolve and lock every worker a request names, in id order."""
    ids: Set[int] = set(worker_ids)
    names: Set[str] = set()
    for gpu_id in gpu_ids:
        ok, parsed = parse_gpu_id(gpu_id)
        if not ok:
            raise BadRequestException(message=f"Invalid GPU ID: {gpu_id}")
        names.add(parsed["worker_name"])
    if names:
        conditions = [Worker.name.in_(names), Worker.deleted_at.is_(None)]
        if cluster_id is not None:
            conditions.append(Worker.cluster_id == cluster_id)
        rows = (await session.exec(select(Worker).where(*conditions))).all()
        by_name: Dict[str, List[Worker]] = defaultdict(list)
        for w in rows:
            by_name[w.name].append(w)
        for name in names:
            if not by_name.get(name):
                raise NotFoundException(message=f"Worker {name} not found")
            if len(by_name[name]) > 1:
                raise BadRequestException(
                    message=(
                        f"Worker name {name} exists in several clusters; "
                        "specify cluster_id"
                    )
                )
            ids.add(by_name[name][0].id)
    workers = await Worker.all_by_ids(
        session, sorted(ids), for_update=True, refresh=True
    )
    found = {w.id: w for w in workers if w.deleted_at is None}
    missing = ids - set(found)
    if missing:
        raise NotFoundException(message=f"Workers {sorted(missing)} not found")
    if cluster_id is not None:
        foreign = [w.name for w in found.values() if w.cluster_id != cluster_id]
        if foreign:
            raise BadRequestException(
                message=f"Workers {foreign} do not belong to cluster {cluster_id}"
            )
    return found


def _units_of(worker: Worker, whole_card: bool) -> Dict[Tuple[str, Any], _Card]:
    """The units a worker's devices are allocated in: cards, or single devices."""
    if whole_card:
        return dict(_cards_of(worker))
    return {
        ((gpu.type or ""), device_key(gpu)): _Card(worker=worker, devices=[gpu])
        for gpu in _worker_devices(worker)
    }


def _unit_key(gpu: GPUDeviceStatus, whole_card: bool) -> Tuple[str, Any]:
    return card_key(gpu) if whole_card else ((gpu.type or ""), device_key(gpu))


def _select_cards(
    workers: Dict[int, Worker],
    gpu_ids: Iterable[str],
    worker_ids: Iterable[int],
    whole_card: bool = True,
) -> List[_Card]:
    """Units named by ``gpu_ids`` or ``worker_ids``.

    With ``whole_card`` a named device stands for its whole card (both dies
    of an Ascend 910C); without it each device is its own unit.
    """
    selected: Dict[Tuple[int, str, Any], _Card] = {}
    by_name = {w.name: w for w in workers.values()}
    for gpu_id in gpu_ids:
        _, parsed = parse_gpu_id(gpu_id)
        worker = by_name[parsed["worker_name"]]
        index = int(parsed["gpu_index"])
        gpu = next(
            (
                d
                for d in _worker_devices(worker)
                if d.index == index and d.type == parsed["device"]
            ),
            None,
        )
        if gpu is None:
            raise NotFoundException(message=f"GPU {gpu_id} not found")
        key = _unit_key(gpu, whole_card)
        selected[(worker.id, *key)] = _units_of(worker, whole_card)[key]
    for worker_id in worker_ids:
        worker = workers[worker_id]
        cards = _units_of(worker, whole_card)
        if not cards:
            raise BadRequestException(message=f"Worker {worker.name} reports no GPUs")
        for key, card in cards.items():
            selected[(worker.id, *key)] = card
    return list(selected.values())


async def _instances_on(
    session: AsyncSession, cluster_ids: Iterable[int]
) -> List[ModelInstance]:
    stmt = select(ModelInstance).where(
        ModelInstance.cluster_id.in_(set(cluster_ids)),
        ModelInstance.deleted_at.is_(None),
    )
    return list((await session.exec(stmt)).all())


def _holders(
    instances: List[ModelInstance], worker_id: int, indexes: Set[int]
) -> List[ModelInstance]:
    """Instances with a main or subordinate binding on any of ``indexes``."""
    holders = []
    for mi in instances:
        bindings = [(mi.worker_id, mi.gpu_indexes)]
        if mi.distributed_servers:
            bindings += [
                (sub.worker_id, sub.gpu_indexes)
                for sub in mi.distributed_servers.subordinate_workers or []
            ]
        if any(
            wid == worker_id and indexes.intersection(gpu_indexes or [])
            for wid, gpu_indexes in bindings
        ):
            holders.append(mi)
    return holders


async def _delete_instances(session: AsyncSession, instances: List[ModelInstance]):
    from gpustack.server.services import ModelInstanceService

    if not instances:
        return []
    try:
        await ModelInstanceService(session).batch_delete(instances)
    except Exception as e:
        raise InternalServerErrorException(
            message=(
                "GPU allocation changed, but deleting the model instances holding "
                f"the cards failed ({e}); delete instances "
                f"{sorted(mi.id for mi in instances)} manually"
            )
        )
    return sorted(mi.id for mi in instances)


def _raise_conflicts(conflicts: List[GPUAllocationConflict], action: str) -> None:
    if not conflicts:
        return
    raise ConflictException(
        message=(
            f"Cannot {action} {len(conflicts)} "
            f"{'card' if len(conflicts) == 1 else 'cards'}: "
            + "; ".join(f"{c.gpu_id}: {c.reason}" for c in conflicts[:10])
            + (" …" if len(conflicts) > 10 else "")
        ),
        details={"conflicts": [c.model_dump() for c in conflicts]},
    )


def _ascend_warnings(
    npu_devices: Dict[str, Set[str]], organization_id: int
) -> List[GPUAllocationNotice]:
    """Flag workers where an Org ends up holding a non-power-of-two NPU count.

    Ascend tensor parallelism runs on 1, 2, 4, 8 or 16 devices (a 910C die
    is one device), so such a share leaves devices that no single tensor-
    parallel deployment can use together. A warning, not a refusal: smaller
    deployments use them fine.
    """
    notices = []
    for worker_name, devices in sorted(npu_devices.items()):
        count = len(devices)
        if count and count & (count - 1):
            notices.append(
                GPUAllocationNotice(
                    code=NOTICE_NPU_NOT_POWER_OF_TWO,
                    organization_id=organization_id,
                    worker_name=worker_name,
                    devices=count,
                )
            )
    return notices


def _notice_text(notice: GPUAllocationNotice) -> str:
    return (
        f"The organization holds {notice.devices} NPU devices on worker "
        f"{notice.worker_name}; Ascend tensor parallelism usually needs a "
        "power of two"
    )


@dataclass
class _AssignPlan:
    rows: List[GPUAllocation] = field(default_factory=list)
    doomed: Dict[int, ModelInstance] = field(default_factory=dict)
    unchanged: int = 0
    conflicts: List[GPUAllocationConflict] = field(default_factory=list)
    notices: List[GPUAllocationNotice] = field(default_factory=list)


async def _plan_assign(
    session: AsyncSession,
    request: GPUAllocationAssign,
    *,
    granted_by: Optional[int],
    force: bool,
    claimed: Dict[Tuple[int, str, str], int],
) -> _AssignPlan:
    """Work out one assignment under the worker locks, writing nothing.

    ``claimed`` collects the devices planned so far in the same transaction,
    so a batch naming one card for two Organizations is a conflict rather
    than a silent last-writer-wins.
    """
    org = await _load_org(session, request.organization_id)
    workers = await _lock_workers(
        session, request.cluster_id, request.gpu_ids, request.worker_ids
    )
    cards = _select_cards(
        workers, request.gpu_ids, request.worker_ids, request.whole_card
    )
    cluster_ids = {c.worker.cluster_id for c in cards}
    clusters = await Cluster.all_by_ids(session, sorted(cluster_ids))
    owned = [c.name for c in clusters if c.owner_principal_id == org.id]
    if owned:
        raise BadRequestException(
            message=(
                f"Organization {org.name} owns cluster(s) {owned}; its cards "
                "there need no allocation"
            )
        )

    existing = await _allocations_of_workers(session, workers.keys())
    instances = await _instances_on(session, cluster_ids)
    plan = _AssignPlan()
    npu_devices: Dict[str, Set[str]] = defaultdict(set)
    for row in existing.values():
        if row.principal_id == org.id and row.gpu_type == "cann":
            npu_devices[workers[row.worker_id].name].add(row.device_key)
    for card in cards:
        for gpu in card.devices:
            if gpu.type == "cann":
                npu_devices[card.worker.name].add(device_key(gpu))
        idents = [
            (card.worker.id, gpu.type or "", device_key(gpu)) for gpu in card.devices
        ]
        taken = next(
            (
                existing[i].principal_id
                for i in idents
                if i in existing and existing[i].principal_id != org.id
            ),
            None,
        ) or next(
            (claimed[i] for i in idents if claimed.get(i, org.id) != org.id), None
        )
        if taken is not None:
            plan.conflicts.append(
                GPUAllocationConflict(
                    gpu_id=card.label,
                    code=GPUAllocationConflictCode.ALLOCATED_TO_OTHER_ORG,
                    reason=f"allocated to organization {taken}; reclaim it first",
                    organization_id=taken,
                )
            )
            continue
        foreign = [
            mi
            for mi in _holders(instances, card.worker.id, card.indexes)
            if mi.owner_principal_id != org.id
        ]
        if foreign and not force:
            plan.conflicts.append(
                GPUAllocationConflict(
                    gpu_id=card.label,
                    code=GPUAllocationConflictCode.IN_USE_BY_OTHER_OWNER,
                    reason="in use by model instances of another owner",
                    organization_id=foreign[0].owner_principal_id,
                    model_instance_ids=sorted(mi.id for mi in foreign),
                )
            )
            continue
        plan.doomed.update({mi.id: mi for mi in foreign})
        for gpu, ident in zip(card.devices, idents):
            if ident in existing or ident in claimed:
                plan.unchanged += 1
                continue
            claimed[ident] = org.id
            plan.rows.append(
                GPUAllocation(
                    cluster_id=card.worker.cluster_id,
                    worker_id=card.worker.id,
                    principal_id=org.id,
                    gpu_type=gpu.type or "",
                    device_key=device_key(gpu),
                    uuid=gpu.uuid or None,
                    device_index=gpu.device_index,
                    device_chip_index=gpu.device_chip_index,
                    gpu_index=gpu.index,
                    gpu_name=gpu.name or None,
                    granted_by=granted_by,
                )
            )
    plan.notices = _ascend_warnings(npu_devices, org.id)
    return plan


async def assign_batch(
    session: AsyncSession,
    items: List[GPUAllocationAssign],
    *,
    granted_by: Optional[int],
    force: bool = False,
) -> GPUAllocationResult:
    """Grant cards to one or more Organizations in one transaction."""
    claimed: Dict[Tuple[int, str, str], int] = {}
    rows: List[GPUAllocation] = []
    doomed: Dict[int, ModelInstance] = {}
    conflicts: List[GPUAllocationConflict] = []
    result = GPUAllocationResult()
    try:
        for item in items:
            plan = await _plan_assign(
                session,
                item,
                granted_by=granted_by,
                force=force or item.force,
                claimed=claimed,
            )
            rows.extend(plan.rows)
            doomed.update(plan.doomed)
            conflicts.extend(plan.conflicts)
            result.unchanged += plan.unchanged
            result.notices.extend(plan.notices)
            result.warnings.extend(_notice_text(n) for n in plan.notices)
        _raise_conflicts(conflicts, "allocate")
        for row in rows:
            session.add(row)
            GPUAllocation._publish_event_after_commit(session, EventType.CREATED, row)
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    result.allocated = len(rows)
    result.deleted_model_instance_ids = await _delete_instances(
        session, list(doomed.values())
    )
    return result


async def assign(
    session: AsyncSession,
    request: GPUAllocationAssign,
    *,
    granted_by: Optional[int],
) -> GPUAllocationResult:
    """Grant the requested cards to one Organization."""
    return await assign_batch(
        session, [request], granted_by=granted_by, force=request.force
    )


async def _reclaim_selection(
    session: AsyncSession,
    request: GPUAllocationReclaim,
) -> Tuple[Dict[int, Worker], Dict[int, GPUAllocation]]:
    """Lock the affected workers and pick the rows a reclaim removes.

    The union of the ``gpu_ids`` and ``worker_ids`` selectors; with neither,
    everything granted to ``organization_id``. ``organization_id`` alongside
    selectors narrows them to that Organization's rows.
    """
    org_rows: List[GPUAllocation] = []
    if request.organization_id is not None:
        await _load_org(session, request.organization_id)
        org_rows = list(
            (
                await session.exec(
                    select(GPUAllocation).where(
                        GPUAllocation.principal_id == request.organization_id
                    )
                )
            ).all()
        )
    by_selector = bool(request.gpu_ids or request.worker_ids)
    lock_ids = set(request.worker_ids)
    if not by_selector:
        lock_ids |= {r.worker_id for r in org_rows}
    workers = await _lock_workers(
        session, request.cluster_id, request.gpu_ids, lock_ids
    )
    existing = await _allocations_of_workers(session, workers.keys())

    selected: Dict[int, GPUAllocation] = {}
    by_name = {w.name: w for w in workers.values()}
    for gpu_id in request.gpu_ids:
        _, parsed = parse_gpu_id(gpu_id)
        worker = by_name[parsed["worker_name"]]
        index = int(parsed["gpu_index"])
        matched = [
            row
            for row in existing.values()
            if row.worker_id == worker.id
            and row.gpu_type == parsed["device"]
            and _current_index(worker, row) == index
        ]
        if not matched:
            raise NotFoundException(message=f"GPU {gpu_id} is not allocated")
        selected.update({row.id: row for row in matched})
    for row in existing.values():
        if row.worker_id in request.worker_ids:
            selected[row.id] = row
        elif not by_selector and row.principal_id == request.organization_id:
            selected[row.id] = row
    if request.organization_id is not None:
        selected = {
            k: v
            for k, v in selected.items()
            if v.principal_id == request.organization_id
        }
    # With whole_card, a card goes back whole: every die of a selected card.
    for row in list(selected.values()) if request.whole_card else []:
        for sibling in existing.values():
            if (
                sibling.worker_id == row.worker_id
                and sibling.gpu_type == row.gpu_type
                and sibling.device_index == row.device_index
            ):
                selected[sibling.id] = sibling
    return workers, selected


async def reclaim(
    session: AsyncSession,
    request: GPUAllocationReclaim,
) -> GPUAllocationResult:
    """Return cards to their cluster owner."""
    try:
        workers, selected = await _reclaim_selection(session, request)
        instances = await _instances_on(
            session, {w.cluster_id for w in workers.values()}
        )
        conflicts: List[GPUAllocationConflict] = []
        doomed: Dict[int, ModelInstance] = {}
        for (worker_id, _, _), rows in _group_cards(selected.values()).items():
            worker = workers[worker_id]
            indexes = {
                i for i in (_current_index(worker, r) for r in rows) if i is not None
            }
            holders = [
                mi
                for mi in _holders(instances, worker_id, indexes)
                if mi.owner_principal_id == rows[0].principal_id
            ]
            if holders and not request.force:
                conflicts.append(
                    GPUAllocationConflict(
                        gpu_id=_row_label(worker, rows[0]),
                        code=GPUAllocationConflictCode.IN_USE,
                        reason="in use by model instances; use force to delete them",
                        organization_id=rows[0].principal_id,
                        model_instance_ids=sorted(mi.id for mi in holders),
                    )
                )
            doomed.update({mi.id: mi for mi in holders})
        _raise_conflicts(conflicts, "reclaim")

        removed = list(selected.values())
        for row in removed:
            await session.delete(row)
            GPUAllocation._publish_event_after_commit(session, EventType.DELETED, row)
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    result = GPUAllocationResult(reclaimed=len(removed))
    result.deleted_model_instance_ids = await _delete_instances(
        session, list(doomed.values())
    )
    return result


def _group_cards(
    rows: Iterable[GPUAllocation],
) -> Dict[Tuple[int, str, Optional[int]], List[GPUAllocation]]:
    grouped: Dict[Tuple[int, str, Optional[int]], List[GPUAllocation]] = defaultdict(
        list
    )
    for row in rows:
        grouped[(row.worker_id, row.gpu_type, row.device_index)].append(row)
    return grouped


def _current_index(worker: Worker, row: GPUAllocation) -> Optional[int]:
    """The row's device index as the worker reports it now, else as last seen."""
    for gpu in _worker_devices(worker):
        if (gpu.type or "") == row.gpu_type and device_key(gpu) == row.device_key:
            return gpu.index
    return row.gpu_index


def _row_label(worker: Worker, row: GPUAllocation) -> str:
    index = _current_index(worker, row)
    return f"{worker.name}:{row.gpu_type}:{index if index is not None else '?'}"


async def _allocations_of_workers(
    session: AsyncSession, worker_ids: Iterable[int]
) -> Dict[Tuple[int, str, str], GPUAllocation]:
    ids = set(worker_ids)
    if not ids:
        return {}
    rows = (
        await session.exec(
            select(GPUAllocation).where(GPUAllocation.worker_id.in_(ids))
        )
    ).all()
    return {(r.worker_id, r.gpu_type, r.device_key): r for r in rows}


async def to_public(
    session: AsyncSession, rows: List[GPUAllocation]
) -> List[GPUAllocationPublic]:
    workers = {
        w.id: w
        for w in await Worker.all_by_ids(session, sorted({r.worker_id for r in rows}))
    }
    principals = {
        p.id: p
        for p in await Principal.all_by_ids(
            session, sorted({r.principal_id for r in rows})
        )
    }
    out = []
    for row in rows:
        worker = workers.get(row.worker_id)
        index = _current_index(worker, row) if worker else row.gpu_index
        reported = worker is not None and any(
            (gpu.type or "") == row.gpu_type and device_key(gpu) == row.device_key
            for gpu in _worker_devices(worker)
        )
        principal = principals.get(row.principal_id)
        out.append(
            GPUAllocationPublic(
                **row.model_dump(exclude={"gpu_index", "deleted_at"}),
                gpu_index=index,
                worker_name=worker.name if worker else None,
                principal_name=principal.name if principal else None,
                principal_display_name=principal.display_name if principal else None,
                gpu_id=(
                    f"{worker.name}:{row.gpu_type}:{index}"
                    if worker is not None and reported
                    else None
                ),
                orphaned=not reported,
            )
        )
    return out


async def summary(
    session: AsyncSession,
    cluster_id: Optional[int] = None,
    organization_id: Optional[int] = None,
) -> List[GPUAllocationSummaryItem]:
    """Per (Organization, cluster) allocation and usage figures."""
    stmt = select(GPUAllocation)
    if cluster_id is not None:
        stmt = stmt.where(GPUAllocation.cluster_id == cluster_id)
    if organization_id is not None:
        stmt = stmt.where(GPUAllocation.principal_id == organization_id)
    rows = list((await session.exec(stmt)).all())
    if not rows:
        return []
    workers = {
        w.id: w
        for w in await Worker.all_by_ids(session, sorted({r.worker_id for r in rows}))
    }
    principals = {
        p.id: p
        for p in await Principal.all_by_ids(
            session, sorted({r.principal_id for r in rows})
        )
    }
    instances = await _instances_on(session, {r.cluster_id for r in rows})

    items: Dict[Tuple[int, int], GPUAllocationSummaryItem] = {}
    utilization: Dict[Tuple[int, int], List[float]] = defaultdict(list)
    for (worker_id, _, _), card_rows in _group_cards(rows).items():
        head = card_rows[0]
        key = (head.principal_id, head.cluster_id)
        principal = principals.get(head.principal_id)
        item = items.setdefault(
            key,
            GPUAllocationSummaryItem(
                organization_id=head.principal_id,
                organization_name=principal.name if principal else None,
                organization_display_name=(
                    principal.display_name if principal else None
                ),
                cluster_id=head.cluster_id,
            ),
        )
        item.allocated_cards += 1
        worker = workers.get(worker_id)
        by_key = {
            ((g.type or ""), device_key(g)): g
            for g in (_worker_devices(worker) if worker else [])
        }
        held = _holders(
            [mi for mi in instances if mi.owner_principal_id == head.principal_id],
            worker_id,
            {
                g.index
                for g in (by_key.get((r.gpu_type, r.device_key)) for r in card_rows)
                if g is not None and g.index is not None
            },
        )
        for row in card_rows:
            item.allocated_devices += 1
            gpu = by_key.get((row.gpu_type, row.device_key))
            if gpu is None:
                item.orphaned_devices += 1
                continue
            if gpu.memory:
                item.memory_total += gpu.memory.total or 0
                item.memory_used += gpu.memory.used or 0
            if gpu.core and gpu.core.utilization_rate is not None:
                utilization[key].append(gpu.core.utilization_rate)
            if any(
                gpu.index in (mi.gpu_indexes or [])
                or any(
                    sub.worker_id == worker_id and gpu.index in (sub.gpu_indexes or [])
                    for sub in (
                        mi.distributed_servers.subordinate_workers
                        if mi.distributed_servers
                        else None
                    )
                    or []
                )
                for mi in held
            ):
                item.in_use_devices += 1
    for (principal_id, cid), item in items.items():
        item.model_instances = sum(
            1
            for mi in instances
            if mi.owner_principal_id == principal_id and mi.cluster_id == cid
        )
        rates = utilization.get((principal_id, cid))
        if rates:
            item.core_utilization_avg = sum(rates) / len(rates)
    return sorted(items.values(), key=lambda i: (i.cluster_id, i.organization_id))


async def sync_worker_allocations(session: AsyncSession, worker: Worker) -> int:
    """Re-map the worker's allocations to the logical indexes it reports now.

    Returns how many rows changed. A device no longer reported keeps its row
    with ``gpu_index`` NULL (orphaned) until it reappears or is reclaimed.
    """
    rows = (
        await session.exec(
            select(GPUAllocation).where(GPUAllocation.worker_id == worker.id)
        )
    ).all()
    if not rows:
        return 0
    by_key = {((g.type or ""), device_key(g)): g for g in _worker_devices(worker)}
    changed = 0
    for row in rows:
        gpu = by_key.get((row.gpu_type, row.device_key))
        index = gpu.index if gpu is not None else None
        if row.gpu_index != index or row.cluster_id != worker.cluster_id:
            row.gpu_index = index
            row.cluster_id = worker.cluster_id
            session.add(row)
            changed += 1
    if changed:
        await session.commit()
    return changed


class GPUAllocationController:
    """Keeps ``gpu_allocations.gpu_index`` in step with worker reports."""

    async def start(self):
        async for event in Worker.subscribe(source="gpu_allocation_controller"):
            if event.type not in (EventType.CREATED, EventType.UPDATED):
                continue
            worker = event.data
            if not isinstance(worker, Worker):
                continue
            try:
                async with async_session() as session:
                    changed = await sync_worker_allocations(session, worker)
                if changed:
                    logger.info(
                        "Re-synced %d GPU allocation(s) of worker %s",
                        changed,
                        worker.name,
                    )
            except Exception as e:
                logger.error(
                    f"Failed to sync GPU allocations of worker {worker.name}: {e}"
                )
