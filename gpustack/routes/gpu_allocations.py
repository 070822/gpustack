"""GPU allocations: grant single cards of a cluster to Organizations.

Platform-admin only (mounted with the admin routers). Organizations see the
outcome through ``/workers``, ``/gpu-devices`` and ``/clusters``, and deploy
onto it like onto their own clusters.
"""

from typing import Optional

from fastapi import APIRouter, Depends

from gpustack.schemas.gpu_allocations import (
    GPUAllocation,
    GPUAllocationAssign,
    GPUAllocationAssignBatch,
    GPUAllocationListParams,
    GPUAllocationReclaim,
    GPUAllocationResult,
    GPUAllocationsPublic,
    GPUAllocationSummary,
)
from gpustack.server import gpu_allocations as service
from gpustack.server.deps import CurrentUserDep, SessionDep

router = APIRouter()


@router.get("", response_model=GPUAllocationsPublic)
async def list_gpu_allocations(
    session: SessionDep,
    params: GPUAllocationListParams = Depends(),
    cluster_id: Optional[int] = None,
    worker_id: Optional[int] = None,
    organization_id: Optional[int] = None,
):
    fields = {}
    if cluster_id is not None:
        fields["cluster_id"] = cluster_id
    if worker_id is not None:
        fields["worker_id"] = worker_id
    if organization_id is not None:
        fields["principal_id"] = organization_id
    paginated = await GPUAllocation.paginated_by_query(
        session=session,
        fields=fields,
        page=params.page,
        per_page=params.perPage,
        order_by=params.order_by or [("worker_id", "asc"), ("gpu_index", "asc")],
    )
    return GPUAllocationsPublic(
        items=await service.to_public(session, list(paginated.items)),
        pagination=paginated.pagination,
    )


@router.get("/summary", response_model=GPUAllocationSummary)
async def gpu_allocation_summary(
    session: SessionDep,
    cluster_id: Optional[int] = None,
    organization_id: Optional[int] = None,
):
    return GPUAllocationSummary(
        items=await service.summary(session, cluster_id, organization_id)
    )


@router.post("/assign", response_model=GPUAllocationResult)
async def assign_gpus(
    session: SessionDep, user: CurrentUserDep, body: GPUAllocationAssign
):
    return await service.assign(session, body, granted_by=user.id)


@router.post("/assign-batch", response_model=GPUAllocationResult)
async def assign_gpus_batch(
    session: SessionDep, user: CurrentUserDep, body: GPUAllocationAssignBatch
):
    return await service.assign_batch(
        session, body.items, granted_by=user.id, force=body.force
    )


@router.post("/reclaim", response_model=GPUAllocationResult)
async def reclaim_gpus(session: SessionDep, body: GPUAllocationReclaim):
    return await service.reclaim(session, body)
