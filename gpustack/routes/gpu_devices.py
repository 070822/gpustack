from typing import Dict

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from gpustack.api.streaming import tenant_streaming
from gpustack.api.gpu_allocation_visibility import (
    LiveAllocationView,
    allocation_stream_filter,
    allocation_view_applies,
    gpu_device_list_conditions,
    load_allocation_view,
)
from gpustack.api.tenant import assert_resource_visible
from gpustack.server.bus import Event, EventType
from gpustack.server.db import async_session
from gpustack.server.deps import SessionDep, TenantContextDep
from gpustack.server.worker_allocated_cache import (
    get_worker_vram_allocated,
    vram_allocated_for_index,
)
from gpustack.schemas.gpu_devices import (
    GPUDevice,
    GPUDeviceListParams,
    GPUDevicesPublic,
    GPUDevicePublic,
)

router = APIRouter()


async def _lookup_vram_allocated(worker_id: int) -> Dict[int, int]:
    """Cache-backed {gpu_index: vram} lookup for a worker (see
    server.worker_allocated_cache)."""
    return await get_worker_vram_allocated(worker_id)


def to_gpu_device_public(device: GPUDevice, vram: Dict[int, int]) -> GPUDevicePublic:
    """Override memory.allocated with the value aggregated server-side from
    current ModelInstance assignments, mirroring /v2/workers — the
    persisted view row carries only the worker-reported value, which is
    deprecated and no longer populated."""
    data = device.model_dump()
    memory = data.get('memory')
    if memory is not None:
        memory['allocated'] = vram_allocated_for_index(vram, data.get('index'))
    return GPUDevicePublic.model_validate(data)


async def _inject_allocated_into_event(event: Event):
    """Mutate a GPUDevice watch event so it carries the same
    server-computed allocated as the REST response."""
    # DELETED events arrive with data={"id": N} (ID-only) — nothing to mutate.
    if event.type == EventType.DELETED:
        return
    device = event.data
    if not isinstance(device, GPUDevicePublic) or device.memory is None:
        return
    vram = await _lookup_vram_allocated(device.worker_id)
    device.memory.allocated = vram_allocated_for_index(vram, device.index)


@router.get("", response_model=GPUDevicesPublic)
async def get_gpus(
    ctx: TenantContextDep,
    params: GPUDeviceListParams = Depends(),
    search: str = None,
    cluster_id: int = None,
):
    fuzzy_fields = {}
    if search:
        fuzzy_fields = {"name": search}
    fields = {}
    if cluster_id:
        fields["cluster_id"] = cluster_id

    view = None
    if allocation_view_applies(ctx):
        async with async_session() as session:
            view = await load_allocation_view(session, ctx)
    extra_conditions = gpu_device_list_conditions(ctx, view)

    if params.watch:
        visibility_filter = None
        if allocation_view_applies(ctx):
            visibility_filter = allocation_stream_filter(
                ctx,
                GPUDevice,
                LiveAllocationView(ctx),
                lambda v, device: v.gpu_device_visible(device),
            )
        return StreamingResponse(
            tenant_streaming(
                GPUDevice,
                ctx,
                visibility_filter=visibility_filter,
                fuzzy_fields=fuzzy_fields,
                fields=fields,
                event_transform=_inject_allocated_into_event,
            ),
            media_type="text/event-stream",
        )

    async with async_session() as session:
        paginated = await GPUDevice.paginated_by_query(
            session=session,
            fuzzy_fields=fuzzy_fields,
            page=params.page,
            per_page=params.perPage,
            fields=fields,
            extra_conditions=extra_conditions,
            order_by=params.order_by,
        )
        if view is not None:
            # The SQL match is by logical index; confirm each row by device
            # identity so a card renumbered since its allocation was synced
            # can never surface as the Org's.
            paginated.items = [
                device for device in paginated.items if view.gpu_device_visible(device)
            ]
        vram_by_worker = {
            worker_id: await _lookup_vram_allocated(worker_id)
            for worker_id in {device.worker_id for device in paginated.items}
        }
        items = [
            to_gpu_device_public(device, vram_by_worker[device.worker_id])
            for device in paginated.items
        ]
        return GPUDevicesPublic(items=items, pagination=paginated.pagination)


@router.get("/{id}", response_model=GPUDevicePublic)
async def get_gpu(session: SessionDep, ctx: TenantContextDep, id: str):
    model = await GPUDevice.one_by_id(session, id)
    view = await load_allocation_view(session, ctx)
    if view is None or model is None or not view.gpu_device_visible(model):
        assert_resource_visible(ctx, model, not_found_message="GPU device not found")
    return to_gpu_device_public(model, await _lookup_vram_allocated(model.worker_id))
