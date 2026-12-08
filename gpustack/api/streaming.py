"""Tenant-aware entry point for resource watch streams."""

from inspect import isawaitable
from typing import Any, AsyncGenerator, Awaitable, Callable, List, Optional, Union

from gpustack.api import tenant
from gpustack.api.tenant import (
    TenantContext,
    cluster_scoped_system,
    tenant_stream_filter,
)
from gpustack.server.bus import Event

StreamFilter = Callable[[Any], Union[bool, Awaitable[bool]]]


def _combine_filters(visibility: StreamFilter, business: StreamFilter) -> StreamFilter:
    async def after_visibility(result: Awaitable[bool], data: Any) -> bool:
        if not await result:
            return False
        matched = business(data)
        return await matched if isawaitable(matched) else matched

    def matches(data: Any) -> Union[bool, Awaitable[bool]]:
        visible = visibility(data)
        if isawaitable(visible):
            return after_visibility(visible, data)
        return business(data) if visible else False

    return matches


def _with_live_cluster_guests(
    ctx: TenantContext, visibility: StreamFilter
) -> StreamFilter:
    """Let a cluster service account's stream follow new GPU allocations.

    ``visibility`` reads ``ctx.scoped_cluster_guest_ids``, loaded when the
    stream opened. A row on the cluster it rejects may belong to an
    organization granted cards since then, so the holders are read again and
    the row checked once more. Such rows are rare: another organization's
    rows reach this cluster only through a grant. The set only grows during a
    stream, so an organization whose cards were reclaimed still has its
    removals delivered to the workers stopping its workloads.
    """

    async def check_again(data: Any) -> bool:
        holders = await tenant.load_gpu_allocation_holders(ctx.scoped_cluster_id)
        if holders <= ctx.scoped_cluster_guest_ids:
            return False
        ctx.scoped_cluster_guest_ids |= holders
        visible = visibility(data)
        return await visible if isawaitable(visible) else visible

    def on_cluster(data: Any) -> bool:
        return getattr(data, "cluster_id", None) == ctx.scoped_cluster_id

    async def after_visibility(result: Awaitable[bool], data: Any) -> bool:
        if await result:
            return True
        return on_cluster(data) and await check_again(data)

    def matches(data: Any) -> Union[bool, Awaitable[bool]]:
        visible = visibility(data)
        if isawaitable(visible):
            return after_visibility(visible, data)
        if visible:
            return True
        return check_again(data) if on_cluster(data) else False

    return matches


def tenant_streaming(
    model: Any,
    ctx: TenantContext,
    *,
    visibility_filter: Optional[StreamFilter] = None,
    fields: Optional[dict] = None,
    fuzzy_fields: Optional[dict] = None,
    filter_func: Optional[StreamFilter] = None,
    options: Optional[List] = None,
    event_transform: Optional[Callable[[Event], Awaitable[None]]] = None,
    send_delete_for_previously_delivered: bool = False,
) -> AsyncGenerator[str, None]:
    """Stream resource events within an explicit tenant context.

    Args:
        model: Resource model providing the underlying event stream.
        ctx: Resolved caller context; required even for custom visibility.
        visibility_filter: Custom authorization for shared or parent-owned
            resources. Defaults to owner/cluster scoping for owner-bearing models.
        fields: Exact-match business filters.
        fuzzy_fields: Fuzzy-match business filters.
        filter_func: Additional business predicate, ANDed with authorization.
        options: Relationship loading options for the initial replay.
        event_transform: Public event enrichment after authorization.
        send_delete_for_previously_delivered: Allow ID-only removals for rows
            previously visible to this subscriber. Requires stable ownership.

    Returns:
        Serialized events filtered before public projection, for both replay
        and subsequent bus events. Async predicates can consult parent resources.
    """
    if ctx is None:
        raise ValueError("Tenant watch streams require a tenant context")
    if visibility_filter is None:
        if not hasattr(model, "owner_principal_id"):
            raise ValueError(f"{model.__name__} requires an explicit visibility filter")
        visibility_filter = tenant_stream_filter(ctx, model)
    if cluster_scoped_system(ctx):
        visibility_filter = _with_live_cluster_guests(ctx, visibility_filter)
    if filter_func is not None:
        visibility_filter = _combine_filters(visibility_filter, filter_func)
    return model.streaming(
        fields=fields,
        fuzzy_fields=fuzzy_fields,
        filter_func=visibility_filter,
        options=options,
        event_transform=event_transform,
        send_delete_for_previously_delivered=send_delete_for_previously_delivered,
    )
