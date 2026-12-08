"""Workers with hand-built GPU devices, for allocation tests."""

from typing import List, Optional

from gpustack.schemas.workers import GPUDeviceStatus, Worker, WorkerStatus


def gpu(
    index: int,
    *,
    type: str = "cuda",
    uuid: Optional[str] = "auto",
    device_index: Optional[int] = None,
    chip: Optional[int] = None,
) -> GPUDeviceStatus:
    return GPUDeviceStatus(
        index=index,
        name="dev",
        vendor="NVIDIA" if type == "cuda" else "Huawei",
        type=type,
        uuid=f"uuid-{index}" if uuid == "auto" else uuid,
        device_index=index if device_index is None else device_index,
        device_chip_index=chip,
    )


def worker(devices: List[GPUDeviceStatus], id: int = 1) -> Worker:
    return Worker(
        id=id,
        name=f"node-{id}",
        hostname="h",
        ip="10.0.0.1",
        labels={},
        cluster_id=1,
        status=WorkerStatus(gpu_devices=devices),
    )


def stub_unpartitioned_clusters(monkeypatch) -> None:
    """Treat every cluster as having no GPU allocations, without a database.

    For tests of scheduling and model routes that run on mocked sessions and
    are not about per-card tenancy: the placement rule then allows every card,
    which is how a cluster without allocations behaves. Partitioned clusters
    are covered by the gpu_allocation tests.
    """
    from gpustack.policies import gpu_allocation
    from gpustack.policies.worker_filters.gpu_allocation_filter import (
        GPUAllocationFilter,
    )

    async def _scope(session, cluster_id, principal_id, cluster_owner_id=None):
        return gpu_allocation.GPUScope(
            principal_id=principal_id, cluster_owner_id=cluster_owner_id
        )

    async def _filter_scope(self):
        return gpu_allocation.GPUScope(principal_id=None, cluster_owner_id=None)

    async def _no_allocation(*args, **kwargs):
        return False

    monkeypatch.setattr(gpu_allocation, "load_gpu_scope", _scope)
    monkeypatch.setattr(GPUAllocationFilter, "_get_scope", _filter_scope)
    for module in ("gpustack.routes.models", "gpustack.routes.model_instances"):
        monkeypatch.setattr(f"{module}.load_gpu_scope", _scope)
    monkeypatch.setattr(
        "gpustack.routes.models.principal_has_allocation", _no_allocation
    )
