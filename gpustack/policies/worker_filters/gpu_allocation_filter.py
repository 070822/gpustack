import logging
from typing import List, Optional, Tuple

from gpustack.policies.base import WorkerFilter
from gpustack.policies.gpu_allocation import GPUScope, load_model_gpu_scope
from gpustack.schemas.workers import Worker
from gpustack.utils.gpu import parse_gpu_id

logger = logging.getLogger(__name__)

NO_ALLOCATED_GPUS_MESSAGE = (
    "No GPUs on this cluster are available to the model's organization: "
    "every card is allocated to another organization or none is allocated to it."
)


class GPUAllocationFilter(WorkerFilter):
    """Restrict placement to the cards the model's organization may use.

    Drops workers on which the organization has no usable card and hands the
    rest on as copies that report only the usable cards (see
    :meth:`GPUScope.trim`). Must run after the cluster filter: the scope is
    the allocation picture of the model's own cluster.

    A manual ``gpu_selector.gpu_ids`` naming a card outside the scope cannot
    be satisfied at all, so it empties the candidate list with a message
    naming the cards rather than failing later with a resource-fit message.
    """

    def __init__(self, model, session=None, scope: Optional[GPUScope] = None):
        self._model = model
        self._session = session
        self._scope = scope

    async def _get_scope(self) -> GPUScope:
        if self._scope is not None:
            return self._scope
        if self._session is not None:
            self._scope = await load_model_gpu_scope(self._session, self._model)
            return self._scope
        from gpustack.server.db import async_session

        async with async_session() as session:
            self._scope = await load_model_gpu_scope(session, self._model)
        return self._scope

    async def filter(self, workers: List[Worker]) -> Tuple[List[Worker], List[str]]:
        if not hasattr(self._model, "cluster_id"):
            return workers, []
        scope = await self._get_scope()
        if not scope.restricted:
            return workers, []

        denied = self._denied_manual_gpu_ids(scope, workers)
        if denied:
            return [], [
                "The selected GPUs are not allocated to the model's organization: "
                f"{', '.join(denied)}."
            ]

        candidates = [scope.trim(w) for w in workers if scope.has_devices_on(w)]
        if not candidates:
            return [], [NO_ALLOCATED_GPUS_MESSAGE]
        total = scope.count_allowed(candidates)
        return candidates, [
            f"Matched {len(candidates)} "
            f"{'worker' if len(candidates) == 1 else 'workers'} holding "
            f"{total} {'GPU' if total == 1 else 'GPUs'} available to the "
            "model's organization."
        ]

    def _denied_manual_gpu_ids(
        self, scope: GPUScope, workers: List[Worker]
    ) -> List[str]:
        selector = getattr(self._model, "gpu_selector", None)
        gpu_ids = getattr(selector, "gpu_ids", None) or []
        if not gpu_ids:
            return []
        by_name = {w.name: w for w in workers}
        denied = []
        for gpu_id in gpu_ids:
            ok, parsed = parse_gpu_id(gpu_id)
            if not ok:
                continue
            worker = by_name.get(parsed["worker_name"])
            if worker is None:
                # Not on this cluster: the GPU matching filter reports it.
                continue
            if scope.disallowed_indexes(
                worker, parsed["device"], [int(parsed["gpu_index"])]
            ):
                denied.append(gpu_id)
        return denied
