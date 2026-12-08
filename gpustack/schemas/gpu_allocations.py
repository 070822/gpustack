"""GPU allocations: individual accelerator cards granted to an Organization.

A cluster has exactly one owning principal. A GPU allocation carves single
cards of that cluster's workers out for another Organization, so several
Organizations can deploy onto the same node while each only ever gets the
cards granted to it. See :mod:`gpustack.policies.gpu_allocation` for the
placement rule.

One row exists per *logical* device the worker reports. By default devices
that share a physical card (the two dies of an Ascend 910C) are granted and
reclaimed together; a request can opt out to split a card between
Organizations, since each die runs models on its own.

A device is identified by ``device_key`` (its UUID, or the card/chip address
when the runtime reports no UUID) rather than by its logical index, which a
driver may renumber across reboots. ``gpu_index`` mirrors the current logical
index so list queries can join against ``gpu_devices_view``; it is maintained
whenever the worker reports its devices.
"""

from datetime import datetime
from typing import ClassVar, List, Optional

from pydantic import BaseModel, Field as PydanticField, model_validator
from sqlmodel import (
    Column,
    Field,
    ForeignKey,
    Integer,
    SQLModel,
    String,
    UniqueConstraint,
)

from gpustack.mixins import BaseModelMixin
from gpustack.schemas.common import ListParams, PaginatedList


class GPUAllocation(BaseModelMixin, SQLModel, table=True):
    __tablename__ = 'gpu_allocations'
    __table_args__ = (
        UniqueConstraint(
            'worker_id',
            'gpu_type',
            'device_key',
            name='uix_gpu_allocations_worker_device',
        ),
    )

    id: Optional[int] = Field(default=None, primary_key=True)
    cluster_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("clusters.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    worker_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("workers.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    principal_id: int = Field(
        sa_column=Column(
            Integer,
            ForeignKey("principals.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    gpu_type: str = Field(sa_column=Column(String(64), nullable=False))
    device_key: str = Field(sa_column=Column(String(255), nullable=False))
    uuid: Optional[str] = Field(
        default=None, sa_column=Column(String(255), nullable=True)
    )
    device_index: Optional[int] = Field(default=None)
    device_chip_index: Optional[int] = Field(default=None)
    # Current logical index on the worker; NULL while the device is missing
    # from the worker's report (an orphaned allocation).
    gpu_index: Optional[int] = Field(default=None)
    gpu_name: Optional[str] = Field(
        default=None, sa_column=Column(String(255), nullable=True)
    )
    granted_by: Optional[int] = Field(
        default=None,
        sa_column=Column(
            Integer,
            ForeignKey("principals.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )


class GPUAllocationListParams(ListParams):
    sortable_fields: ClassVar[List[str]] = [
        "cluster_id",
        "worker_id",
        "principal_id",
        "gpu_index",
        "created_at",
        "updated_at",
    ]


class GPUAllocationPublic(SQLModel):
    id: int
    cluster_id: int
    worker_id: int
    worker_name: Optional[str] = None
    principal_id: int
    principal_name: Optional[str] = None
    principal_display_name: Optional[str] = None
    gpu_type: str
    device_key: str
    uuid: Optional[str] = None
    device_index: Optional[int] = None
    device_chip_index: Optional[int] = None
    gpu_index: Optional[int] = None
    gpu_name: Optional[str] = None
    # The view id ("<worker>:<type>:<index>") the device is listed under in
    # /gpu-devices and selected by in gpu_selector.gpu_ids; None if orphaned.
    gpu_id: Optional[str] = None
    orphaned: bool = False
    granted_by: Optional[int] = None
    created_at: datetime
    updated_at: datetime


GPUAllocationsPublic = PaginatedList[GPUAllocationPublic]


class GPUAllocationTarget(BaseModel):
    """Which cards a request is about.

    ``gpu_ids`` name devices as ``/gpu-devices`` lists them
    (``<worker_name>:<type>:<index>``). ``worker_ids`` select every device a
    worker currently reports.

    ``whole_card`` (the default) allocates devices that share a physical card
    together, so naming one die of an Ascend 910C selects both. Turn it off to
    allocate single dies: each die runs models on its own, so one card can
    then be split between two Organizations.
    ``cluster_id`` disambiguates worker names shared by several clusters
    and, when given, requires every named worker to belong to it.
    """

    cluster_id: Optional[int] = None
    gpu_ids: List[str] = PydanticField(default_factory=list)
    worker_ids: List[int] = PydanticField(default_factory=list)
    whole_card: bool = True

    @model_validator(mode="after")
    def _require_target(self):
        if not self.gpu_ids and not self.worker_ids:
            raise ValueError("Specify gpu_ids or worker_ids")
        return self


class GPUAllocationAssign(GPUAllocationTarget):
    organization_id: int
    # Delete model instances of other owners still running on a card being
    # granted, instead of refusing.
    force: bool = False


class GPUAllocationAssignBatch(BaseModel):
    items: List[GPUAllocationAssign] = PydanticField(min_length=1)
    force: bool = False


class GPUAllocationReclaim(BaseModel):
    """Return cards to their cluster owner.

    Any combination of selectors may be given; their union is reclaimed.
    ``organization_id`` alone reclaims everything granted to that
    Organization. ``force`` deletes the model instances still holding a
    reclaimed card instead of refusing.
    ``whole_card`` (the default) returns every die of a selected card; turn it
    off to reclaim single dies.
    """

    cluster_id: Optional[int] = None
    gpu_ids: List[str] = PydanticField(default_factory=list)
    worker_ids: List[int] = PydanticField(default_factory=list)
    organization_id: Optional[int] = None
    force: bool = False
    whole_card: bool = True

    @model_validator(mode="after")
    def _require_target(self):
        if not self.gpu_ids and not self.worker_ids and self.organization_id is None:
            raise ValueError("Specify gpu_ids, worker_ids or organization_id")
        return self


class GPUAllocationConflictCode:
    """Stable identifiers clients translate; ``reason`` is the English text."""

    ALLOCATED_TO_OTHER_ORG = "allocated_to_other_org"
    IN_USE_BY_OTHER_OWNER = "in_use_by_other_owner"
    IN_USE = "in_use"


class GPUAllocationConflict(BaseModel):
    gpu_id: str
    code: str
    reason: str
    organization_id: Optional[int] = None
    model_instance_ids: List[int] = PydanticField(default_factory=list)


NOTICE_NPU_NOT_POWER_OF_TWO = "npu_not_power_of_two"


class GPUAllocationNotice(BaseModel):
    """A structured warning, so clients can render it in their own language."""

    code: str
    organization_id: Optional[int] = None
    worker_name: Optional[str] = None
    devices: Optional[int] = None


class GPUAllocationResult(BaseModel):
    allocated: int = 0
    reclaimed: int = 0
    unchanged: int = 0
    deleted_model_instance_ids: List[int] = PydanticField(default_factory=list)
    # English text of ``notices``, one line each.
    warnings: List[str] = PydanticField(default_factory=list)
    notices: List[GPUAllocationNotice] = PydanticField(default_factory=list)


class GPUAllocationSummaryItem(BaseModel):
    organization_id: int
    organization_name: Optional[str] = None
    organization_display_name: Optional[str] = None
    cluster_id: int
    # Counts are physical cards; a multi-die card counts once.
    allocated_cards: int = 0
    allocated_devices: int = 0
    orphaned_devices: int = 0
    in_use_devices: int = 0
    model_instances: int = 0
    memory_total: int = 0
    memory_used: int = 0
    core_utilization_avg: Optional[float] = None


class GPUAllocationSummary(BaseModel):
    items: List[GPUAllocationSummaryItem] = PydanticField(default_factory=list)
