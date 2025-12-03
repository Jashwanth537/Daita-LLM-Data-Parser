from __future__ import annotations

from datetime import datetime, date
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, ConfigDict


class ProductionStatus(str, Enum):
    draft = "draft"
    pending = "pending"
    in_production = "in_production"
    completed = "completed"
    cancelled = "cancelled"


class Variant(BaseModel):
    """Optional variant information (e.g., color/size split of a line item)."""

    color: Optional[str] = None
    size: Optional[str] = None
    quantity: Optional[int] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(extra="allow")


class ProductionItem(BaseModel):
    """
    Core production line item.
    Designed to be extensible via `metadata` and `milestones` dictionaries.
    """

    id: Optional[str] = Field(default=None, description="Identifier (DB or app-level)")

    # Core identifiers and descriptors
    order_number: Optional[str] = Field(default=None, description="Customer or internal order number")
    style: Optional[str] = Field(default=None, description="Style code/name")
    fabric: Optional[str] = Field(default=None, description="Primary fabric or material")
    color: Optional[str] = Field(default=None, description="Primary color")
    quantity: Optional[int] = Field(default=None, description="Total quantity for this line item")

    # Lifecycle/status
    status: Optional[ProductionStatus] = Field(default=None, description="Lifecycle status")

    # Key milestone dates or checkpoints; keys are flexible per sheet
    # Values can be parsed from ISO date strings; unknowns may be null
    dates: Dict[str, Optional[date]] = Field(default_factory=dict, description="Milestones by name")

    # Extensibility buckets
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Unstructured attributes")
    variants: List[Variant] = Field(default_factory=list, description="Optional color/size variants")

    # Audit fields
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    model_config = ConfigDict(extra="allow", populate_by_name=True)


class ProductionItemsResponse(BaseModel):
    items: List[ProductionItem]
    total: int
    skip: int
    limit: int

    model_config = ConfigDict(extra="ignore")


