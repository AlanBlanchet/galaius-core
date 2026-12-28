"""Provider-independent operator administration, subscription, and usage contracts."""

from datetime import datetime
from typing import Literal, Self
from uuid import UUID

from pydantic import Field, model_validator

from galaius_core.failure import Caused
from galaius_core.wire import WireModel, WireRequest
from galaius_core.billing.tokens import TokenCounts
from galaius_core.identity.permissions import Permission


class SubscriptionLimit(WireModel):
    name: str = Field(min_length=1, max_length=80, pattern=r"^[a-z][a-z0-9_]*$")
    value: int = Field(ge=1)


class SubscriptionPlanRef(WireModel):
    id: UUID
    revision: UUID


class SubscriptionPlanDefinition(WireModel):
    id: UUID
    revision: UUID
    parent_revision: UUID | None = None
    name: str = Field(min_length=1, max_length=120)
    entitlements: tuple[str, ...] = Field(default=(), max_length=64)
    limits: tuple[SubscriptionLimit, ...] = Field(default=(), max_length=64)
    granted_group_id: UUID | None = None
    """The permission group an ACTIVE assignment of this plan grants (source="subscription") to
    the assigned workspace, and removes when the assignment leaves `active` — `None` means this
    plan carries no permission grant (only its token/output limits apply)."""
    price_usd_monthly: float | None = Field(default=None, ge=0)
    created_at: datetime

    @model_validator(mode="after")
    def unique_configuration(self) -> Self:
        if any(not value or len(value) > 80 for value in self.entitlements):
            raise ValueError("entitlements must be bounded non-empty names")
        if len(set(self.entitlements)) != len(self.entitlements):
            raise ValueError("entitlements must be unique")
        if len({value.name for value in self.limits}) != len(self.limits):
            raise ValueError("subscription limits must be unique")
        return self

    def limit(self, name: str) -> int | None:
        value = next((item for item in self.limits if item.name == name), None)
        return None if value is None else value.value


class WorkspaceSubscription(WireModel):
    workspace_id: UUID
    plan: SubscriptionPlanRef | None = None
    status: Literal["unconfigured", "active", "suspended", "cancelled"]
    assigned_at: datetime | None = None
    updated_at: datetime

    @model_validator(mode="after")
    def coherent_assignment(self) -> Self:
        configured = self.status != "unconfigured"
        if any(present != configured for present in (self.plan is not None, self.assigned_at is not None)):
            raise ValueError("subscription assignment requires both plan and time exactly when configured")
        return self


class WorkspaceSubscriptionUpdate(WireRequest):
    plan: SubscriptionPlanRef
    status: Literal["active", "suspended", "cancelled"]


class UsageSourceRef(WireModel):
    kind: Literal["conversation", "workflow"]
    id: UUID
    provider_response_id: str | None = Field(default=None, min_length=1, max_length=256)


class UsageRecord(WireModel):
    id: UUID
    workspace_id: UUID
    source: UsageSourceRef
    provenance: Literal["measured", "estimated", "unknown"]
    #: What the call used (None: unknown); its total is `usage.counted`.
    usage: TokenCounts | None = None
    recorded_at: datetime

    @classmethod
    def measured(cls, usage: TokenCounts, **identity) -> Self:
        """A provider-reported usage as a measured record."""
        return cls(provenance="measured", usage=usage, **identity)

    @model_validator(mode="after")
    def coherent_usage(self) -> Self:
        if self.provenance == "unknown":
            if self.usage is not None:
                raise ValueError("unknown usage cannot carry synthetic zeroes or estimates")
            return self
        if self.usage is None or self.usage.input is None or self.usage.output is None:
            raise ValueError("measured and estimated usage require complete token quantities")
        if self.provenance == "measured" and self.source.provider_response_id is None:
            raise ValueError("provider-reported usage requires a provider response id")
        return self


class UsageTotals(WireModel):
    """What a period's calls of one provenance used, added up with `+`."""

    usage: TokenCounts
    calls: int = Field(ge=0)


class UsageProvenanceSummary(WireModel):
    measured: UsageTotals
    estimated: UsageTotals
    unknown_calls: int = Field(ge=0)
    period_start: datetime


class BudgetDecision(WireModel):
    status: Literal["allowed", "denied", "unknown"]
    measured_total_tokens: int = Field(ge=0)
    requested_output_tokens: int = Field(ge=1)
    monthly_measured_token_limit: int | None = Field(default=None, ge=1)
    reason: Literal["unlimited", "within_limit", "request_limit", "monthly_limit", "unmeasured_usage", "subscription_inactive"]


class OperatorAuthority(WireModel):
    account_id: UUID
    authorized: Literal[True]
    provisioned_at: datetime
    permissions: tuple[Permission, ...] = Field(default=())
    """This account's effective admin permissions (union of every group it belongs to) — the
    admin UI gates each tab (Groups/Users/Plans/Audit) on its own entry here, never on a blanket
    `authorized` flag."""


class OperatorWorkspaceSummary(WireModel):
    workspace_id: UUID
    name: str = Field(min_length=1, max_length=120)
    membership_count: int = Field(ge=0)
    subscription: WorkspaceSubscription


class OperatorServiceSummary(WireModel):
    account_count: int = Field(ge=0)
    workspace_count: int = Field(ge=0)
    operator_count: int = Field(ge=0)
    failed_run_count: int = Field(ge=0)
    recorded_at: datetime


class OperatorRunFailure(Caused):
    workspace_id: UUID
    run_id: UUID
    status: Literal["failed", "cancelled", "interrupted"]
    error: str | None = Field(default=None, max_length=400)
    created_at: datetime
    updated_at: datetime


AuditTargetKind = Literal["account", "workspace", "service", "run", "plan", "subscription", "usage", "group", "group_member", "migration", "contact_message", "signal", "error_report", "machine", "agent", "project"]
"""What an audited act was done to."""


class AuditedScript(WireModel):
    """The script a `machine_script.*` event is about: the digest allowed or withdrawn, and the workflow, its revision and the
    step it was read in when one was named."""

    digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    workflow: UUID | None = None
    revision: UUID | None = None
    step: UUID | None = None


class OperatorAuditEvent(WireModel):
    id: UUID
    actor_account_id: UUID | None = None
    action: Literal[
        "operator.provisioned", "account.listed", "workspace.listed", "service.inspected",
        "run_failures.listed", "usage.inspected", "plan.saved", "subscription.assigned",
        "usage.recorded", "budget.evaluated",
        "group.created", "group.renamed", "group.permissions_updated", "group.deleted",
        "group_member.added", "group_member.removed", "group.department_updated", "group.budget_set", "group.credential_set", "member.overrides_set", "agent.stewards_set",
        "migration.operator_accounts_migrated", "subscription.group_granted", "subscription.group_revoked",
        "contact_message.listed", "contact_message.read", "contact_message.deleted",
        "signal.listed", "signal.status_changed", "signal.deleted",
        "error_report.listed", "error_report.read", "error_report.status_changed", "error_report.deleted",
        "machine_agent.started", "machine_agent.messaged", "machine_agent.stopped", "machine_agent.compacted", "machine_agent.answered", "machine_agent.continued", "machine_agent.provider_switched", "machine_agent.model_switched",
        "machine_agent.settings_changed", "machine_agent.workspace_prepared", "machine_agent.program_installed", "machine_agent.sign_in_code_handed", "machine_agent.held_taken", "machine_agent.held_put", "machine_agent.message_withdrawn", "machine_agent.subscription_signed_out", "machine_agent.allowance_given", "machine_agent.moved", "machine_agent.web_limit_changed",
        "project_secret.set", "project_secret.deleted", "project_secret.delivered",
        "machine_place.level_changed", "machine_place.widening_requested", "machine_place.widening_withdrawn", "machine_place.review_discarded", "machine_place.review_accepted",
        "machine_script.approved", "machine_script.withdrawn", "machine_script.folder_added", "machine_script.folder_removed",
        "pc_service.installed", "pc_service.removed",
        "machine.access_set", "machine.peer_start", "machine.peer_switch", "machine.peer_clear", "member.access_changed", "member.invited", "member.removed",
    ]
    target_kind: AuditTargetKind
    target_id: UUID | None = None
    created_at: datetime
    #: Set when a PC acted for the person (`actor_account_id` is its owner): the PC's id, and the run on it that asked as that PC claimed it (never a grant).
    by_machine: UUID | None = Field(default=None, exclude_if=lambda value: value is None)
    by_run: UUID | None = Field(default=None, exclude_if=lambda value: value is None)
    script: AuditedScript | None = Field(default=None, exclude_if=lambda value: value is None)
