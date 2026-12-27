"""Provider-independent account and workspace HTTP wire contracts."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import Field, SecretStr
from pydantic.experimental.missing_sentinel import MISSING

from galaius_core.identity.permissions import Permission
from galaius_core.locale import Locale
from galaius_core.wire import WireModel, WireRequest

WorkspaceRole = Literal["owner", "admin", "member", "viewer"]
#: What a workspace is for: one person's own space, or a company's. Asked once at sign-up; a
#: personal workspace converts to a company one way (`POST .../convert-to-company`).
WorkspaceKind = Literal["personal", "company"]

#: The looks an account can choose, by the names the web app gives them; `today` is the one it wears when none was chosen.
AccountLook = Literal["today", "blocks", "mosaic"]

EMAIL_PATTERN = r"^[^\s@]+@[^\s@]+\.[^\s@]+$"


class Account(WireModel):
    account_id: UUID
    email: str = Field(pattern=EMAIL_PATTERN, max_length=320)
    display_name: str | None = Field(default=None, min_length=1, max_length=120)
    locale: Locale
    verified: bool
    look: str | None = None
    """The look the account chose (`AccountLook`), the same on every device it signs in on; `None`: never chosen. Read as any
    text: a name a newer release added reaches an older reader, which keeps the look it has."""


class AccountUpdate(WireRequest):
    display_name: str | None = Field(default=None, min_length=1, max_length=120)
    locale: Locale | MISSING = MISSING
    look: AccountLook | MISSING = MISSING


class Bootstrap(WireModel):
    account: Account
    workspaces: tuple["Workspace", ...]
    current_workspace_id: UUID
    csrf_token: str = Field(min_length=1)
    session_expires_at: datetime


class SignupRequest(WireRequest):
    email: str = Field(pattern=EMAIL_PATTERN, max_length=320)
    password: SecretStr = Field(min_length=12, max_length=1024)
    locale: Locale = Locale.FALLBACK
    #: "For yourself / For a company" — the kind of the workspace made with the account.
    kind: WorkspaceKind = "personal"


class LoginRequest(WireRequest):
    email: str = Field(pattern=EMAIL_PATTERN, max_length=320)
    password: SecretStr = Field(min_length=1, max_length=1024)


class TokenRequest(WireRequest):
    token: SecretStr = Field(min_length=32, max_length=512)


class RecoveryRequest(WireRequest):
    email: str = Field(pattern=EMAIL_PATTERN, max_length=320)


class PasswordResetRequest(TokenRequest):
    password: SecretStr = Field(min_length=12, max_length=1024)


class Workspace(WireModel):
    workspace_id: UUID
    name: str = Field(min_length=1, max_length=120)
    role: WorkspaceRole
    """A coarse label DERIVED from the member's company permissions (`CompanyAccess.role`), kept
    because released clients require it: rights themselves are `CompanyAccess.permissions`,
    never this label."""
    kind: WorkspaceKind
    #: A personal workspace still under the name the server gave it: a client shows it in the
    #: reader's own language instead of that stored name (never true for a company).
    is_default: bool = False


class CompanyAccess(WireModel):
    """What the signed-in account may do in one company: the union of its company groups — the
    SAME set the server enforces, so a client shows only controls that will be accepted."""

    workspace_id: UUID
    permissions: tuple[Permission, ...]
    groups: tuple[str, ...]
    """Names of the company groups the account is in, for display ("Owners", "Billing")."""

    @property
    def role(self) -> WorkspaceRole:
        held = set(self.permissions)
        return "owner" if "company.delete" in held else "admin" if "company.members.manage" in held else "member" if "workflows.edit" in held else "viewer"


class WorkspaceCreate(WireRequest):
    name: str = Field(min_length=1, max_length=120)


class WorkspaceUpdate(WireRequest):
    name: str = Field(min_length=1, max_length=120)


class WorkspaceDeleteRequest(WireRequest):
    """The confirmation an owner-only, irreversible workspace delete requires: the workspace's
    OWN current name, typed back — checked server-side against the real row, never trusted from
    an earlier client read."""

    confirm_name: str = Field(min_length=1, max_length=120)


class CompanyDetails(WireModel):
    """Optional legal identity for an existing workspace, never a membership grant."""

    legal_name: str | None = Field(default=None, min_length=1, max_length=240)
    siret: str | None = Field(default=None, pattern=r"^[0-9]{14}$")
    address: str | None = Field(default=None, min_length=1, max_length=500)
    postal_code: str | None = Field(default=None, min_length=1, max_length=32)
    city: str | None = Field(default=None, min_length=1, max_length=120)
    country_code: str | None = Field(default=None, pattern=r"^[A-Z]{2}$")
    activity_code: str | None = Field(default=None, min_length=1, max_length=32)


class CompanyProfile(CompanyDetails):
    workspace_id: UUID
    revision: int = Field(ge=0)
    logo_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class CompanyProfileUpdate(CompanyDetails, WireRequest):
    expected_revision: int = Field(ge=0)


class CompanyLogoUpload(WireRequest):
    expected_revision: int = Field(ge=0)
    media_type: Literal["image/png", "image/jpeg", "image/webp"]
    data_base64: str = Field(min_length=1, max_length=1400000)


class VatCheck(WireModel):
    """One VAT number checked against the EU register (VIES). `name` / `address` are None when the
    member state does not disclose them. A valid number says the company is REGISTERED, never that
    the person asking represents it."""

    valid: bool
    name: str | None = Field(default=None, max_length=240)
    address: str | None = Field(default=None, max_length=500)
    checked_at: datetime


class CompanyLookupResult(WireModel):
    company: CompanyDetails
    retrieved_at: datetime
    source_url: Literal["https://recherche-entreprises.api.gouv.fr"] = "https://recherche-entreprises.api.gouv.fr"


class WorkspaceMember(WireModel):
    account: Account
    group_ids: tuple[UUID, ...]
    """This company's groups the member is in (ids into the company's own group list)."""


class WorkspaceInvitation(WireModel):
    id: UUID
    email: str = Field(pattern=EMAIL_PATTERN, max_length=320)
    rights: tuple[Permission, ...]
    """The company rights the invitee gets on acceptance, each still held by the inviter then."""
    status: Literal["pending", "accepted", "cancelled", "expired"]
    created_at: datetime
    expires_at: datetime


class WorkspaceMembership(WireModel):
    members: tuple[WorkspaceMember, ...]
    invitations: tuple[WorkspaceInvitation, ...]


PlatformErrorCode = Literal[
    "authentication_failed", "csrf_failed", "invalid_origin", "invalid_request",
    "last_sign_in_method", "link_expired", "match_refused", "not_found", "not_linked", "permission_denied", "rate_limited",
    "verification_failed", "recovery_failed", "unavailable", "upgrade_required",
]
"""The wire's complete failure vocabulary, and the single source the server's own raisable set
binds to — a code can never reach a client without being
in the contract that client's types are generated from. `link_expired`: a one-time link the
caller presented is gone (expired, already consumed, or never issued), which no retry of the
same link can fix — distinct from `authentication_failed`, where the CREDENTIAL was wrong and
retrying is exactly the right move. `last_sign_in_method`: disconnecting a linked Google
identity was refused because the account has no password and this is its last one — the only
door out, so it is never removed silently. `not_linked`: the email named in a disconnect
request is not one of the caller's own linked Google identities. `permission_denied`: the caller
is authenticated and (where applicable) a workspace member, but lacks the specific permission the
route requires — distinct from `not_found`, which this codebase uses to obscure a resource's
existence from a caller with no relationship to it at all. `upgrade_required`: a client released
before the contract it writes grew a field sent a body that would reset that field on the stored
record; `detail` names the fields — the client must be upgraded to write it."""


class PlatformError(WireModel):
    code: PlatformErrorCode
    detail: str | MISSING = MISSING
    """Why, in words a person can act on, when the code alone cannot say it (e.g. which
    permission a refused group change would have needed)."""
