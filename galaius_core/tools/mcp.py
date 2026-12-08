"""MCP servers an agent can be connected to (`McpBinding` on `AgentRevision`).

Three places a server comes from, one shape (`McpServer`):

- `galaius`: the tools shipped with galaius itself, listed from the package's own snapshot;
- remote: a streamable-HTTP server a company adds once (https only, its token kept server-side);
- PC: a local (stdio) server a PC declares for itself. The web lists it and may switch its tools
  off in a binding, never add or enable one.

A server's tool list is pinned by its digest when someone approves it: a server whose list changed
since (a tool added, removed, or its description or schema edited) is `changed` and serves no tool
until it is approved again."""

import hashlib
import json
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any, Literal, Self
from urllib.parse import urlsplit
from uuid import UUID

from pydantic import Field, SecretStr, field_validator, model_validator

from galaius_core.resources import Audience, PersonRef, Verb
from galaius_core.tools.mcp_found import McpServerFacts
from galaius_core.workflows.status_words import StatusWord
from galaius_core.wire import WireModel, WireRequest
from galaius_core.workflows.contracts import MCP_SERVER_ID, McpToolName

McpTransport = Literal["remote", "pc"]
#: ready: its approved tools serve; needs_approval: never approved; changed: its list moved since
#: the approval (it serves nothing until approved again); unreachable: the last read of its list failed.
McpServerStatus = Literal["ready", "needs_approval", "changed", "unreachable"]
#: Its state as a word of the one status table (`STATUS_TEXT`): what the server's lists and every screen say of it — waiting
#: on an approval (first, or again once its list changed) is waiting on its manager.
MCP_STATUS_WORD: dict[McpServerStatus, StatusWord] = {"ready": "connected", "needs_approval": "needs-you", "changed": "needs-you", "unreachable": "error"}
#: How a remote server is signed in to: nothing, a bearer token (an API key or an access token the
#: vendor issued) in `Authorization`, or a key in a header the vendor names.
McpAuthKind = Literal["none", "bearer", "header"]
MCP_PC_NAME = r"^[A-Za-z0-9_.-]{1,64}$"
DIGEST = r"^[0-9a-f]{64}$"


class McpTool(WireModel):
    """One tool a server lists: what the model is told about it (untrusted text: the server wrote it)."""

    name: McpToolName
    description: str = Field(default="", max_length=4000)
    #: What the tool lets an agent do (see, hear, act on apps, files, web, …): the server's own
    #: `_meta` category when it declares one, else `other`. Display only: never part of the pin.
    category: str = Field(default="other", pattern=r"^[a-z][a-z0-9_]{0,39}$")
    input_schema: dict[str, Any] = Field(default_factory=dict)

    @staticmethod
    def digest(tools: Iterable["McpTool"]) -> str:
        """The pin an approval records: every tool's name, description and input schema, in name order."""
        canonical = sorted(({"name": tool.name, "description": tool.description, "input_schema": tool.input_schema} for tool in tools), key=lambda item: item["name"])
        return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


class McpServer(WireModel):
    id: str = Field(pattern=MCP_SERVER_ID)
    name: str = Field(min_length=1, max_length=120)
    #: Brand-mark key (the client's mark registry) or a kind glyph key.
    mark: str = Field(max_length=64)
    transport: McpTransport
    #: The tools shipped with galaius: always listed, never removed.
    builtin: bool = False
    url: str | None = Field(default=None, max_length=2048)
    machine_id: UUID | None = None
    tools: tuple[McpTool, ...] = Field(default=(), max_length=512)
    tools_digest: str = Field(pattern=DIGEST)
    approved_digest: str | None = Field(default=None, pattern=DIGEST)
    approved: bool
    status: McpServerStatus
    #: Plain words why it is not ready ("" when it is).
    reason: str = Field(default="", max_length=300)
    owner: PersonRef | None = None
    audience: Audience = "company"
    my_verbs: tuple[Verb, ...] = ()


class McpServerCreate(WireRequest):
    """A remote server a company adds. Its secret never leaves the server once saved."""

    name: str = Field(min_length=1, max_length=120)
    url: str = Field(min_length=9, max_length=2048)
    auth: McpAuthKind = "none"
    secret: SecretStr | None = None
    #: The header carrying the secret for `auth="header"` (e.g. `X-API-Key`).
    header: str | None = Field(default=None, pattern=r"^[A-Za-z0-9-]{1,64}$")
    #: The registry entry it was added from, when it was (`McpCatalogEntry.name`).
    catalog_name: str | None = Field(default=None, max_length=200)

    @field_validator("url")
    @classmethod
    def https_only(cls, value: str) -> str:
        parts = urlsplit(value)
        if parts.scheme != "https" or not parts.hostname or parts.username or parts.password or parts.fragment:
            raise ValueError("an MCP server address is an https:// URL with a host and no credentials in it")
        return value

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if (self.auth == "none") != (self.secret is None):
            raise ValueError("a secret is given exactly when the server signs in with one")
        if (self.auth == "header") != (self.header is not None):
            raise ValueError("a header name is given exactly for header sign-in")
        return self


class McpServerApproval(WireRequest):
    """Approve the tool list whose digest the approver saw (a list that moved since is refused)."""

    digest: str = Field(pattern=DIGEST)


#: The harness tools a role holding a member may carry (MCP use plan, « Holder »): files only. A holder reads a stranger's
#: words (its member's answers), so it is never bound by itself to a role with a shell, the web, agents or messages.
HOLDER_TOOLS = frozenset({"Read", "Glob", "Grep", "LS", "Write", "Edit", "MultiEdit", "NotebookRead", "NotebookEdit", "TodoWrite"})
#: A role key as a run claims it at the gateway.
HOLDER_ROLE = r"^[a-z0-9][a-z0-9-]{0,63}$"


def holds_files_only(tools: Iterable[str] | None) -> bool:
    """Whether a role with harness tools `tools` (None: every tool) may hold a member without a person binding it."""
    return tools is not None and set(tools) <= HOLDER_TOOLS


class McpHolderPick(WireRequest):
    """`POST …/mcp-members/{id}/holder`, sent when no role holds an approved member yet: the owner rule's pick (MCP use
    plan, « Owner »). (a) `role_key`: one of the company's roles, files only (`holds_files_only`); (b) `community`: a
    reviewed community agent, made a new expert with its text; neither: (c) a new expert made from the member's facts."""

    role_key: str | None = Field(default=None, pattern=HOLDER_ROLE)
    community: UUID | None = None

    @model_validator(mode="after")
    def one_pick(self) -> Self:
        if self.role_key is not None and self.community is not None:
            raise ValueError("a holder is a role or a community agent, never both")
        return self


McpHolderRule = Literal["held", "role", "community", "new"]


class McpHolder(WireModel):
    """The role holding a member: the one its holder run plays at the gateway. `rule`: how it came to hold it — it already
    did (`held`: a binding, by hand or an earlier pick), or the owner rule's step that picked it now."""

    server_id: str = Field(pattern=MCP_SERVER_ID)
    role_key: str = Field(pattern=HOLDER_ROLE)
    agent_id: UUID
    rule: McpHolderRule


class McpDeclaredServer(WireModel):
    """A local server a PC runs, as the PC declares it (heartbeat): its name and tools."""

    name: str = Field(pattern=MCP_PC_NAME)
    tools: tuple[McpTool, ...] = Field(default=(), max_length=512)


class McpPopularity(WireModel):
    """How popular one catalog entry is, and why the page puts it where it does.

    The registry keeps no popularity of its own, so popularity is the stars of the server's OWN
    GitHub repository — never those of a repository it shares with others, which says nothing
    about it. `stars` is a number exactly when there is a count to show.

    A count of nought or one is not popularity: `popular` is true for a server galaius names and
    for an entry whose own count reaches the page's `popular_stars` floor, nobody else. The rest of
    the registry is the fold's (`McpCatalogPage.fold_at`)."""

    #: Its own repository's stars (None: there are none to read, or none read yet).
    stars: int | None = Field(default=None, ge=0)
    #: When they were read (None: never).
    checked_at: datetime | None = None
    #: own: it names a GitHub repository of its own, and that is what `stars` counts; shared: it
    #: names one that is not its alone (the registry's own repository, or one several entries
    #: claim) — nobody is counted from it; none: no GitHub repository at all to count.
    repository: Literal["own", "shared", "none"] = "none"
    #: What puts it where it is: official, one of the well-known servers galaius names, published
    #: under a namespace whose owner the registry verified (officials are ordered by their own count
    #: too, the ones whose count is not known yet last); stars, its own count; none, neither.
    ranked_by: Literal["official", "stars", "none"] = "none"
    #: Whether it belongs in the popular set at all (above the fold).
    popular: bool = False


class McpCatalogEntry(WireModel):
    """One server of the official MCP registry, as the picker shows it."""

    #: The registry's reverse-DNS name (`<namespace>/<name>`), the key to add it by.
    name: str = Field(min_length=3, max_length=200)
    title: str = Field(default="", max_length=200)
    description: str = Field(default="", max_length=2000)
    #: The publisher's namespace (`com.notion`, `io.github.<owner>`).
    vendor: str = Field(max_length=200)
    #: What to call it on screen — never the registry's leaf name, which is "mcp" for the Notion,
    #: Stripe, Cloudflare, PayPal, GitLab, Webflow and Wix servers alike. An entry with nothing to
    #: show under is not published at all.
    label: str = Field(min_length=1, max_length=200)
    #: Where `label` came from: title, the registry's own; vendor, the publisher its namespace names
    #: (`com.notion` -> Notion); namespace, the namespace itself, when it names no publisher.
    label_from: Literal["title", "vendor", "namespace"]
    version: str = Field(default="", max_length=64)
    #: remote: a hosted server a company can add; pc: a package a PC installs; both.
    transport: Literal["remote", "pc", "both"]
    #: The streamable-HTTP address of its remote form (None: none, or only a deprecated SSE one).
    url: str | None = Field(default=None, max_length=2048)
    #: api_key: its remote form asks for a secret header; none: it asks for no secret; unknown:
    #: the registry does not say (most vendor servers sign in with OAuth).
    auth: Literal["none", "api_key", "unknown"]
    mark: str | None = Field(default=None, max_length=64)
    repository: str | None = Field(default=None, max_length=2048)
    #: How popular it is and why it ranks where it does.
    popularity: McpPopularity = Field(default_factory=McpPopularity)
    #: What a search for a server shows of it: package, hosts, needs, vouched, why it may not be started (None: not read yet).
    server: McpServerFacts | None = None


class McpCatalogPage(WireModel):
    """One registry page in the order the picker shows it, decided once, when the page is built.

    The well-known servers galaius names first (`popularity.ranked_by == "official"`), by their own
    star count; then the entries whose own repository reaches `popular_stars`, most first. That
    prefix is the popular set, `entries[:fold_at]`. `entries[fold_at:]` is everything the page
    cannot call popular — no count, or a count under the floor — for the picker to fold under "More
    from the registry"; an entry claiming a repository that is not its own comes last of all.

    HOW A CALLER RELIES ON THE ORDER: this answer's order is decided while it is built, from the
    counts known at that moment (`ranked_at`), and nothing re-sorts it afterwards — a count landing
    later belongs to the next answer. So show the entries in the order they arrived and KEEP it for
    as long as the list is open: re-reading the page under the reader is what makes rows move."""

    entries: tuple[McpCatalogEntry, ...] = Field(max_length=100)
    next: str | None = Field(default=None, max_length=512)
    ranked_by: Literal["official_then_stars"] = "official_then_stars"
    #: When this order was decided.
    ranked_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    #: Where the popular set ends: `entries[:fold_at]` are popular, the rest are the fold's.
    fold_at: int = Field(default=0, ge=0)
    #: The stars an entry galaius does not name needs before the page calls it popular.
    popular_stars: int = Field(default=0, ge=0)


class McpToolModel(WireModel):
    """Which model one model-using tool of one agent asks for, and why: the agent's own rule on its
    binding, else the account-wide rule for that tool, else none (the tool uses no model)."""

    server_id: str = Field(pattern=MCP_SERVER_ID)
    tool: McpToolName
    source: Literal["agent", "account", "none"]
    criteria: str | None = None
    weights: str = ""
    #: The model today's ranking picks among what this workspace can reach (None: none reachable).
    model: str | None = None
    #: One plain line for the UI ("Uses: <model> (best on <bench>, under <limit>)").
    line: str = Field(max_length=300)
