"""A service: a package a person had started on his own PC, inside a fence with no network, for the agents he gives it to.

    ServicePlanRequest     -> `MachineAgentAnswer.service_plan`: all that would be downloaded, nothing installed nor run
    ServiceInstallRequest  -> `services`: installing the plan of that digest, as the PC keeps it; its tools are read once, fenced, before it is `ready`
    ServicesRequest        -> `services`: every service of that PC, now
    ServiceCallRequest     -> `service_answer`: one tool run in the fence of one run, on one project
    ServiceStopRequest     -> done once its processes are gone; ServiceRemoveRequest -> once its program is deleted too

The PC takes the command, the applications and the files from its OWN plan: a request names a plan by its digest, only compared."""

import json
import re
from collections.abc import Sequence
from typing import Annotated, Literal

from pydantic import Field, model_validator

from galaius_core.machine.places import PlacePath
from galaius_core.tools.mcp_found import FETCHED_KINDS, McpPackage, exact_version
from galaius_core.tools.mcp_tool import DIGEST, McpTool, McpToolName, canonical_digest
from galaius_core.wire import Reasoned, WireModel

#: The one shape a service's name has: checked before it is ever part of a path.
SERVICE_NAME = r"^lib\.[0-9a-f]{32}$"
ServiceName = Annotated[str, Field(pattern=SERVICE_NAME)]
Digest = Annotated[str, Field(pattern=DIGEST)]
#: Seconds one call may take on the PC, and how long the server waits past that for its answer.
SERVICE_CALL_SECONDS, SERVICE_CALL_MARGIN = 300, 20
#: The most of one answer's text (characters), of one call's project files, in and out.
SERVICE_TEXT_MAX, SERVICE_FILES_MAX = 100_000, 16
#: The most of one call's arguments (bytes of their JSON).
SERVICE_ARGUMENTS_MAX = 64 * 1024
#: The most of one service's list of tools (bytes of their JSON): every run it is given to reads it whole. Past it, or past
#: `SERVICE_TOOLS_MAX` tools, the package is `too_big`: refused at its install, so its list never travels beside the others.
SERVICE_TOOLS_BYTES, SERVICE_TOOLS_MAX = 256 * 1024, 512
#: The files a service may hand over: those nothing runs when opened (a `.blend` can carry a script).
SERVICE_FILES_OUT = (".png", ".jpg", ".fbx", ".glb")

#: Why a PC does not do it. The PC: `not_linux`, `fence_missing`, `no_limits` (memory, tasks or disk cannot be bounded there),
#: `runtime_missing` (no Python or node it may show the fence). The package: `kind_not_fetched`, `no_wheel` (it builds something to
#: install), `not_locked` (part of it has no digest, or comes from elsewhere than its index), `too_big`, `names_host` (it asks for the
#: web), `app_unknown` (it needs a program Galaius does not bring), `index_unreachable`. What stands: `digest_differs` (not the plan he
#: pressed on, or a file changed since), `not_installed`, `list_moved` (its tools are not those he read). The call: `run_unknown` (no such
#: run of its owner's at work there), `several_projects`, `file_refused`, `folder_full` (its size, its number of files or one file's), `busy`, `timed_out`,
#: `stopped` (it ended since the last call, wrote too much or never became ready: what it held is gone). No sentence of these names a path of the program or of its folder.
ServiceRefusalCode = Literal["not_linux", "fence_missing", "no_limits", "runtime_missing", "kind_not_fetched", "no_wheel", "not_locked", "too_big", "names_host",
                             "app_unknown", "index_unreachable", "digest_differs", "not_installed", "list_moved", "run_unknown", "several_projects", "file_refused",
                             "folder_full", "busy", "timed_out", "stopped"]
ServiceState = Literal["installing", "ready", "refused"]


def service_tools_fit(tools: Sequence[McpTool]) -> bool:
    """Whether a list of tools is within `SERVICE_TOOLS_MAX` and `SERVICE_TOOLS_BYTES`: counted here alone, so the PC and the server weigh the same bytes."""
    if len(tools) > SERVICE_TOOLS_MAX:
        return False
    listed = json.dumps([tool.model_dump(mode="json") for tool in tools], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return len(listed.encode(errors="surrogatepass")) <= SERVICE_TOOLS_BYTES


class ServicePart(WireModel):
    """One archive a plan downloads, pinned by the digest its index gives."""

    name: str = Field(min_length=1, max_length=214)
    version: str = Field(min_length=1, max_length=64)
    digest: str = Field(pattern=r"^(sha256:[0-9a-f]{64}|sha512:[0-9a-f]{128})$")
    bytes: int = Field(ge=0)


class ServicePlan(WireModel):
    """All that starting `package` would download on that PC, before anything is: `parts` with every dependency, `command` the package's
    own entry point, `apps` the programs it needs, from the table Galaius ships."""

    package: McpPackage
    command: str = Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}$")
    parts: tuple[ServicePart, ...] = Field(min_length=1, max_length=1000)
    apps: tuple[ServicePart, ...] = Field(default=(), max_length=4)

    @model_validator(mode="after")
    def one_release(self) -> "ServicePlan":
        if self.package.kind not in FETCHED_KINDS or not exact_version(self.package.version):
            raise ValueError("a plan is of one exact release of an npm or pypi package")
        return self

    @property
    def digest(self) -> str:
        """What his press names: any other version, file, command or program is another plan."""
        return canonical_digest({**self.model_dump(mode="json"), "parts": sorted(part.model_dump_json() for part in self.parts), "apps": sorted(app.model_dump_json() for app in self.apps)})

    @property
    def bytes(self) -> int:
        return sum(part.bytes for part in (*self.parts, *self.apps))


class ServiceRefusal(Reasoned[ServiceRefusalCode]):
    """A PC's refusal to plan, install or run a service, typed: one kind of `MachineRefusal`."""

    kind: Literal["service"] = "service"


class PcService(WireModel):
    """One service as its PC has it. `plan_digest`: the plan really installed; `tools`: as read in the fence, once ready."""

    service: ServiceName
    state: ServiceState
    #: `refused`: why its install did not end.
    refusal: ServiceRefusal | None = Field(default=None, exclude_if=lambda value: value is None)
    plan_digest: Digest
    tools: tuple[McpTool, ...] = Field(default=(), max_length=SERVICE_TOOLS_MAX)

    @model_validator(mode="after")
    def coherent(self) -> "PcService":
        if (self.state == "refused") != (self.refusal is not None):
            raise ValueError("a service says why exactly when it is refused")
        if self.state == "ready" and not self.tools:
            raise ValueError("a ready service has its tools read")
        return self

    @property
    def tools_digest(self) -> str:
        return McpTool.digest(self.tools)


class ServiceFile(WireModel):
    """A checked copy of a file the service made, now in the run's project."""

    path: PlacePath
    bytes: int = Field(ge=0)
    sha256: Digest

    @model_validator(mode="after")
    def opened_safely(self) -> "ServiceFile":
        if not re.search(rf"({'|'.join(map(re.escape, SERVICE_FILES_OUT))})$", self.path):
            raise ValueError(f"a service hands over {', '.join(SERVICE_FILES_OUT)} only")
        return self


class ServiceAnswer(WireModel):
    """What one call answered: a stranger's text, cut at `SERVICE_TEXT_MAX` (`cut`); `failed`: the tool itself says it failed."""

    text: str = Field(default="", max_length=SERVICE_TEXT_MAX)
    cut: bool = False
    failed: bool = False
    files: tuple[ServiceFile, ...] = Field(default=(), max_length=SERVICE_FILES_MAX)
    #: Files this call made that stay in the service's own folder: of another kind, refused, or past `SERVICE_FILES_MAX`.
    files_left: int = Field(default=0, ge=0)
