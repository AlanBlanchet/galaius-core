"""A service on a person's PC (`machine/service.py`): what a request may name, and what a plan's digest covers."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from pydantic import TypeAdapter, ValidationError

from galaius_core import SERVICE_TOOLS_BYTES, SERVICE_TOOLS_MAX, MachineAgentAnswer, MachineAgentRequest, PcFeature, PcService, ServiceFile, ServicePart, ServicePlan, ServiceRefusal, kept_refusal, service_tools_fit
from galaius_core.tools.mcp_found import McpPackage
from galaius_core.tools.mcp_tool import McpTool

NAME, DIGEST = "lib." + "a" * 32, "0" * 64
READ = TypeAdapter(MachineAgentRequest)


def ask(op: str, **fields):
    return READ.validate_python({"op": op, "id": uuid4(), "machine": {"id": uuid4()}, "workspace_id": uuid4(), "initiator_account": uuid4(),
                                 "expires_at": datetime.now(UTC) + timedelta(seconds=5), "signature": DIGEST, **fields})


def plan(**moved) -> ServicePlan:
    return ServicePlan(**{"package": McpPackage(kind="pypi", identifier="shapes-mcp", version="1.0.0"), "command": "shapes-mcp",
                          "parts": (ServicePart(name="shapes-mcp", version="1.0.0", digest=f"sha256:{DIGEST}", bytes=10),), **moved})


@pytest.mark.parametrize("name", ["../../home", "lib." + "a" * 31, "lib." + "A" * 32, f"lib.{'a' * 32}/x", f"{NAME}\n", "lib:" + "a" * 32, ""])
@pytest.mark.parametrize("op", ["service_remove", "service_stop"])
def test_only_a_service_s_own_name_reaches_a_path(op: str, name: str) -> None:
    assert ask(op, service=NAME).service == NAME
    with pytest.raises(ValidationError):
        ask(op, service=name)


@pytest.mark.parametrize("path", ["/etc/passwd", "../x.png", "model/.git/config", "a\\b.png"])
def test_a_call_names_plain_project_files_alone(path: str) -> None:
    call = {"service": NAME, "run_id": uuid4(), "project_id": uuid4(), "tool": "render", "plan_digest": DIGEST, "tools_digest": DIGEST}
    asked = ask("service_call", **call, files=("model/crate.glb",))
    assert asked.needs == {PcFeature.PC_SERVICES} and asked.seconds > 300
    with pytest.raises(ValidationError):
        ask("service_call", **call, files=(path,))
    with pytest.raises(ValidationError, match="at most 65536 bytes"):
        ask("service_call", **call, arguments={"code": "x" * 65536})


@pytest.mark.parametrize("path", ["crate.blend", "crate.glb.sh", ".git/config.png", "../crate.png", "crate"])
def test_a_service_hands_over_pictures_and_models_that_run_nothing(path: str) -> None:
    assert ServiceFile(path="models/crate.glb", bytes=1, sha256=DIGEST)
    with pytest.raises(ValidationError):
        ServiceFile(path=path, bytes=1, sha256=DIGEST)


def test_a_plan_s_digest_moves_with_everything_he_read() -> None:
    other = ServicePart(name="numpy", version="2.0.0", digest="sha512:" + "1" * 128, bytes=20)
    both = (plan().parts[0], other)
    assert plan(parts=both).digest == plan(parts=both[::-1]).digest and plan(parts=both).bytes == 30
    moved = [plan(), plan(parts=both), plan(command="other"), plan(apps=(other,)), plan(package=McpPackage(kind="pypi", identifier="shapes-mcp", version="1.0.1")),
             plan(parts=(plan().parts[0].model_copy(update={"digest": "sha256:" + "f" * 64}),))]
    assert len({each.digest for each in moved}) == len(moved)


@pytest.mark.parametrize("package", [McpPackage(kind="oci", identifier="acme/shapes", version="1.0.0"), McpPackage(kind="npm", identifier="shapes")])
def test_a_plan_is_of_one_exact_release(package: McpPackage) -> None:
    with pytest.raises(ValidationError):
        plan(package=package)


@pytest.mark.parametrize("digest", ["", "md5:" + "0" * 32, "git+https://example.org/x"])
def test_a_part_without_a_digest_is_no_part(digest: str) -> None:
    with pytest.raises(ValidationError):
        ServicePart(name="x", version="1", digest=digest, bytes=1)


def test_a_service_is_ready_with_its_tools_and_refused_with_its_reason() -> None:
    with pytest.raises(ValidationError):
        PcService(service=NAME, state="ready", plan_digest=DIGEST)
    with pytest.raises(ValidationError):
        PcService(service=NAME, state="refused", plan_digest=DIGEST)
    refused = PcService(service=NAME, state="refused", plan_digest=DIGEST, refusal=ServiceRefusal(reason="no_wheel"))
    answer = MachineAgentAnswer(request_id=uuid4(), services=(refused,))
    assert MachineAgentAnswer.model_validate_json(answer.model_dump_json()) == answer
    assert kept_refusal({"kind": "service", "reason": "names_host"}) == ServiceRefusal(reason="names_host")
    assert not {"service_plan", "services", "service_answer"} & MachineAgentAnswer(request_id=uuid4()).model_dump().keys()


def test_a_list_of_tools_is_bounded_in_number_and_in_bytes() -> None:
    small = tuple(McpTool(name=f"tool{at}") for at in range(SERVICE_TOOLS_MAX))
    assert service_tools_fit(small) and not service_tools_fit((*small, McpTool(name="one_more")))
    empty = len('[' + McpTool(name="a", input_schema={"d": ""}).model_dump_json() + ']')
    assert service_tools_fit((McpTool(name="a", input_schema={"d": "x" * (SERVICE_TOOLS_BYTES - empty)}),))
    assert not service_tools_fit((McpTool(name="a", input_schema={"d": "x" * (SERVICE_TOOLS_BYTES - empty + 1)}),))
    assert not service_tools_fit((McpTool(name="a", input_schema={"d": "é" * (SERVICE_TOOLS_BYTES // 2)}),)), "bytes, not characters"
