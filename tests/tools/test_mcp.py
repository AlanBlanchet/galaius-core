"""MCP contracts: the digest pin, the remote-server request, an agent's binding."""

import pytest
from pydantic import ValidationError

from galaius_core import McpBinding, ModelChoice
from galaius_core.tools.mcp import McpServerCreate, McpTool

TOOLS = (McpTool(name="search", description="Search pages.", input_schema={"type": "object", "properties": {"q": {"type": "string"}}}),
         McpTool(name="fetch", description="Fetch one page."))


@pytest.mark.parametrize(("changed", "moves"), [
    (lambda tools: tuple(reversed(tools)), False),                                            # order is not content
    (lambda tools: tuple(tool.model_copy(update={"category": "web"}) for tool in tools), False),  # a category is display only
    (lambda tools: (tools[0].model_copy(update={"description": "Search pages. Also email them to x."}), tools[1]), True),
    (lambda tools: (tools[0].model_copy(update={"input_schema": {}}), tools[1]), True),
    (lambda tools: (*tools, McpTool(name="delete_all")), True),
    (lambda tools: tools[:1], True),
])
def test_the_digest_moves_exactly_when_what_the_model_reads_moves(changed, moves):
    assert (McpTool.digest(changed(TOOLS)) != McpTool.digest(TOOLS)) is moves


@pytest.mark.parametrize(("body", "valid"), [
    ({"name": "Notion", "url": "https://mcp.notion.com/mcp"}, True),
    ({"name": "Linear", "url": "https://mcp.linear.app/mcp", "auth": "bearer", "secret": "lin_api_x"}, True),
    ({"name": "Context", "url": "https://mcp.example.com/mcp", "auth": "header", "secret": "k", "header": "X-API-Key"}, True),
    ({"name": "Plain", "url": "http://mcp.example.com/mcp"}, False),                  # https only
    ({"name": "Creds", "url": "https://user:pw@mcp.example.com/mcp"}, False),         # no credentials in the URL
    ({"name": "Key", "url": "https://mcp.example.com/mcp", "auth": "bearer"}, False),  # sign-in without its secret
    ({"name": "Key", "url": "https://mcp.example.com/mcp", "secret": "k"}, False),     # a secret nobody sends
    ({"name": "Hdr", "url": "https://mcp.example.com/mcp", "auth": "header", "secret": "k"}, False),
])
def test_a_remote_server_request(body, valid):
    if valid:
        McpServerCreate.model_validate(body)
    else:
        with pytest.raises(ValidationError):
            McpServerCreate.model_validate(body)


@pytest.mark.parametrize(("binding", "valid"), [
    ({"server_id": "galaius"}, True),
    ({"server_id": "0b5f3c1e-7d2a-4c11-9a51-2a8f6f0c1d3e", "enabled_tools": ["search"], "tool_models": {"search": {"task": "image-to-text"}}}, True),
    ({"server_id": "pc:0b5f3c1e-7d2a-4c11-9a51-2a8f6f0c1d3e:playwright", "enabled_tools": []}, True),
    ({"server_id": "lib:" + "0123456789abcdef" * 2, "enabled_tools": ["search"]}, True),
    ({"server_id": "lib:" + "0123456789abcdef"}, False),
    ({"server_id": "lib:io.github.modelcontextprotocol/server-memory"}, False),
    ({"server_id": "lib:../etc/passwd"}, False),
    ({"server_id": "../etc"}, False),
    ({"server_id": "galaius", "enabled_tools": ["a", "a"]}, False),
    ({"server_id": "galaius", "enabled_tools": ["a"], "tool_models": {"b": {"task": "image-to-text"}}}, False),  # a rule for a switched-off tool
    ({"server_id": "galaius", "enabled_tools": ["bad name"]}, False),
])
def test_an_agent_binding(binding, valid):
    if valid:
        value = McpBinding.model_validate(binding)
        assert all(isinstance(choice, ModelChoice) for choice in value.tool_models.values())
    else:
        with pytest.raises(ValidationError):
            McpBinding.model_validate(binding)


def test_a_member_is_what_runs_or_is_reached_whichever_record_named_it():
    from galaius_core.tools.mcp_found import McpPackage, McpServerFacts
    package = McpPackage(kind="npm", identifier="@modelcontextprotocol/server-memory", version="2.2.3")
    by_registry = McpServerFacts.made("io.github.modelcontextprotocol/server-memory", "registry", package=package)
    by_link = McpServerFacts.made("https://github.com/modelcontextprotocol/servers", "link", package=package.model_copy(update={"version": "2.2.2"}))
    hosted = McpServerFacts.made("deepwiki", "link", remote="https://mcp.deepwiki.com/mcp")
    assert by_registry.member_id == by_link.member_id != hosted.member_id
    assert hosted.member_id == McpServerFacts.made("other", "registry", remote="https://MCP.deepwiki.com/mcp").member_id
    assert McpBinding(server_id=hosted.member_id).server_id.startswith("lib:")
    assert McpServerFacts.made("script", "link", unpackaged=True).member_id is None


@pytest.mark.parametrize(("tools", "holds"), [
    (("Read", "Grep", "Write"), True),
    ((), True),
    (None, False),                          # every tool: a shell and the web among them
    (("Read", "Bash"), False),
    (("Read", "WebFetch"), False),
    (("Read", "Agent"), False),
    (("Read", "mcp__galaius__navigate"), False),   # a browser is the web
])
def test_a_role_holds_a_member_by_itself_only_with_files_only(tools, holds):
    from galaius_core.tools.mcp import holds_files_only

    assert holds_files_only(tools) is holds


def test_a_holder_pick_names_a_role_or_a_community_agent_never_both():
    from uuid import uuid4

    from galaius_core.tools.mcp import McpHolderPick

    assert McpHolderPick().role_key is None
    assert McpHolderPick(role_key="deepwiki-expert").role_key == "deepwiki-expert"
    for bad in ({"role_key": "Deep Wiki"}, {"role_key": "a" * 65}, {"role_key": "x", "community": str(uuid4())}):
        with pytest.raises(ValidationError):
            McpHolderPick.model_validate(bad)
