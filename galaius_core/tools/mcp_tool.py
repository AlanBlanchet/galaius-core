"""One tool an MCP server lists, and the pin of a whole list: read by a server's record (`tools/mcp.py`) and by a PC's answer
(`machine/service.py`)."""

import hashlib
import json
from collections.abc import Iterable
from typing import Annotated, Any

from pydantic import Field

from galaius_core.wire import WireModel

#: An MCP tool's name, as the protocol allows it.
MCP_TOOL_NAME = r"^[A-Za-z0-9_.-]{1,128}$"
McpToolName = Annotated[str, Field(pattern=MCP_TOOL_NAME)]
DIGEST = r"^[0-9a-f]{64}$"


def canonical_digest(value: object) -> str:
    """sha256 of `value`'s one JSON form (keys sorted, no space): the same on both sides of the wire."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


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
        return canonical_digest(sorted(({"name": tool.name, "description": tool.description, "input_schema": tool.input_schema} for tool in tools), key=lambda item: item["name"]))
