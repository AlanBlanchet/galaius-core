"""Validation shared by immutable Galaius wire contracts.

Direction decides strictness. A peer is upgraded independently of the one it talks to, so a
model READ from the other side (every response, every record read back) keeps the fields its
reader does not know (`WireModel`, `extra="allow"`): an additive server field never breaks a
released client, and a record a client edits and writes back keeps the fields it could not read.
A model only a client AUTHORS and sends (`WireRequest`) refuses an unknown field: there it is a
typo. A server validates every inbound body with `extra="forbid"`, whatever its model.

A server that still answers clients released before this rule applies the older release's
`ContractView` around such a request, renders each response through `ContractView.render`, and
stores such a client's write through `ContractView.carry`.
"""

import re
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from types import UnionType
from typing import Annotated, Any, ClassVar, Generic, Self, TypeVar, Union, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, computed_field, model_validator
from pydantic.experimental.missing_sentinel import MISSING
from pydantic_core import to_jsonable_python

M = TypeVar("M")


class ContractDump(dict[str, Any]):
    """A `WireModel.model_dump` taken while a `ContractView` is applied: the same content (what is
    stored or hashed never changes), still tied to the model it came from so a response boundary
    can project it."""

    __slots__ = ("source",)

    def __init__(self, content: dict[str, Any], source: BaseModel) -> None:
        super().__init__(content)
        self.source = source


class ContractView(BaseModel):
    """The fields an older contract release declares, per model class name.

    A class the release lacks passes through whole (its reader cannot parse it anyway); a
    current field the release lacks is dropped unless the current contract requires it — a
    required field that release lacks is a rename, which no projection can repair and dropping
    would break the readers built after it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    release: str
    fields: Mapping[str, frozenset[str]]

    _active: ClassVar[ContextVar["ContractView | None"]] = ContextVar("galaius_contract_view", default=None)

    @classmethod
    def active(cls) -> "ContractView | None":
        return cls._active.get()

    @contextmanager
    def applied(self) -> Iterator["ContractView"]:
        token = self._active.set(self)
        try:
            yield self
        finally:
            self._active.reset(token)

    def hidden(self, model: type[BaseModel]) -> frozenset[str]:
        """Field names of `model` this release cannot express."""
        declared = self.fields.get(model.__name__)
        if declared is None:
            return frozenset()
        return frozenset(name for name, field in model.model_fields.items() if name not in declared and not field.is_required())

    def render(self, content: Any) -> Any:
        """A response body as this release's reader expects it: every `ContractDump` inside is
        projected; everything else passes through."""
        if isinstance(content, ContractDump):
            return self.project(content.source, content)
        if isinstance(content, dict):
            return {key: self.render(value) for key, value in content.items()}
        if isinstance(content, (list, tuple)):
            return [self.render(value) for value in content]
        return content

    def project(self, model: BaseModel, data: dict[str, Any]) -> dict[str, Any]:
        """`data` (a dump of `model`) as this release's reader expects it, at every depth."""
        fields = type(model).model_fields
        known = type(model).__name__ in self.fields
        hidden = self.hidden(type(model))
        names = {name: name for name in fields} | {
            key: name for name, field in fields.items() if (key := field.serialization_alias or field.alias)
        }
        projected: dict[str, Any] = {}
        for key, value in data.items():
            name = names.get(key)
            if name is None:
                if not known:
                    projected[key] = value
            elif name not in hidden:
                projected[key] = self._project_value(getattr(model, name), value)
        return model.projected(projected) if isinstance(model, WireModel) else projected

    def carry(self, value: M, parents: Mapping[type[BaseModel], Callable[[Any], BaseModel | None]]) -> tuple[M, tuple[str, ...]]:
        """A write from a sender on this release as the server stores it, and `Class.field` for
        each field that write would still reset.

        The sender cannot express a hidden field, so one it did not send (absent from
        `model_fields_set`) is taken from the record the write replaces: for a revision whose type
        `parents` names, the stored parent revision its resolver returns; below it, at every depth,
        the same field, the sequence item with the same `id` (lacking one, the item this release
        sees as equal), the same mapping key. Inside such a revision a field with no stored
        counterpart keeps its default: a new record or item holds nothing to reset. Outside one
        the field is named: writing it would reset what the server holds; a field left out as `MISSING`
        is not, its write changes nothing."""
        missed: list[str] = []
        return self._carry(value, None, False, parents, missed), tuple(dict.fromkeys(missed))

    def _carry(self, value: Any, stored: Any, covered: bool, parents: Mapping[type[BaseModel], Callable[[Any], BaseModel | None]], missed: list[str]) -> Any:
        if isinstance(value, BaseModel):
            model = type(value)
            if (resolve := parents.get(model)) is not None:
                covered, stored = True, None if getattr(value, "parent_revision", None) is None else resolve(value)
            if type(stored) is not model:
                stored = None
            update: dict[str, Any] = {}
            for name in sorted(self.hidden(model) - value.model_fields_set):
                if stored is not None:
                    update[name] = getattr(stored, name)
                elif not covered and model.model_fields[name].default is not MISSING:
                    missed.append(f"{model.__name__}.{name}")
            restored = tuple(update)
            for name in model.model_fields:
                if name not in update and (carried := self._carry(child := getattr(value, name), getattr(stored, name, None), covered, parents, missed)) is not child:
                    update[name] = carried
            if not update:
                return value
            # `model_copy` skips validation, and a restored field can contradict the edit (a join
            # rule naming a port the edit removed): the merge is validated whole. Refused, it is
            # named (the server answers 426), never stored. `merged` keeps what the sender set.
            merged = value.model_copy(update=update)
            try:
                model.model_validate({name: getattr(merged, name) for name in model.model_fields} | (merged.model_extra or {}), by_name=True)
            except ValidationError:
                missed.extend([f"{model.__name__}.{name}" for name in restored] or [model.__name__])
                return value
            return merged
        if isinstance(value, (tuple, list)):
            pool = stored if isinstance(stored, (tuple, list)) else ()
            items = [self._carry(item, self._counterpart(item, pool), covered, parents, missed) for item in value]
            return value if all(new is old for new, old in zip(items, value)) else type(value)(items)
        if isinstance(value, dict):
            pool = stored if isinstance(stored, dict) else {}
            entries = {key: self._carry(item, pool.get(key), covered, parents, missed) for key, item in value.items()}
            return value if all(entries[key] is item for key, item in value.items()) else entries
        if isinstance(value, (set, frozenset)):  # unordered, no identity to match: only named
            for item in value:
                self._carry(item, None, covered, parents, missed)
        return value

    def _counterpart(self, item: Any, pool: Sequence[Any]) -> Any:
        """The stored item `item` replaces: the one with its `id`, else the one this release sees
        as equal (its hidden fields dropped)."""
        if not isinstance(item, BaseModel):
            return None
        candidates = [stored for stored in pool if type(stored) is type(item)]
        if "id" in type(item).model_fields:
            return next((stored for stored in candidates if stored.id == item.id), None)  # type: ignore[attr-defined]
        seen = self.project(item, item.model_dump(mode="json"))
        return next((stored for stored in candidates if self.project(stored, stored.model_dump(mode="json")) == seen), None)

    def _project_value(self, value: object, data: Any) -> Any:
        if isinstance(value, BaseModel) and isinstance(data, dict):
            return self.project(value, data)
        if isinstance(value, (tuple, list)) and isinstance(data, (tuple, list)) and len(value) == len(data):
            return [self._project_value(item, dumped) for item, dumped in zip(value, data)]
        if isinstance(value, dict) and isinstance(data, dict) and len(value) == len(data):
            return {key: self._project_value(item, dumped) for item, (key, dumped) in zip(value.values(), data.items())}
        return data


#: Marks of text a program wrote for a program: a `pydantic` validation dump (its header, its
#: `[type=...]` tail), a traceback, an object's repr, an exception class by its name (`KeyError:
#: 'token'` — that name, capitalised, is written as code spells it, never as a sentence spells
#: « error »). Such text names fields, classes and files whoever reads the screen never wrote, and
#: a bound it states is this contract's, not theirs.
_INTERNALS = re.compile(r"(?:\d+ )?validation errors? for|\[type=[a-z_]+|Traceback \(most recent call last\)|<[\w.]+ object at 0x"
                        r"|(?-i:\b[A-Z][A-Za-z]*(?:Error|Exception)\b)", re.IGNORECASE)


def internals_from(text: str) -> int | None:
    """Where `text` turns into text written for a program, `None` when it never does.

    What stands before that mark is often a person's own sentence — the line a log opens with, what
    a program was doing — so a reader is told that much and the rest is replaced, never the whole.
    """
    match = _INTERNALS.search(text)
    return None if match is None else match.start()


def internals(text: str) -> bool:
    """Whether `text` reads as written for code rather than for a person: never shown on a screen.

    Each side checks its own words before sending them — a fault of its own making is logged where
    it happened and plain words are sent instead — and checks the words it receives before showing
    them, because the peer that sent them may be a release older than this rule.
    """
    return internals_from(text) is not None


def readable(text: str) -> str:
    """`text` as a screen may show it: what stands before it turns into text written for a program,
    empty when it was all program text (« KeyError: 'token' », a validation dump, a traceback).

    A fault's own words are kept whole where they happened — the PC's log, the server's — and a page
    shows what a person wrote plus the plain sentence its own code holds for that state, never this
    text alone. Both sides apply it: the one producing the words, and the one reading a release older
    than this rule.
    """
    mark = internals_from(text)
    return text if mark is None else text[:mark].strip().rstrip(":;,-\u2014").strip()


def fitted(model: type[BaseModel], field: str, text: str) -> str:
    """`text` cut to the room `model`'s `field` takes on the wire: the contract is the only place
    that length is written, so neither side copies the number beside its own words.

    The room is a bound, not a promise. Text that may grow — a refusal quoting a program, a fault's
    own sentence — is therefore written with what matters FIRST (the one-time fix before the line
    that provoked it), since what does not fit is dropped and the cut ends with an ellipsis. A
    field the contract leaves unbounded takes the text whole.
    """
    bounds = [length for rule in model.model_fields[field].metadata if (length := getattr(rule, "max_length", None)) is not None]
    room = min(bounds, default=len(text))
    return text if len(text) <= room else text[: max(room - 1, 0)].rstrip() + "…"


def _written_out(value: Any) -> Any:
    """A Python-mode dump with each secret's value in place of the secret."""
    if isinstance(value, SecretStr):
        return value.get_secret_value()
    if isinstance(value, dict):
        return {key: _written_out(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_written_out(item) for item in value]
    return value


class WireModel(BaseModel):
    """A contract read from the other side: unknown fields are kept (see module docstring)."""

    #: `defer_build`: a model's validator is built at its first validation, not at import. Some 500 contracts live here and
    #: every galaius process (the CLI, each agent's MCP server, each Stop hook) imports them, most using a handful:
    #: building them all at import was ~0.5 s of CPU per process (`tests/test_wire.py` pins the setting).
    model_config = ConfigDict(extra="allow", frozen=True, defer_build=True)

    #: One contract is built at a time, whichever threads use it first. One lock for all: a contract's build builds those it holds.
    _building: ClassVar[threading.RLock] = threading.RLock()

    @classmethod
    def model_rebuild(cls, *, force: bool = False, raise_errors: bool = True, _parent_namespace_depth: int = 2, _types_namespace: Mapping[str, Any] | None = None) -> bool | None:
        """Pydantic's own, which every first use goes through and which is not safe between threads: a second one took away what the
        first had just built, so a read failed on a missing attribute or came back as a bare `WireModel`. Here the second waits,
        then finds the contract built."""
        with cls._building:
            return super().model_rebuild(force=force, raise_errors=raise_errors, _types_namespace=_types_namespace,
                                         _parent_namespace_depth=_parent_namespace_depth and _parent_namespace_depth + 1)  # this frame

    @model_validator(mode="before")
    @classmethod
    def _derived_again(cls, data: Any) -> Any:
        """A computed field read back (a dump validated again) is derived again from the fields, never kept beside it."""
        computed = cls.__pydantic_computed_fields__
        return {key: value for key, value in data.items() if key not in computed} if computed and isinstance(data, dict) else data

    def model_dump(self, **options: Any) -> dict[str, Any]:
        data = super().model_dump(**options)
        return data if ContractView.active() is None else ContractDump(data, self)

    def revealed(self) -> dict[str, Any]:
        """The JSON body with every secret written out (a JSON dump masks each `SecretStr`): only for
        the one party a secret is delivered to, never logged or stored."""
        return to_jsonable_python(_written_out(self.model_dump()))

    @classmethod
    def projected(cls, data: dict[str, Any]) -> dict[str, Any]:
        """Content a projection of this model's dump must re-derive — a digest sealing the
        fields it covers. None by default."""
        return data


def _constants_required(schema: dict[str, Any], _model: type[Any]) -> None:
    schema["required"] = sorted({*schema.get("required", ()), *(name for name, field in schema.get("properties", {}).items() if "const" in field)})


class Kinded(WireModel):
    """One member of a union discriminated on a constant (`kind`, `code`): every field fixed to one value defaults to it,
    is always written, and is required in its schema (a page narrows the union on it, or reads a fact the member states,
    such as a refusal's `reason`). Read alone, a member takes one without it; read through the union it cannot (no
    tag), so a member kept before it joined a union gets its tag backfilled then."""

    model_config = ConfigDict(json_schema_extra=_constants_required)


#: A refusal's reason type: one `Literal` (or a union of them) its kind narrows to.
ReasonT = TypeVar("ReasonT", bound=str)


class Reasoned(Kinded, Generic[ReasonT]):
    """A member of a union saying WHY in one `reason` of its own type: a kind binds the reasons it can give
    (`AgentDeclined(AgentRefusal[DeclinedCode])`, `NoCandidate(AgentRefusal[Literal["no_candidate"]])`), so a leaf
    carrying its own facts narrows the reason without restating a field, and a union of leaves is discriminated on it."""

    reason: ReasonT


def members(union: Any) -> tuple[Any, ...]:
    """The leaves of a union, nested and annotated ones flattened (`MachineRefusal`: each kind's models); a lone type is its own leaf."""
    if get_origin(union) is Annotated:
        return members(get_args(union)[0])
    return tuple(leaf for arg in get_args(union) for leaf in members(arg)) if get_origin(union) in (Union, UnionType) else (union,)


#: A model provider's id (`openai`, `anthropic`, …), as every cause naming one carries it.
ProviderId = Annotated[str, Field(min_length=1, max_length=40)]


class Cause(Kinded):
    """Why something failed, typed: its page narrows it on `code` and words it from its figures; `message` is the same
    fact in English, for a log, said once per kind (`SAID`, a template over its own fields). `status` is the HTTP status
    a route answers with it."""

    status: ClassVar[int]
    #: Each kind's sentence; read as this base alone (a kind from a newer release), a cause says only that it failed.
    SAID: ClassVar[str] = "it failed"

    @property
    def said(self) -> str:
        return self.SAID.format_map(vars(self))

    @computed_field
    @property
    def message(self) -> str:
        return self.said

    def on_machine(self, name: str | None) -> Self:
        """The same fact, told of a step on the machine named `name` (None: a pooled peer, never named): a cause about the
        machine itself names it; any other stays as it is."""
        return self


class WireRequest(WireModel):
    """A contract only a client authors and sends: an unknown field is refused."""

    model_config = ConfigDict(extra="forbid", frozen=True)
