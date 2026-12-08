"""Every provider a person signs in to in Galaius, as data: `providers.json` beside this module holds one row per
vendor, and adding a vendor is adding a row. A row says how he signs in — a coding-agent CLI's login the platform holds
(`program`), an API key (`api`), or a CLI of its own Galaius does not run yet (`cli`) — and what its terms and limits
are. The sign-in KINDS are the classes below (a device code, a pasted code, an API key); the vendors are data.

Every row runs agents (owner 2026-11-05 « I want to log in with any other provider in Galaius and use them in any projects
on any PCs »): through its own `program`, or — a row whose key reaches a Chat Completions API (`ApiKeyLogin.chat_base`) —
as a KEY PROGRAM (`Provider.key_program`): the one key-route harness (`KEY_HARNESS`) pointed at that API, its key held
like a CLI's token (`key_held`). No vendor has code of its own: its row is the whole of it."""

import json
import re
from collections.abc import Mapping
from functools import cache
from importlib.resources import files
from types import MappingProxyType
from typing import Annotated, Literal, Self, get_args
from urllib.parse import parse_qsl, urlsplit

from pydantic import AfterValidator, Field, field_serializer, model_validator

from galaius_core.wire import WireModel

#: A provider's or a program's id, as every page, the server and a PC write it.
ProviderId = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")]
#: The model APIs a `provider_api` connection speaks, each one adapter on the server; `openai_compatible` is any
#: server speaking OpenAI's Chat Completions at its own base URL.
ModelApi = Literal["openai", "anthropic", "gemini", "fal", "replicate", "roboflow", "mistral", "elevenlabs", "self_hosted", "openai_compatible"]
#: The callback of a sign-in opened on the PC itself: it returns to the program there.
LOCAL_CALLBACK = re.compile(r"^http://localhost:[0-9]{1,5}/callback$")
#: An https address.
HttpsUrl = Annotated[str, Field(pattern=r"^https://[^\s]+$", max_length=512)]


class ProgramSignIn(WireModel):
    """How one program's login is signed in from the web: the page a code is typed at, or the PC's address shown."""

    def code_page(self) -> str | None:
        """The vendor's page he types this page's code at; None: he signs in at the address the PC shows."""
        return None

    def shows(self, address: str, paste: bool) -> bool:
        """`address`, reported by the PC, is exactly this vendor's sign-in and may be shown to him."""
        return False


class DeviceCodeSignIn(ProgramSignIn):
    """The program's login signed in by the code this page shows, entered on the vendor's `page`."""

    flow: Literal["device_code"] = "device_code"
    page: HttpsUrl

    def code_page(self) -> str:
        return self.page


class PasteCodeSignIn(ProgramSignIn):
    """The program's login signed in at an address the PC shows, the code the vendor's `callback` page then shows pasted
    back. Only an address that is exactly the vendor's sign-in is ever shown (`shows`): its host, path, client and scopes."""

    flow: Literal["paste_code"] = "paste_code"
    hosts: frozenset[str]
    path: str
    #: Parameters every sign-in carries with this value.
    fixed: dict[str, str]
    #: Parameters every sign-in carries with its own value (its PKCE challenge, its state).
    own: frozenset[str]
    scopes: frozenset[str]
    #: The callback of an address any browser signs in at: the vendor's page showing the code.
    callback: HttpsUrl

    @field_serializer("hosts", "own", "scopes")
    def _sorted(self, values: frozenset[str]) -> list[str]:
        """A set written in one order, whatever this process hashes strings with."""
        return sorted(values)

    def shows(self, address: str, paste: bool) -> bool:
        """Https on one of `hosts` at `path`, each query parameter once, `fixed` ones equal, every scope one of `scopes`,
        ending on its code page (`paste`) or on the PC (`LOCAL_CALLBACK`): anything a compromised PC could plant to have
        him consent elsewhere is refused."""
        parts = urlsplit(address)
        if (parts.scheme != "https" or parts.hostname not in self.hosts or parts.netloc.lower() != parts.hostname or parts.path != self.path or parts.fragment
                or any(character == "\\" or character.isspace() for character in address)):
            return False
        query = parse_qsl(parts.query, keep_blank_values=True)
        values = dict(query)
        callback = values.get("redirect_uri", "")
        return (len(values) == len(query) and values.keys() == {*self.fixed, *self.own, "scope", "redirect_uri"}
                and all(values[name] == value for name, value in self.fixed.items()) and all(values[name] for name in self.own)
                and set(values["scope"].split()) <= self.scopes and (callback == self.callback if paste else LOCAL_CALLBACK.fullmatch(callback) is not None))


class KeySignIn(ProgramSignIn):
    """A key program's login: the provider's API key he pastes once on the web (`ApiKeyLogin`), nothing shown on a PC."""

    flow: Literal["api_key"] = "api_key"


#: How a CLI's login is signed in from the web.
SignIn = Annotated[DeviceCodeSignIn | PasteCodeSignIn | KeySignIn, Field(discriminator="flow")]


class OnlineSignIn(WireModel):
    """A held login signed in by the platform itself, no PC involved: the vendor's OAuth authorization code with PKCE,
    exchanged at `token` (owner 2026-11-05 « What I want is to be able to place the subscription online on Galaius »). The
    client id and the callback whose page shows the code are its program's `PasteCodeSignIn` (`fixed["client_id"]`,
    `callback`); read from Claude Code 2.1.288's own `setup-token` exchange."""

    #: Where he approves the sign-in.
    authorize: HttpsUrl
    #: Where the code is exchanged for the credential (JSON body: grant, code, verifier, state, client, callback).
    token: HttpsUrl
    scopes: tuple[str, ...] = Field(min_length=1)
    #: The credential's asked lifetime in seconds (Claude Code `setup-token`: one year); None: the vendor's own.
    expires_in: int | None = Field(default=None, ge=60)


class HeldLoginForm(WireModel):
    """How a program's login is held by the platform (signed in ONCE from the web, put on each of the owner's PCs): the
    CLI command that signs in and makes the credential, and where the CLI reads it back on a PC — an environment
    variable (`variable`) or a file in its login folder (`file`), exactly one. A program without one signs in per PC."""

    #: Its CLI's arguments that sign in once and leave the credential to hold (Claude Code `setup-token`: a 1-year token);
    #: None: the credential is an API key pasted on the web (`KeySignIn`), no CLI signs it in.
    command: tuple[str, ...] | None = Field(default=None, min_length=1)
    #: The command needs a terminal (Claude Code's sign-in screens draw only on one).
    terminal: bool = False
    #: The variable its CLI reads the credential from (Claude Code `CLAUDE_CODE_OAUTH_TOKEN`).
    variable: str | None = Field(default=None, pattern=r"^[A-Z][A-Z0-9_]{0,63}$")
    #: The file its CLI keeps the credential in, inside its login folder (Codex `auth.json`).
    file: str | None = Field(default=None, pattern=r"^[A-Za-z0-9._-]{1,64}$")
    #: The credential may be on several PCs at once (a token that never refreshes). False: its CLI refreshes and rotates
    #: it (Codex: « Do not share the same file across concurrent jobs or multiple machines », learn.chatgpt.com
    #: ci-cd-auth, read 2026-11-05): it lives on ONE PC at a time, put on the PC a run starts on only while no other holds it.
    shared: bool = True
    #: Signed in by the platform, never on a PC (`OnlineSignIn`); None: its CLI's `command` signs it in.
    online: OnlineSignIn | None = None

    @model_validator(mode="after")
    def _one_place(self) -> Self:
        if (self.variable is None) == (self.file is None):
            raise ValueError("a held login lives in exactly one of a variable or a file")
        if self.command is None and (self.variable is None or not self.shared or self.online is not None):
            raise ValueError("a pasted key is held in a variable, on any number of PCs, signed in by no one")
        return self


class AgentProgram(WireModel):
    """One coding-agent CLI a PC runs agents through, as the PC, the server and the web all name it: a `Provider`
    row's `program`. Running it on a PC is that PC's adapter for the CLI (`galaius.agents.providers`)."""

    provider: ProviderId
    #: Its product name, on every page listing it (« Claude Code »).
    name: str
    #: Its name inside a sentence (« Claude indisponible jusqu’à 22:01 »).
    short: str
    sign_in: SignIn
    #: What its own terminal session switches login with, None when it has none.
    login_command: str | None = None
    #: How its login is held by the platform (`HeldLoginForm`); None: it signs in on each PC.
    held: HeldLoginForm | None = None

    @model_validator(mode="after")
    def _key_signs_in_by_key(self) -> Self:
        if isinstance(self.sign_in, KeySignIn) != (self.held is not None and self.held.command is None):
            raise ValueError(f"{self.provider}: a program signed in by a pasted key holds exactly that key")
        return self

    @property
    def keyed(self) -> bool:
        """Its login is a provider's API key pasted on the web (a key program, `Provider.key_program`)."""
        return isinstance(self.sign_in, KeySignIn)

    @model_validator(mode="after")
    def _online_from_its_code_page(self) -> Self:
        online = self.held.online if self.held is not None else None
        if online is None:
            return self
        parts = urlsplit(online.authorize)
        if not (isinstance(self.sign_in, PasteCodeSignIn) and "client_id" in self.sign_in.fixed and parts.hostname in self.sign_in.hosts
                and parts.path == self.sign_in.path and not parts.query):
            raise ValueError(f"{self.provider}: an online sign-in is its paste-code sign-in's own page, client id and callback")
        return self

    def online(self) -> tuple[PasteCodeSignIn, OnlineSignIn] | None:
        """Its paste-code sign-in and the platform's own exchange of it, when the platform signs its login in itself."""
        if self.held is None or self.held.online is None or not isinstance(self.sign_in, PasteCodeSignIn):
            return None
        return self.sign_in, self.held.online


class ApiKeyLogin(WireModel):
    """A provider signed in by an API key he pastes once in Galaius: it becomes a `provider_api` connection of his
    workspace (`connection` at `endpoint`), checked with the vendor before it is kept, then usable from any project."""

    flow: Literal["api_key"] = "api_key"
    #: The model API the key's calls speak (`openai_compatible`: Chat Completions at `endpoint`, its version path included).
    connection: ModelApi
    endpoint: HttpsUrl
    #: The vendor's page where he makes a key.
    console: HttpsUrl
    #: A chat model the connection enables at once, the one its first call answers with; None: the key is checked by
    #: listing the vendor's models, which a server of OpenAI's API may list without one (`openai_compatible` names one).
    model: str | None = Field(default=None, min_length=1, max_length=160)
    #: True: a key made at `console` spends the included usage of the row's `plans` (the vendor's docs say so), so joining
    #: with it IS joining his subscription; False: the key is billed per token, apart from any plan.
    plan: bool = False
    #: The vendor's OpenAI-compatible Chat Completions base beside its own API (Gemini's `/v1beta/openai`), when its
    #: `connection` speaks another; an `openai_compatible` key's is `endpoint` itself (`chat_base`).
    chat: HttpsUrl | None = None

    def chat_base(self) -> str | None:
        """Where this key's Chat Completions calls go (an agent's turns on it, `Provider.key_program`); None: it reaches
        no chat API (a voice vendor)."""
        return self.chat or (self.endpoint if self.connection == "openai_compatible" else None)

    @model_validator(mode="after")
    def _checked_by_a_call(self) -> Self:
        if self.connection == "openai_compatible" and self.model is None:
            raise ValueError("an OpenAI-compatible key is checked by one call: name its model")
        return self


#: How much of a provider's allowance a program can read: `readable` (used share and reset, read while it runs: the
#: automatic switch works on it), `partial` (only once reached, in an interactive command, or on the vendor's page),
#: `none` (nothing found).
LimitSignal = Literal["readable", "partial", "none"]
#: What a vendor's terms say of a program driving its CLI with the subscriber's own login.
TermsVerdict = Literal["allowed", "unclear", "forbidden"]


class ProviderCli(WireModel):
    """A provider's own coding-agent CLI on a PC."""

    command: str
    #: What its owner types on the PC to sign it in: a shell command, or the CLI then its own command inside.
    sign_in: str


def key_held(provider: str) -> HeldLoginForm:
    """How key program `provider`'s key is held: in a variable of its own its harness reads (`KEY_HARNESS`), on any number
    of PCs. One per program: a launch walking several programs never hands one's key to another's API."""
    return HeldLoginForm(variable=f"GALAIUS_KEY_{provider.upper()}")

#: The coding-agent CLI every key program runs on: Mistral's Vibe (Apache-2.0), which drives any Chat Completions API by
#: its config (`[[providers]]` api_base, api_key_env_var, api_style « openai »), headless (`-p`), resumable, MCP client.
KEY_HARNESS = "vibe"


class TermsRead(WireModel):
    """A vendor's terms as read: the verdict and where."""

    verdict: TermsVerdict
    url: HttpsUrl


class Provider(WireModel):
    """One vendor a person signs in to: its program's held login, its API key, its own CLI, or several of them.
    Rows live in `providers.json` (`registry`), in the order every page lists them. Their API endpoints, key pages and
    check models were read at each vendor's own docs on 2026-11-05 (OpenRouter's model at its public model list), and
    every endpoint answered a wrong key with its refusal that day (Mistral's plan key page and model: its docs and Vibe CLI
    3.1.0, 2026-11-08); a model a vendor drops reads « provider_refused » on
    the next key until its row names another."""

    id: ProviderId
    #: The vendor, as it names itself.
    label: str
    #: Its plans, as the vendor sells them; None: pay-as-you-go only.
    plans: str | None = None
    program: AgentProgram | None = None
    api: ApiKeyLogin | None = None
    #: A CLI of its own a PC could sign in, Galaius not running it yet.
    cli: ProviderCli | None = None
    limit: LimitSignal = "none"
    #: None: its terms not read.
    terms: TermsRead | None = None

    def key_program(self) -> AgentProgram | None:
        """The agent program its API key runs (`KEY_HARNESS` at `api.chat_base()` on `api.model`), named as the row:
        a row with a program of its own runs that one; None too for a key reaching no chat API."""
        if self.program is not None or self.api is None or self.api.chat_base() is None or self.api.model is None:
            return None
        return AgentProgram(provider=self.id, name=self.label, short=self.label, sign_in=KeySignIn(), held=key_held(self.id))

    def agent_program(self) -> AgentProgram | None:
        """What runs its agents: its own program, else its key's (`key_program`)."""
        return self.program or self.key_program()

    @model_validator(mode="after")
    def _signs_in_somehow(self) -> Self:
        if self.program is None and self.api is None and self.cli is None:
            raise ValueError(f"{self.id}: a provider signs in through a program, an API key or a CLI")
        if self.api is not None and self.api.plan and self.plans is None:
            raise ValueError(f"{self.id}: a key drawing on a plan needs the row's plans")
        return self

    @classmethod
    @cache
    def registry(cls) -> tuple["Provider", ...]:
        """Every row of `providers.json`, ids and program ids each once."""
        rows = tuple(cls.model_validate(row) for row in json.loads(files(__package__).joinpath("providers.json").read_text(encoding="utf-8")))
        for name, ids in (("provider", [row.id for row in rows]), ("program", [program.provider for row in rows if (program := row.agent_program())])):
            if len(ids) != len(set(ids)):
                raise ValueError(f"providers.json lists a {name} id twice")
        return rows

    @classmethod
    def by_id(cls, provider: str) -> "Provider | None":
        return next((row for row in cls.registry() if row.id == provider), None)


#: Every provider, in the order every page lists them.
PROVIDERS: tuple[Provider, ...] = Provider.registry()
#: Each program a PC runs agents through, by its id, in `PROVIDERS` order: each row's own program, else its key's.
AGENT_PROGRAMS: Mapping[str, AgentProgram] = MappingProxyType({program.provider: program for row in PROVIDERS if (program := row.agent_program())})


def _a_program(value: str) -> str:
    if value not in AGENT_PROGRAMS:
        raise ValueError(f"{value!r} is no agent program (one of {', '.join(AGENT_PROGRAMS)})")
    return value


#: The id of a coding-agent CLI a PC runs agents through: one of `AGENT_PROGRAMS`, whatever `providers.json` lists.
AgentProvider = Annotated[ProviderId, AfterValidator(_a_program)]
#: The program a choice nobody made falls to: the first one.
DEFAULT_PROGRAM: str = next(iter(AGENT_PROGRAMS))
#: The model APIs, as a set to test a connection's provider against.
MODEL_APIS: frozenset[str] = frozenset(get_args(ModelApi))


def program_name(provider: str) -> str:
    """`provider`'s product name (« Claude Code »); a provider no program is (an API vendor), as written."""
    return AGENT_PROGRAMS[provider].name if provider in AGENT_PROGRAMS else provider
