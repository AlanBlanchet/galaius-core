"""A coding-agent subscription (a vendor login: Claude, Codex, ...) as the web and a PC share it: its
caps, its usage windows, a run's allowance past a cap. The credential itself never crosses the wire:
it stays in the subscription's own folder on the PC that signed it in."""

from datetime import datetime
from typing import Annotated, ClassVar, Generic, Literal, Self
from uuid import UUID

from pydantic import Field, model_validator

from galaius_core.identity.providers import AgentProvider
from galaius_core.wire import Reasoned, ReasonT, WireModel, WireRequest

#: How many subscriptions one account keeps on one PC (all of them a start may offer).
SUBSCRIPTIONS_PER_PC = 8
#: The usage periods a vendor meters a subscription over. A vendor's own token maps onto the nearest
#: (`UsageWindow.nearest`): Claude `seven_day` is `weekly`, Codex `window_minutes: 10080` is `weekly`.
UsageWindowName = Literal["five_hour", "weekly", "monthly", "weekly_fable", "weekly_opus", "weekly_sonnet"]
#: The weekly pools a vendor meters per MODEL FAMILY beside the account's whole week (Claude Code: `seven_day_opus`, `seven_day_sonnet`,
#: `seven_day_overage_included` = its « Fable limit »), as windows of their own: the family's token, per window name. A pool at its
#: end shuts that family on that login only; the account's other windows (`weekly`) say nothing of it.
POOL_WINDOWS: dict[str, str] = {"weekly_fable": "fable", "weekly_opus": "opus", "weekly_sonnet": "sonnet"}
#: What a run does when its subscription reaches a cap: `finish` lets the current turn end and starts
#: no new turn or session on it until the window drops; `cut` stops the run at that reading.
AtCap = Literal["finish", "cut"]


class UsageWindow(WireModel):
    """One usage period of a subscription as its vendor last reported it, on the PC running it."""

    window: UsageWindowName
    #: Share of the period's allowance used (vendor scale 0-100; a vendor past its pool may say more).
    used_percent: float = Field(ge=0)
    resets_at: datetime | None = None
    observed_at: datetime

    MINUTES: ClassVar[dict[UsageWindowName, int]] = {"five_hour": 5 * 60, "weekly": 7 * 24 * 60, "monthly": 30 * 24 * 60,
                                                    **{name: 7 * 24 * 60 for name in POOL_WINDOWS}}

    @property
    def family(self) -> str | None:
        """The model family's token ("fable") when this is a family's own pool (`POOL_WINDOWS`), None for the account's windows."""
        return POOL_WINDOWS.get(self.window)

    @classmethod
    def nearest(cls, minutes: float) -> UsageWindowName:
        """The window whose length is closest to `minutes` (a vendor naming its period by length)."""
        return min((name for name in cls.MINUTES if name not in POOL_WINDOWS), key=lambda name: abs(cls.MINUTES[name] - minutes))


class SubscriptionCap(WireModel):
    """A cap a subscription reached: which window, the reading, the cap, what the run did
    (`at_cap`), and when the window reopens. The server words it (« coupé à 80 % de la semaine »)."""

    window: UsageWindowName
    used_percent: float = Field(ge=0)
    cap_percent: int = Field(ge=1, le=100)
    at_cap: AtCap
    resets_at: datetime | None = None


class SubscriptionAllowance(WireModel):
    """A run's owner letting it go past its subscription's cap on one window (the one it was held or
    cut at), up to `up_to_percent` (the vendor's 100 % stays the ceiling)."""

    window: UsageWindowName
    up_to_percent: int = Field(ge=1, le=100)


class SubscriptionLimits(WireModel):
    """The owner's caps on one subscription, in percent of each window (None: no cap, the vendor's
    own 100 % stays), and what a run does on reaching one."""

    five_hour_percent: int | None = Field(default=None, ge=1, le=100)
    weekly_percent: int | None = Field(default=None, ge=1, le=100)
    at_cap: AtCap = "finish"

    def cap(self, window: UsageWindowName, allowance: SubscriptionAllowance | None = None) -> int | None:
        """The cap in force on `window`; a run's `allowance` raises its own window's cap, never sets one."""
        own = {"five_hour": self.five_hour_percent, "weekly": self.weekly_percent}.get(window)
        return own if own is None or allowance is None or allowance.window != window else max(own, allowance.up_to_percent)

    def reached(self, usage: tuple[UsageWindow, ...], allowance: SubscriptionAllowance | None = None) -> SubscriptionCap | None:
        """The first window of `usage` at or past its cap (the highest share first), else None."""
        for reading in sorted(usage, key=lambda item: item.used_percent, reverse=True):
            if (cap := self.cap(reading.window, allowance)) is not None and reading.used_percent >= cap:
                return SubscriptionCap(window=reading.window, used_percent=reading.used_percent, cap_percent=cap,
                                       at_cap=self.at_cap, resets_at=reading.resets_at)
        return None


#: The most a PC's owner hands someone else on it: agents that read (`read_only`) or also write in the
#: folders it opens (`workspace_write`); never `full_access` (the agent runs as the owner's OS user).
PcLevel = Literal["read_only", "workspace_write"]


class LentPlaces(WireModel):
    """What a PC's owner lent a member there: the agent folders `roots` (by the names the PC answers, `PcGrant.roots`), or
    `every` one the PC opens to agents, said in words, never by an empty list; at most at `level`."""

    roots: tuple[Annotated[str, Field(min_length=1, max_length=240)], ...] = Field(default=(), max_length=32)
    every: bool = False
    level: PcLevel = "read_only"

    @model_validator(mode="after")
    def folders_or_every(self) -> Self:
        if self.every == bool(self.roots):
            raise ValueError("a loan names its folders, or says every one of them")
        return self

    def holds(self, root: str) -> bool:
        """Whether agent folder `root` is lent."""
        return self.every or root in self.roots


class Lent(WireRequest):
    """`lent`: the initiator is a member using a PC lent to him: no CLI login of that PC runs it (its owner's or a
    subscription's); only API-key and local models do. Asked of a runner saying `PcFeature.SUBSCRIPTIONS`."""

    lent: bool = Field(default=False, exclude_if=lambda value: value is False)
    #: What the PC's owner lent him, read by the server from the loan as it is now, never from the caller. Asked of a runner
    #: saying `PcFeature.LENT_PLACES`; a runner refuses a lent request without it (a server that does not say), and opens nothing more.
    lent_places: LentPlaces | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def places_of_a_loan(self) -> Self:
        if self.lent_places is not None and not self.lent:
            raise ValueError("lent_places are a member's on a PC lent to him: only a lent request names them")
        return self

    @property
    def names_subscription(self) -> bool:
        """It asks for a subscription (a session or continued editor conversation, the default login's only, never does)."""
        return False


class SubscriptionUse(Lent):
    """Which subscription a turn or a continued conversation runs on, with the owner's caps on it now (the server's
    record; the PC checks them again before anything starts). Absent: the PC's own default login, as before."""

    subscription_id: UUID | None = Field(default=None, exclude_if=lambda value: value is None)
    limits: SubscriptionLimits | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def limits_of_a_subscription(self) -> Self:
        if self.limits is not None and self.subscription_id is None:
            raise ValueError("limits belong to a subscription: name its subscription_id")
        if self.lent and self.subscription_id is not None:
            raise ValueError("a subscription is never lent: a member's run on a lent PC names none")
        return self

    @property
    def names_subscription(self) -> bool:
        return self.subscription_id is not None


class SubscriptionChoice(WireModel):
    """The subscription a start runs on when its launch walk reaches a candidate of `provider`, with its caps now."""

    provider: AgentProvider
    subscription_id: UUID
    limits: SubscriptionLimits


class SubscriptionChoices(Lent):
    """The starter's own signed-in subscriptions a start may run on, in his order. The launch walk binds each candidate to
    the first of its provider's that is under its caps (read afresh on the PC), passing over a capped one saying so; a
    provider named none runs on the PC's own login; once a candidate starts, the run is pinned to the subscription it
    started on (`RunSubscription`), never two inside one run."""

    subscriptions: tuple[SubscriptionChoice, ...] = Field(default=(), max_length=SUBSCRIPTIONS_PER_PC, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def each_once(self) -> Self:
        if len({choice.subscription_id for choice in self.subscriptions}) != len(self.subscriptions):
            raise ValueError("a start names each subscription once")
        if self.lent and self.subscriptions:
            raise ValueError("a subscription is never lent: a member's run on a lent PC names none")
        return self

    def of(self, provider: str) -> tuple[SubscriptionChoice, ...]:
        """`provider`'s, in his order."""
        return tuple(choice for choice in self.subscriptions if choice.provider == provider)

    @property
    def names_subscription(self) -> bool:
        return bool(self.subscriptions)


#: Why a PC (or the server) refused something about a subscription: at a cap (`cap` says which), a member's run on a lent
#: PC, a subscription it holds no folder of, a turn or child naming another than its run's, a session or continued editor
#: conversation (the default login's only), a turn of a run whose subscription was removed (or is not the sender's).
#: `usage_limit`: the vendor's own usage limit stopped the run and its window has not reopened yet (`resets_at`); `session_missing`:
#: the session to continue elsewhere is not in its subscription's folder; `sign_in_over` the sign-in a code was pasted to
#: ended (or took a code already), `code_invalid` the code is not the whole one its vendor's page shows, `sign_in_busy` its
#: program installs or its sign-in starts: a sign-out waits for either.
SubscriptionDeclinedReason = Literal["lent", "not_signed_in", "pinned_elsewhere", "default_login_only", "subscription_removed", "session_missing",
                                     "sign_in_over", "code_invalid", "sign_in_busy"]


class SubscriptionRefusal(Reasoned[ReasonT], Generic[ReasonT]):
    """A PC's refusal about a subscription, typed: one kind of `MachineRefusal`. Each reason is one leaf carrying only
    its own facts (`SubscriptionDeclined`, `CapReached`, `UsageLimited`), read through `SubscriptionRefusals`."""

    kind: Literal["subscription"] = "subscription"

    @property
    def signed_out(self) -> bool:
        """The PC holds no sign-in of this subscription: a sign-out finds it done already."""
        return False

    @property
    def spent(self) -> bool:
        """No run fits in it now: at the cap he set, or at its vendor's usage limit (signing in again fixes neither)."""
        return False


class SubscriptionDeclined(SubscriptionRefusal[SubscriptionDeclinedReason]):
    """A subscription refusal its reason says whole."""

    @property
    def signed_out(self) -> bool:
        return self.reason == "not_signed_in"


CapReachedReason = Literal["capped"]


class CapReached(SubscriptionRefusal[CapReachedReason]):
    """At a cap of his: the one it reached."""

    reason: CapReachedReason = "capped"
    cap: SubscriptionCap

    @property
    def spent(self) -> bool:
        return True


UsageLimitedReason = Literal["usage_limit"]


class UsageLimited(SubscriptionRefusal[UsageLimitedReason]):
    """The vendor's own usage limit stopped it: when its window reopens (None: the vendor did not say)."""

    reason: UsageLimitedReason = "usage_limit"
    resets_at: datetime | None = Field(default=None, exclude_if=lambda value: value is None)

    @property
    def spent(self) -> bool:
        return True


#: A subscription refusal as data: the leaf its reason names.
SubscriptionRefusals = Annotated[SubscriptionDeclined | CapReached | UsageLimited, Field(discriminator="reason")]


class RunMove(WireRequest):
    """A run of his continues its session on `subscription_id`, another of his own subscriptions of the same provider on
    the same PC, under `limits`; None: on that PC's own login of its CLI (contract A9: the PC carries the session's
    transcript over, never a credential, and pins the run there; no login is signed out). Never between accounts.

    `resume`: the PC resumes it there at once (his « Continuer sur … », the switch at a cap); False: it only moves, and
    its next turn runs there (his pick in a conversation, the switch before a turn). Asked False only of a runner saying
    `PcFeature.RUN_MOVE_WAITS`; from or to the PC's own login only of one saying `PcFeature.RUN_MOVE_LOGIN`."""

    run_id: UUID
    subscription_id: UUID | None
    limits: SubscriptionLimits | None = Field(default=None, exclude_if=lambda value: value is None)
    resume: bool = Field(default=True, exclude_if=lambda value: value)

    @model_validator(mode="after")
    def limits_of_a_subscription(self) -> Self:
        if (self.limits is None) != (self.subscription_id is None):
            raise ValueError("a move to a subscription carries its caps (limits), one to the PC's own login none")
        return self


class RunSubscription(SubscriptionUse):
    """The subscription a run is pinned to, as the PC records and reports it: every turn and child
    runs on it (`lent`: on none of the PC's CLI logins), under `limits`, raised on one window for this
    run only by `allowance`; `capped` is the cap reached while it ran (held between turns at
    `finish`, stopped at `cut`)."""

    allowance: SubscriptionAllowance | None = None
    capped: SubscriptionCap | None = None

    @model_validator(mode="after")
    def pinned_somewhere(self) -> Self:
        if self.subscription_id is None and not self.lent:
            raise ValueError("a run is pinned to a subscription, or lent: a default-login run carries none")
        if self.subscription_id is not None and self.limits is None:
            raise ValueError("a run on a subscription carries its caps (limits; no cap: SubscriptionLimits())")
        if self.lent and (self.allowance is not None or self.capped is not None):
            raise ValueError("a lent run runs on no subscription: it has no cap to reach or go past")
        return self


class RunAllowance(WireRequest):
    """The run's owner lets one run held or cut at its subscription's cap go past it, up to
    `up_to_percent` of the window it was capped on (the vendor's 100 % stays the ceiling); it dies
    with the run."""

    run_id: UUID
    up_to_percent: int = Field(ge=1, le=100)


class LoginIdentity(WireModel):
    """Which vendor login a PC's CLI is signed in to and as whom, as its own status command says: the server tells one
    login from another by `login` (the same vendor account in two folders or on two PCs is one login)."""

    #: Who it is signed in as, as its status command says (an e-mail, an organisation), once signed in.
    account: str = Field(default="", max_length=200)
    #: Which login that is: a digest of the account its status answer names, equal for the same vendor login wherever it
    #: is signed in (the server refuses one login on two accounts); "" when not signed in, or not said (an older PC).
    login: str = Field(default="", pattern=r"^([0-9a-f]{16})?$", exclude_if=lambda value: not value)


class SubscriptionUsage(LoginIdentity):
    """One subscription's last usage reading on a PC, and the login its folder holds now."""

    subscription_id: UUID
    windows: tuple[UsageWindow, ...] = Field(default=(), max_length=8)


class LoginUsage(LoginIdentity):
    """The last usage reading of one program's default login on a PC (the login its owner's own editor
    sessions use, outside any subscription), and which login that is; no window: none now (signed out, not
    installed, a login its vendor meters none for)."""

    provider: AgentProvider
    windows: tuple[UsageWindow, ...] = Field(default=(), max_length=8)


#: Why one (program, login, model) cannot take a turn now: a usage window or a model family's pool read as shut (`limit`, `pool`), the
#: vendor's API overloaded (`overload`), the login signed out (`login_lost`), the vendor refusing this model to this login
#: (`unsupported`), a conversation larger than the model's window (`context`).
ShutReason = Literal["limit", "pool", "overload", "login_lost"]


class ShutEntry(WireModel):
    """One thing that cannot run, with the instant it can be asked again: the unit the model walk reads (owner 2026-11-25 « we select the
    ones under it until we find one »). `model` names a model (`model` set) or every model of one family (`family`, a vendor's pool
    token); neither: every model of the login (a window, a signed-out login). `login` is the id of the subscription it is on its PC
    ("" that PC's own login), never its credentials. `until` is epoch seconds, None for a lost login (no instant brings it back but a sign-in); `count` the refusals in
    a row that earned it."""

    provider: str = Field(max_length=40, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    login: str = Field(default="", max_length=120)
    model: str | None = Field(default=None, max_length=120)
    family: str | None = Field(default=None, max_length=40)
    reason: ShutReason
    until: float | None = Field(default=None, ge=0)
    count: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _one_scope(self) -> Self:
        if self.model is not None and self.family is not None:
            raise ValueError("a shut entry names a model or a family, not both")
        return self


#: What one try of a subscription came to on the PC that ran it (`SubscriptionTried`): it answered (`works`), its vendor refused its
#: login (`login_refused`: expired, revoked), its vendor's usage limit stopped it (`limit_reached`), its program is switched off there
#: (`program_off`: never started), anything else (`failed`: `detail` quotes the program's last line).
TriedOutcome = Literal["works", "login_refused", "limit_reached", "program_off", "failed"]
#: What a try of a subscription came to as every screen shows it (`SubscriptionTry`): the PC's own answer (`TriedOutcome`), one
#: running now (`running`), or why no PC ran it: it is placed only on PCs that are off (`pc_offline`), on none (`not_placed`), on a
#: PC whose Galaius predates the try (`pc_outdated`); a pay-per-use key whose paid-use switch is off, never called (`paid_off`).
TryOutcome = Literal["works", "running", "login_refused", "limit_reached", "pc_offline", "program_off", "not_placed", "pc_outdated", "paid_off", "failed"]
#: The one act in Galaius that fixes a try's outcome: sign it in again (`reconnect`), wait for its reset (`wait`), place it on a PC
#: of his (`place_on`), switch its program on (`program_on`), update that PC's Galaius (`pc_update`), switch paid use on (`paid_on`).
TryFix = Literal["reconnect", "wait", "place_on", "program_on", "pc_update", "paid_on"]
#: The longest vendor line a try keeps (`SubscriptionTried.detail`).
TRY_DETAIL_MAX = 300
#: The fixed prompt every try sends, the same for every provider.
TRY_PROMPT = "Reply with the single word OK."


class SubscriptionTried(WireModel):
    """A PC's answer to one try of a subscription (`AgentTryRequest`): the fixed prompt (`TRY_PROMPT`) sent through it on its cheapest
    model, no tool, no session kept, classified by the same readers as a refused start. `seconds`: prompt sent → first answer token
    (`works` only); `model`: the model it ran on (None: its program's own default, or never started); `resets_at`: when the vendor
    said its limit reopens (`limit_reached`); `detail`: the program's last line, "" when it works."""

    outcome: TriedOutcome
    seconds: float | None = Field(default=None, ge=0)
    model: str | None = Field(default=None, max_length=120)
    resets_at: datetime | None = None
    detail: str = Field(default="", max_length=TRY_DETAIL_MAX)


class SubscriptionTry(WireModel):
    """The last try of one subscription (or pay-per-use key) as the server keeps it and every list returns it (`tried`): its outcome,
    when it came, the PC it ran on or is about (`machine_id`, named `pc` as every screen names it), and the one act that fixes it
    (`fix`, done for PC `fix_machine_id` when it names one)."""

    subscription_id: UUID
    at: datetime
    outcome: TryOutcome
    seconds: float | None = Field(default=None, ge=0)
    machine_id: UUID | None = None
    pc: str = Field(default="", max_length=200)
    resets_at: datetime | None = None
    model: str | None = Field(default=None, max_length=120)
    fix: TryFix | None = None
    fix_machine_id: UUID | None = None
    detail: str = Field(default="", max_length=TRY_DETAIL_MAX)

    #: Each outcome's act, where one fixes it (`place_on` / `program_on` name their PC in `fix_machine_id`).
    FIXES: ClassVar[dict[str, TryFix]] = {"login_refused": "reconnect", "limit_reached": "wait", "pc_offline": "place_on", "program_off": "program_on",
                                          "not_placed": "place_on", "pc_outdated": "pc_update", "paid_off": "paid_on"}

    @classmethod
    def of(cls, subscription_id: UUID, at: datetime, outcome: TryOutcome, *, tried: SubscriptionTried | None = None, machine_id: UUID | None = None,
           pc: str = "", fix_machine_id: UUID | None = None, detail: str = "") -> Self:
        """The try `outcome` (a PC's answer `tried` when one ran it) with its act (`FIXES`; `pc_offline` / `not_placed` with no online
        PC of his to place it on: none)."""
        if tried is not None:
            outcome, detail = tried.outcome, tried.detail
        fix = cls.FIXES.get(outcome)
        if outcome in ("pc_offline", "not_placed") and fix_machine_id is None:
            fix = None
        return cls(subscription_id=subscription_id, at=at, outcome=outcome, machine_id=machine_id, pc=pc, fix=fix,
                   fix_machine_id=fix_machine_id if fix in ("place_on", "program_on") else None, detail=detail[:TRY_DETAIL_MAX],
                   **({} if tried is None else {"seconds": tried.seconds if outcome == "works" else None, "model": tried.model, "resets_at": tried.resets_at}))


class SubscriptionUsageReport(WireModel):
    """What a PC pushes to its server when the usage of a subscription (`usage`) or of a program's default
    login (`logins`) moved (`due`)."""

    type: Literal["subscription_usage"] = "subscription_usage"
    usage: tuple[SubscriptionUsage, ...] = Field(default=(), max_length=64)
    #: One per agent program at most (`AGENT_PROGRAMS`: every provider row that runs agents, its key's included).
    logins: tuple[LoginUsage, ...] = Field(default=(), max_length=64)
    #: What cannot run on this PC now (`ShutEntry`), every one standing: the server merges them per login across the owner's PCs and
    #: draws each agent's model table from them. Sent whole whenever it changed, an empty list included (the last shut ended).
    shut: tuple[ShutEntry, ...] = Field(default=(), max_length=256)

    REPORT_POINTS: ClassVar[float] = 1.0
    REPORT_SECONDS: ClassVar[float] = 60.0

    @classmethod
    def due(cls, usage: tuple[UsageWindow, ...], reported: tuple[UsageWindow, ...], reported_at: datetime | None, now: datetime) -> bool:
        """Whether `usage` goes to the server now, `reported` at `reported_at` last: a window moved `REPORT_POINTS`
        or more, appeared or went, or anything changed and `REPORT_SECONDS` passed since that report."""
        if usage == reported:
            return False
        last = {window.window: window.used_percent for window in reported}
        moved = {window.window for window in usage} != set(last) or any(abs(window.used_percent - last[window.window]) >= cls.REPORT_POINTS for window in usage)
        return moved or reported_at is None or (now - reported_at).total_seconds() >= cls.REPORT_SECONDS
