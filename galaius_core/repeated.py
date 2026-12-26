"""An answer read again and again (a computer's list of runs, every few seconds while a page is open) crosses as what changed since the
one its reader holds, never whole again: 2026-12-26, a list of 200 runs was 67 kB compressed each time, most of a phone line's uplink.

The reader names the answer it holds (`Repeated.name`), the sender answers with the way from it to the new one (`Repeated.since`), and
the reader checks what it rebuilt (`Repeated.after`): a sender that no longer has that answer, or a rebuilt one that is not the sender's,
is a whole answer again."""

import hashlib
import json
from typing import Any, ClassVar, Self

from pydantic import Field

from galaius_core.wire import WireModel


class Repeated(WireModel):
    """The way from the answer named `held` to the one named `now`, as `change`:

    - `{}`: the same.
    - `{"v": value}`: another value.
    - `{"d": {key: change}, "x": [key]}`: a mapping, its keys changed or new, and those gone.
    - `{"l": [piece]}`: a list, piece by piece: `[start, count]` of the held one's items, `{"i": index, "c": change}` one of them
      changed, `{"n": [item]}` new ones."""

    held: str = Field(pattern=r"^[0-9a-f]{64}$")
    now: str = Field(pattern=r"^[0-9a-f]{64}$")
    change: dict[str, Any]

    #: The most items one rebuilt answer has: a change naming the same held ones over and over is refused.
    ITEMS_MAX: ClassVar[int] = 200_000
    #: The fields a list's row is known by, the first it has.
    IDENTITIES: ClassVar[tuple[str, ...]] = ("run_id", "id", "name")

    @staticmethod
    def text(answer: Any) -> str:
        """`answer` (plain JSON values) as both sides write it to name it."""
        return json.dumps(answer, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    @classmethod
    def name(cls, answer: Any) -> str:
        return hashlib.sha256(cls.text(answer).encode("utf-8", "surrogatepass")).hexdigest()

    @classmethod
    def since(cls, held: Any, answer: Any) -> Self:
        """The way from `held` to `answer`, both plain JSON values."""
        return cls(held=cls.name(held), now=cls.name(answer), change=cls._change(held, answer) or {})

    def after(self, held: Any) -> Any:
        """The answer this leads to from `held`; ValueError when it does not rebuild the one its sender named."""
        try:
            answer = self._changed(held, self.change, [self.ITEMS_MAX])
        except (KeyError, IndexError, TypeError, RecursionError) as error:
            raise ValueError(f"this change does not apply to the answer held ({type(error).__name__})") from None
        if self.name(answer) != self.now:
            raise ValueError("the answer rebuilt is not the one its sender has")
        return answer

    @classmethod
    def _change(cls, held: Any, now: Any) -> dict[str, Any] | None:
        """None: the same."""
        if isinstance(held, dict) and isinstance(now, dict):
            changed = {key: change for key, value in now.items() if (change := cls._change(held[key], value) if key in held else {"v": value}) is not None}
            gone = [key for key in held if key not in now]
            return ({"d": changed} | ({"x": gone} if gone else {})) if changed or gone else None
        if isinstance(held, list) and isinstance(now, list):
            return cls._list(held, now)
        return None if type(held) is type(now) and held == now else {"v": now}

    @classmethod
    def _list(cls, held: list, now: list) -> dict[str, Any] | None:
        if len(held) == len(now) and all(cls.text(old) == cls.text(new) for old, new in zip(held, now, strict=True)):
            return None
        whole: dict[str, int] = {}
        known: dict[str, int] = {}
        for index, item in enumerate(held):
            whole.setdefault(cls.text(item), index)
            if (identity := cls._identity(item)) is not None:
                known.setdefault(identity, index)
        pieces: list[Any] = []
        for item in now:
            if (index := whole.get(cls.text(item))) is not None:
                last = pieces[-1] if pieces and isinstance(pieces[-1], list) else None
                if last is not None and last[0] + last[1] == index:
                    last[1] += 1
                else:
                    pieces.append([index, 1])
            elif (identity := cls._identity(item)) is not None and (index := known.get(identity)) is not None and (change := cls._change(held[index], item)) is not None:
                pieces.append({"i": index, "c": change})
            elif pieces and isinstance(pieces[-1], dict) and "n" in pieces[-1]:
                pieces[-1]["n"].append(item)
            else:
                pieces.append({"n": [item]})
        return {"l": pieces}

    @classmethod
    def _identity(cls, item: Any) -> str | None:
        """What tells a row of a list from the others."""
        return next((cls.text([key, item[key]]) for key in cls.IDENTITIES if key in item), None) if isinstance(item, dict) else None

    @classmethod
    def _changed(cls, held: Any, change: dict[str, Any], left: list[int]) -> Any:
        if not change:
            return held
        if "v" in change:
            return change["v"]
        if "d" in change:
            if not isinstance(held, dict):
                raise TypeError("no mapping is held there")
            gone = change.get("x", ())
            changed = change["d"]
            kept = {key: value for key, value in held.items() if key not in gone}
            return kept | {key: cls._changed(kept.get(key), value, left) for key, value in changed.items()}
        if not isinstance(held, list):
            raise TypeError("no list is held there")
        items: list[Any] = []
        for piece in change["l"]:
            if isinstance(piece, list):
                start, count = piece
                if not 0 <= start <= start + count <= len(held):
                    raise IndexError(start)
                cls._spend(left, count)
                items += held[start:start + count]
            elif "n" in piece:
                cls._spend(left, len(piece["n"]))
                items += piece["n"]
            else:
                cls._spend(left, 1)
                if not 0 <= piece["i"] < len(held):
                    raise IndexError(piece["i"])
                items.append(cls._changed(held[piece["i"]], piece["c"], left))
        return items

    @classmethod
    def _spend(cls, left: list[int], count: int) -> None:
        left[0] -= count
        if left[0] < 0:
            raise ValueError(f"this change holds more than {cls.ITEMS_MAX:,} items")
