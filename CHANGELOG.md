# Changelog

## Unreleased

- `RunResult`, `ResultFile`: what an agent hands over as its last act, a summary for the person (`unclear` refuses what he could not read)
  and its files, each under a name for him.
- `OwnerQuestion.kind`: what a card asks of him, `shown`, `one`, `several` or `approve`; left out on a question that does not say. A new
  question showing pictures says it, and each of its pictures answers or is the one thing to approve. `QuestionAnswer` takes `options` (the
  several he keeps), `none` (none of them) and `text` beside any pick; its two earlier shapes read as before.
- `SettledQuestion.decided`: the answer an agent took in the person's place when it closed its own question, by its place among the question's
  answers; left out when none was. A reader that does not know it reads the question as withdrawn.
- `QuestionOption.picture`: an answer shown as one of its question's files, which the person presses. `OwnerQuestion.more_options` holds the fifth to
  the eighth answer, each with a picture (`answers` reads them all), and `his_taste` marks a question of what the person prefers. A reader
  that knows none of them still reads the question.
- `Lent.lent_places` (`LentPlaces`): a start or a message on a lent computer names the folders and the level its owner lent
  (`PcFeature.LENT_PLACES`).
- `MachineReason` `owner_only`: a step that runs on a machine as its owner was started by someone else. `RunInitiator.pressed_by` names who pressed
  a trigger, when another than the account its run acts for.
- `Account.look`, `AccountUpdate.look` (`AccountLook`): the look an account chose, the same on every device it signs in on; left out until
  one is chosen. A reader takes any name, an update only a known one. `ContractView.carry` takes an older release's partial update whole:
  a field it leaves out as `MISSING` resets nothing.
- `ScreenOffRequest` (`PcFeature.SCREEN_OFF`): a computer's owner turns its screen sharing off from the web, never on; `ScreenOffReason` gains
  `off_from_web`. `ScreenReadiness.off_from_web` and `.icon` say what that computer offers: the off, and the icon that asks there to turn it on.
- `ScriptFoldersRequest`, `ScriptFolderRequest`, `ScriptTextRequest` (`PcFeature.SCRIPT_FOLDERS`): a computer's owner adds or removes one script
  folder from the web and reads a script whole before allowing it; `ScriptPlaceRefusal` says why not.
- `PlaceAcceptRequest`: a computer's owner applies, from the web, the exact changes he read (`PcFeature.PLACE_ACCEPT`); `ReviewRefusal` says why
  nothing was applied. `PlaceReviewRequest.after` reads a long review page by page, `MachinePlaceReview.whole` and `runs_by_itself` say what
  only the computer accepts, `MachineReviewFile.binary` names a file that is not text.
- `OperatorAuditEvent.action` names `machine_script.approved` and `machine_script.withdrawn`: a computer's owner allowed a script to run on it, or took
  that back; `OperatorAuditEvent.script` (`AuditedScript`) names it by its digest and where it was read.
- `Repeated`: an answer read again crosses as what changed since the one its reader holds, checked by digest (`PcFeature.ANSWER_SINCE`).
- `AgentExportRequest.since` (`CopySince`), `PackGrowth`, `WorkspaceArchive.part`: a conversation's copy sends only what its files gained
  since the copy the server holds, in small parts, and goes on when asked again under its transfer (`PcFeature.COPY_GROWS`).
- `OwnerQuestion.files` (`NewsFile`: `key`, `name`, `size`; at most `NEWS_FILES_MAX`): the kept files a news item comes with, left out
  when none. `OwnerQuestion.explanation` (at most `EXPLANATION_MAX` characters): the same news told at length, held to the same words
  as the rest of the card. `OwnerQuestion.brings_more` says whether a news told again comes with a file, or an explanation, the
  earlier one did not have.
- `QuestionOption` ignores a field it does not know, as the `OwnerQuestion` holding it does: a question whose answers carry a field
  a newer release added is read, no longer dropped. `QuestionAnswer` and `QuestionRead`, which only a client sends, are `WireRequest`s
  (an unknown field stays refused).
- A contract (`WireModel`) first used by two threads at once is built once: the second waits for it. Before, that read could fail on a
  missing `__pydantic_core_schema__`, or come back as a bare `WireModel` without its own fields.
- `OwnerQuestion.unclear` refuses a card that tells a time estimate, a day said from today or an hour (« in 3 hours », « soon »,
  « tomorrow », « this week », « à 18h30 »), the words quoted. The time of a meeting, opening hours, an expiry or a bill passes,
  the estimate beside it in the same sentence does not; a deadline (« by Monday », « avant le 28 ») is refused, a plain date or a frequency
  passes, and so does a thing as it stands now (« today's draft », « la version d'aujourd'hui »), never a work on it nor a late one
  (« today's page fix », « today's report is late »). An option's cost is money or what the
  person has to do. `times_told`, `without_times` (both take what the text is `about`) and `asks_time` read the same words in any text.
- `AgentContinueRequest` takes `files` like any message, asked only of a runner saying `PcFeature.EDITOR_FILES`: a file dropped in
  a conversation of the person's editor reaches it as a kept file.
- `DeviceLogout.approved_by`: a computer's sign-out names the account that had allowed it in, so what the computer keeps for that
  account is given back to it alone when it signs in again; left empty for a key no sign-in issued.
- `MachineAgentAnswer.older`: beside `runs` (200 at most), a PC hands on the runs of its conversations the list has no room
  for, a few per answer and at its own pace, so each one's copy can be taken; left out when none.
- `OwnerQuestion.unclear` refuses what is not the person's to answer (`about_our_tests`: the agent's own tests, guards, copies,
  checks), a card in two languages, one longer than 30 words or an answer whose effect is longer than one short line; `language`,
  `same_thing` and `shown` (no « nothing » cost) are read from it. `SettledQuestion`, `QuestionRead` and `QuestionVerdict` carry
  what a conversation already asked and one cold reading of a question.
- `PriceUnknown` (`price_unknown`, 409) joins `PaidUseRefusal` and `PaidUseReason`: a paid call to a model its vendor publishes
  no price for is not sent, since its cost could never reach the month the limit holds.
- `ModelTier` (name + rule) and `AgentCatalogSnapshot.tiers`: an agent whose `criteria` is `@name` (`tier_of`) runs under its
  workspace's tier of that name, so one rule moves every agent pointing to it; a catalog naming a tier it does not carry is refused.
- `UsageWindowName` gains `weekly_fable`, `weekly_opus`, `weekly_sonnet` (`POOL_WINDOWS`, `UsageWindow.family`): a model family's own weekly pool as a window
  beside the account's week; `SubscriptionLimits` never caps it as the week, `UsageWindow.nearest` never picks it.
- `AgentRevision.relations` (`AgentRelation`: caller role or `*`, callers one / many, callees one / per_project / many,
  `max_live`, derived `kind` 1-1 / 1-N / N-1 / N-N) replaces `AgentRevision.instances`: who may call a role and how many
  of its runs answer, every relation of a role keeping the same `callees`; `AgentRelation.answering` picks the relation a
  call runs under (a run of no role reaches `*` only, the person is never refused). `AgentInstances` is `AgentCallees`.
- The package sits at the repository root (`galaius_core/`), no `src/` folder.
- The built-in MCP server's id is `galaius`; script approval digests and the sealed project-secrets key
  derive from `galaius.*` tags (saved script approvals are asked again once).

## 0.45.0 — 2026-10-07

- Renamed: the package is `galaius-core`, imported as `galaius_core`.

## 0.42.0 — 2026-09-13

- Shared trigger configuration snapshots and compare-before-save updates for schedule and webhook block editors.

## 0.41.0 — 2026-09-13

- Editable agent graphs with an explicit Assistant root and revision conflict checks.
- Authoritative prompt heads in verifiable agent catalogs; existing 0.40 catalogs remain readable.
- Resumable conversation summaries and revision-checked message requests.
- Direct HTTP, email and connector workflow tasks, including tool activity without a parent agent.
- Company profiles, establishment lookup, logo uploads and shared release information.

## 0.40.0 — 2026-09-13

- Standalone shared contracts and generated schemas for Galaius clients and services.
