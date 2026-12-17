# Resolution devices runtime

Pending previews and plan approval finalize through plain-text `write` calls to virtual `xd://` devices implemented in `packages/coding-agent/src/tools/resolve.ts`:

- `xd://resolve` — apply the pending staged preview; body = a one-sentence reason
- `xd://reject` — discard the pending staged preview; body = a one-sentence reason
- `xd://propose` — submit a plan for approval while plan mode is active; body = the plan slug (`<slug>` for `local://<slug>-plan.md`)
- `xd://report_issue` — the Auto-QA report device, at the `write` tier; body = `<tool>: <concise description>`

These are internal URLs, not filesystem paths. `read xd://resolve`, `read xd://reject`, and `read xd://propose` return a one-line usage hint. Bodies are trimmed plain text, not JSON; the runtime does not enforce sentence count or a nonempty reason. Completed device writes carry `details.xdev` metadata; `writeDeviceDispatch()` exposes the envelope and `resolveDispatchDetails()` extracts apply/discard details from `xdev.inner`.

## Tool-command form (opt-in)

The devices dispatch in front of real tools. `specialToolCommands(session)` returns them: `resolve`, `reject`, `propose`, and `report_issue` when Auto-QA is enabled. With `tools.xdev` off and the opt-in `tools.commands` mount on (default `false`; `tools.xdev` wins when both are set), the same tools are presented as bash commands instead. Each has one required string field, so the command form is:

- `resolve "<reason>"` — apply the pending staged preview
- `reject "<reason>"` — discard the pending staged preview
- `propose "<slug>"` — submit a plan for approval while plan mode is active; the slug matches `local://<slug>-plan.md`
- `report_issue "<tool>: <concise description>"` — the Auto-QA report command, at the `write` tier

A call runs one of these as a `write` to its device, directly (a top-level tool call, matched by its own name), or as a `bash` line whose leading word is the command: `toolCommandCallName(toolCall)` returns that word for a `bash` call, and `isPreviewResolutionToolCall`, `isProposeToolCall`, and `isReportIssueToolCall` apply the rule to a specific device or command. When tool commands are mounted and the `bash` tool is active in a session they run as commands; with neither mount, the same Tool objects are registered as ordinary top-level tools, so the names work either way.

`resolveDispatchDetails(toolName, result)` reads a completed `resolve`/`reject` from whichever surface ran it: a device write is read from `details.xdev.inner`, a direct result carries `ResolveDetails` on `details`, and a `bash` result is searched backwards through its `details.toolCommands` records for the last `execute` dispatch of `resolve`/`reject`, parsed from that record's `inner`. `ResolveDetails` holds `action` (`apply` or `discard`), `reason`, the pending action's `label`, its `sourceToolName`, and any `sourceResultDetails` from the wrapped tool result.

## Preview flows

Preview producers call `queueResolveHandler(...)` with `apply(reason)` and optional `reject(reason)` callbacks. Each preview receives a unique pending-invoker ID in `ToolChoiceQueue`, so stacked previews do not overwrite one another.

When no hard tool-choice directive takes precedence, a pending preview makes `AgentSession.nextToolChoiceDirective()` return a soft requirement:

- `toolName: "write"` in the default `tools.xdev` session, `"bash"` while tool commands are active, else `resolve`
- `satisfies: isPreviewResolutionToolCall`
- under `tools.xdev`, the reminder from `resolve-device-reminder.md`; on the other surfaces:
- `unsatisfiedNotice` from `resolve-unsatisfied.md`: the skipped result for a `bash` call that runs something other than `resolve` or `reject` names the command it ran and says the whole command must be `resolve` or `reject`, with nothing before it
- reminder from `resolve-reminder.md`

The model complies by calling only writes to `xd://resolve` or `xd://reject` in that turn (the `resolve` or `reject` command while tool commands are mounted, or the tool otherwise). A different write, another tool, or a resolution batched with a detour is noncompliant: the calls are skipped and the next turn forces the tool that would run the resolution (`write`, `bash`, else `resolve`). Repeated noncompliance eventually aborts rather than looping indefinitely.

Dispatch selects the in-flight queue invoker first, then the pending-preview head, and invokes its callback through `runResolveInvocation(...)`. `queueResolveHandler(...)` needs a session tool-choice queue; without one, it does not register a preview.

- A successful apply or discard consumes that pending invoker exactly once.
- If apply throws, the same preview is re-registered so the model can reject it or retry after fixing the cause.
- Rejecting with no pending action succeeds with `Nothing to reject; no pending action remains.`
- Resolving with no pending action throws `No pending action to apply — …`.
- An apply callback's ordinary error becomes `ToolError("Apply failed: ...")`; an existing `ToolError` is preserved.

## Plan approval

Plan mode installs a separate proposal handler through `setPlanProposalHandler(...)`.

- Interactive mode hands `PlanApprovalDetails` to the plan-review UI.
- ACP mode runs elicitation/approval and emits mode updates.
- PlanYolo auto-approves and switches to the execution target.

`xd://propose` (or the `propose` command/tool) hands the written slug to the installed plan proposal handler and is valid only while plan mode is active; with no handler it fails with `No plan is awaiting approval — …`. The handler validates that a real plan artifact exists. Slug-based `local://<slug>-plan.md` lookup can fall back to the recorded plan path or discovered plan artifacts; proposal does not rename the file.

Ordinary print mode has no interactive review surface and ignores `plan.defaultOnStartup`; use `--plan-yolo` for the supported headless approval-and-execution flow.

## Keeping `write` available

Because previews and plan approval ride `write` in the default `tools.xdev` session, normal session assembly retains the transport:

- `createTools(...)` auto-appends `write` when a deferrable tool such as `ast_edit` is active and `restrictToolNames` is not set.
- `createAgentSession(...)` ensures registration for deferrable tools, available plan mode, or deferred MCP discovery, subject to the same restriction.
- Active-tool reconciliation retains `write` while mounted devices, deferrable tools, or active plan mode need it. This may be a device-only transport, not a general filesystem-write grant.

Low-level or restricted SDK hosts must explicitly supply the queue and write transport required by their preview flow.

## Command availability

Under the opt-in mount `bash` is the command transport, so the mount decision follows it. With `restrictToolNames` unset, `tools.xdev` off and `tools.commands` enabled, `createTools(...)` registers the special tools and presents them as commands while `bash` is enabled; when `bash` is off, `specialToolApplies(name, { tools, planModeEnabled })` keeps only those with something to act on top-level — `resolve`/`reject` need a deferrable tool, `propose` needs active plan mode, and `report_issue` always applies. `SPECIAL_TOOL_NAMES` is the set of these names.

## Rendering

A device write renders as its `xd://` device card from the `details.xdev` dispatch. The TUI renders each direct tool or command through its own presenter in `packages/coding-agent/src/ui/tools/resolve.tsx`. `resolveToolPresenter` and `rejectToolPresenter` draw a pending `Resolve` line with the `proposed -> resolved` / `proposed -> rejected` badge and the reason, then a framed `Accept` / `Discard` / `Failed` block built from `ResolveDetails` (label, optional source tool badge, reason). `proposePresenter` (`packages/coding-agent/src/ui/tools/propose.tsx`) draws `Propose` with the plan title and then the approval outcome, and `reportIssuePresenter` draws `Report Tool Issue`. A command run inside `bash` draws the same card through its dispatch record: the bash renderer feeds each `details.toolCommands` entry to `renderToolCommandDispatch`, which resolves the tool's own renderer and hands it the dispatch's parsed `args` as the call and `inner` as the result.

## Custom tools

Custom tools stage previews through `pushPendingAction(...)`; the loader forwards them into `queueResolveHandler(...)`. The custom-tool preview API is unchanged except for the model-facing finalization step: follow up with a plain-text write to `xd://resolve` or `xd://reject` (the `resolve` or `reject` command under the opt-in `tools.commands` mount, or the top-level tool when neither is mounted).
