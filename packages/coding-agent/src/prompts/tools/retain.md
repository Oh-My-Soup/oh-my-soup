Store ≥1 fact in long-term memory for future sessions.

Use: durable, reusable knowledge—user preferences, project decisions, architectural choices; anything improving future responses. No ephemeral task state.

{% if globalScope %}`scope: global` stores an item in the shared bank every project recalls; reserve it for cross-project preferences and facts.
{% endif %}Each item MUST be specific, self-contained: who, what, when, why. Batch related facts per call; deduplicated and consolidated.
{% if beliefs %}

For a revisable fact, add `belief`. Reuse the same subject and predicate across observations. Use `condition` for exceptions, not corrections; `sessionOnly` limits applicability, not storage. Set `correction` only when evidence explicitly overturns the prior value. Put the failed prediction, observed cause and fix in `context`.
Set `cardinality` only when known: `state` for a changing setting, `single` for one answer disputed until corrected, `many` for coexisting values. NEVER infer exclusivity from a single example.
`evidencePath` ties a project claim to the current file version. Use a readable, non-sensitive workspace text file ≤1 MiB; no links{% if globalScope %} or global claims{% endif %}.

{"items":[{"content":"Run root tests with bun test.","context":"npm test failed: no test script in package.json. bun test passed.","belief":{"subject":"root project","predicate":"test command","value":"bun test","correction":true,"evidencePath":"package.json"}}]}
{% endif %}
