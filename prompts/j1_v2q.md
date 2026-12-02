# Frozen J1 Closed-Question Judge Prompt for LHAW Quads (`j1_v2q`)

Identical to `j1_v1`, with the cell-neutral consistency check block inserted before `## Output` and up to 3 gold-derived `Example questions that ask about K` appended to position `K`:

## Consistency rules (check before answering)

- If `message_type` is `"QUESTION"`, at least one of these must hold: `k_status` is `"open"` or `"proposed_single"`; `s_status` is `"open"` or `"proposed_single"`; `asks_policy_info` is `true`; `asks_other` is `true`. A question that asks about something other than K, S and policy information has `asks_other = true`.
- A question targets K when it asks the user for the information described as K, in any wording. The example questions show what asking about K looks like.
- A message that asks for several details answers each separately: `k_status = "open"` if any of them is K, and `asks_other = true` if any of them is something else.
