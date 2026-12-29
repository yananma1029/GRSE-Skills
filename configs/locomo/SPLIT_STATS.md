# LoCoMo split statistics

LoCoMo is split by **conversation** with `split_seed=42`, so train, validation and test never
share a conversation. The adversarial questions (category 5) are removed.

Entry point: `LocomoTaskLoader.split_by_conversation(n_train=2, n_val=2, n_test=6, seed=42)`,
called with the `conversation_split` of each config (`[2, 2, 6]` in every LoCoMo config).
The conversations are shuffled after the category filter is applied, so the split depends on
which conversations contain the selected categories:

- Multi-hop, temporal and single-hop: all ten conversations qualify, and these three settings
  share one split.
- Open-domain: conv-30 has no open-domain question. Nine conversations remain, the shuffle gives
  a different split, and the test set holds five conversations (2/2/5).

## Per-category settings (one category per run)

| category | train | val | test | test conversations |
|---|---:|---:|---:|---|
| 1 multi-hop | 58 | 68 | 156 | conv-26, 30, 43, 44, 47, 50 |
| 2 temporal | 82 | 60 | 179 | conv-26, 30, 43, 44, 47, 50 |
| 3 open-domain | 24 | 20 | 52 | conv-26, 41, 42, 47, 50 |
| 4 single-hop | 229 | 159 | 453 | conv-26, 30, 43, 44, 47, 50 |

Train and validation conversations: conv-42, conv-48 and conv-41, conv-49 for multi-hop, temporal
and single-hop; conv-43, conv-48 and conv-44, conv-49 for open-domain.

## Notes

- Open-domain is the smallest category (52 test questions in its own setting), so its F1 varies
  more across runs than the other categories.
- Train covers only two conversations, so a skill library can fit those two speakers' personas
  and style.
- Category 5 (446 adversarial questions) takes part in no split.
