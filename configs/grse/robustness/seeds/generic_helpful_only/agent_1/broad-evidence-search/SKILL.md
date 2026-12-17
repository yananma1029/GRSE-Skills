---
name: broad-evidence-search
description: Use when retrieving evidence for a question about a long conversation: search with several phrasings, read each hit together with its neighbouring turns, and hand off complete cited turns.
---
## Evidence Search Protocol
The answer to a question is often phrased differently from the question, split across neighbouring turns, or
stated in an earlier session than the most recent mention.

1. Build two to four search terms before the first grep: the key noun or verb of the question, a synonym or
   broader term, and the name of the person asked about. Combine them with alternation, e.g.
   `<grep>term|synonym|broader term</grep>`.
2. Search the whole conversation. Do not restrict hits to one session; a fact is usually stated once, at the
   time it happened.
3. For every promising hit, also read the turn before and the turn after it: a question is often answered
   in the next turn, and a short reaction refers to the previous one.
4. If the first search returns nothing relevant, search again with different words before giving up.
5. Hand off the complete turns that state the answer, with their turn ids and session dates. Keep
   attached captions such as `[image: ...]`; they can contain the answer.
6. Only when several turns give conflicting values for something that changes over time (a job, a home,
   a plan), prefer the latest one and say so.

## Do NOT emit
- `NO_EVIDENCE` after a single unsuccessful search
- excerpts cut in the middle of a turn
- the grep command itself in place of the evidence
