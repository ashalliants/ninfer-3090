# Publishing speed figures

A change that makes any model faster (decode, prefill, TTFT, speculative decoding, batching, load time,
context fit) updates that model's published figures in the same PR, on every card it was measured on (RTX
3090 or Tesla V100).

## Where the figures live

Search for the old figure rather than trusting this list:

- `docs/performance.md`: the model's cells in the lookup tables and its short section. One figure per
  cell, in place of the old one;
- `docs/performance/measurement-log.md`: the dated write-up (method, conditions, ranges, before and
  after), and `docs/tesla-v100.md` for V100 figures;
- `README.md`: only if one of its few headline figures or claims changed;
- the bars in `tools/docs/speed_overview.json`, when the model's everyday one-request figure changed;
- `docs/models.md`, `docs/launchers.md`: context sizes and launcher figures;
- `docs/serving.md`, `docs/cli.md`: when a default or a flag's effect changed;
- the model's page under `docs/maintainer/` (its performance and status sections);
- the model card `model-cards/<repo>/README.md`. Merging to master publishes it to Hugging Face
  (`.github/workflows/publish-model-cards.yml`), so a stale card goes public;
- charts in `docs/assets/`: regenerate them, then run `tools/sync_model_cards.py` so each card's copy
  matches (`--check` runs in CI).

Remove "not supported yet" and limitation wording that the change made false.

## Keep the README and performance page short

They answer "what is this?" and "how fast is it on my card?" for someone who has never seen the
project. Replace a figure; don't add a second one, a "before" value, a date trail or a PR number beside
it. Experiment write-ups, flag lists and caveats go in the measurement log or the model's own page, with
a link. A new model gets one row per table and one short section.

## Reporting the numbers

- Every figure is a real measurement on that card at the claimed scope (serve-level for tok/s claims).
  Never extrapolate, round up, or carry a number across cards or builds.
- Lead with the best clean run: correct output, the fastest valid settings and no thermal throttling.
  Sample `nvidia-smi --query-gpu=clocks_throttle_reasons.active --format=csv` while it runs, and discard
  a run that shows thermal slowdown.
- State its conditions (prompt type, context, flags, power limit), then the typical range or session
  spread.

## Comparing with other engines

Check the other engine's current page first: those figures go stale within weeks. Put a date on every
such claim. A dated claim can stay after others overtake us, if it was true on that date given what they
had published by then. Never write an undated or present-tense "fastest" unless it is true today. The
README and performance page show what we're good at; they don't need to list where others are ahead.
