# End-to-end pipeline map: first token to M1 reply (session_014aP9Y7qk6c2DATkyGHEvbj)
- Dates: 2026-10-27. Origin claude_code_cli, uor-r4. Coverage: newest page only (final report). Casey's ask is referenced ("the resource question Casey asked") but not on the page read.
## Done / results
- Roadmap item PR #3333 (`3fa93b3b9`), then pipeline map PR #3334 (`2e8ef195c`): `docs/model/pipeline-map.md`, 11 stages (data, tokenizer, table, trunk, look-back, long memory, readout, decode loop, training, integer export, serving on the M1), seven fields per stage, every figure labelled measurement/proof/hypothesis/external. Note to Casey on #2028.
- Five biggest gaps, in blocking order (quoted/condensed):
  1. "Nothing carries the prompt into the reply." Reply openings 161-220 of 1,226 without a look-back read; state reaches only ~6 tokens back.
  2. "The decoder used to serve is not the one trained and evaluated." Same checkpoint: served 345 vs evaluated 7,813.
  3. Float model's integer export doesn't match the trained model, and training doesn't repeat: five identical runs scored 745 to 3,845.
  4. Laptop session can't slide its 192-token window; integer runtime has no look-back.
  5. Serving ~5,000-6,000x slower per value read than memory bandwidth allows (estimate; scalar unprofiled code).
- First unit proposed: U2 one decoder, trained with the `voronoi` objective (claude-142 reached 7,906).
- Cost correction forced by review: ~47,000 tok/s/GPU was two runs sharing a GPU; single run 20,000-25,000 tok/s; 1T tokens on 4 GPUs ~116-145 days, $6,200-7,800 (assumes untested scaling across 4 GPUs).
## Decisions: U2 (one decoder) first.
## What failed / where it went wrong (stated): served vs evaluated decoder divergence (345 vs 7,813); non-reproducible training (745-3,845 across identical runs); no prompt-to-reply carry. Inferred: these three gaps show the M1 closed on 30 Oct (D83) measured a next-token table read, not a usable reply path; the map is the first document that says so stage by stage.
## Mechanisms: tokenizer, token table, trunk, look-back read, long memory, readout/decoder (voronoi objective), decode loop, D11/UORLUT01 export, integer serving. Stage 1: uor-r4-code.md, uor-r4-core-docs.md (pipeline map).
