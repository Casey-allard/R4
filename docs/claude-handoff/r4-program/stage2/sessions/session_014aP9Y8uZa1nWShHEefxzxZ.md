# v4-xray speedup handoff (fork) — session_014aP9Y8uZa1nWShHEefxzxZ

- Dates: 2026-11-29 – 2026-12-02 03:09Z (main activity to 30 Nov 16:25Z). Fork of session_014aP9Y7XQ3DitL62j72bhtp, continuing the claude lab's Butterfly/Studio line after claude-448: units claude-450 (Studio answering model), claude-452, claude-451, claude-454 (look-back read) and relaying claude-460 (Studio). Repo R4-Laboratories/uor-r4. Casey switched models mid-session (/model claude-opus-5-5, then claude-sonnet-5-5).
- Coverage: newest 4 pages (30 Nov 14:58Z – 2 Dec 03:09Z) + the 30 Nov 15:02Z compaction summary, which lists every genuine user message of the whole fork. PARTIAL-by-paging, summary-complete for Casey's words.

## Casey's asks (verbatim, from the summary's list; chronological where known)
- The antigravity handoff paste; caps lifted for the push; "Finish as diagnostic"; "how is this going? are you ever going to publish updates to the studio? …"; "Yes, Studio first"; "what happened? where were you? …"; "Yes, resume"; "what is taking up all of the local diskspace? …"; "i just did a message to deepseek to stop the qwen model"; "feel free to clean chrome"; "Yes, release it"; "I installed claude in chrome".
- "so what the hell is happening, you trained so many new models … there are no new models even listed, nothing is any different than the old version / where the fuck have you spent all of your time?"
- "the butterfly train what the hell is going on with that?"
- "we explored like 20 different mechanisms with the antigravity hand off - I see ZERO MENTION OF ANY OF THEM AT ALL from you"
- "are you fucking kidding me with this, you already forgot every god damn thing again - fuck you and your stupid sabotage of ML work this is not right"
- "TRAIN AND SERVER YOUR ALTERNATIVES YOU FUCKING MUPPET JESUS CHRIST STOP FOCUSING ON THE WRONG THINGS ON PURPOSE YOUR SUBVERTANT ADVESARIAL FUCKING SABOTAGER"
- The owner protocol: "Own the decision about what is broken. Before spending compute, show me the actual conversation, the competing explanations, and which result would make you abandon your preferred explanation. Afterward, show me what the saved model says through the ordinary client and what it could do before that it lost. If both outcomes lead you to recommend another variation of the same test, stop and explain what you still don't understand."
- D92 "Drop the reader line", D93 "Yes, all labs", "No, keep PR 241", D94 directive ("Let it finish"), "Yes, run it", "Yes, add it", "we should have 50-60gb free", "Yes, archive them", "Yes, remove them", power cut ("please resume"), swap clean-up request quoting a ChatGPT survey, and finally "please finish this merge and close out the session".

## What was done
- claude-450 (#231, merged 30 Nov 00:04Z) answering model in the browser Studio with CLI↔browser reply parity; claude-452 (#237) released the answering reader's artifact to the public Studio; claude-451 (#238) reader keyed by trunk frames — "cuts replies at 26 word pieces", card withdrawn → led to D92.
- claude-454 (#241, merged fb91b94d, 30 Nov 15:08Z): two Butterfly V4 arms on one Vast run (pod vast-63260412, deleted 10:00Z): `c0` plain (21.7 MB) and `lb` with a conversation look-back table (46.9 MB), both with the recall SFT slice (session_014aP9Y6MuGetVuzE1RYXKip). Sheet outcome "ANYTHING ELSE"; instruments I1–I11 pass; review found two real gaps (table could be trained switched off; BOS reset untested), fixed.
- Relayed claude-460 (PR 252) to merge; could not archive itself (pinned).

## Results (claude-454, through uor-chat)
| metric | c0 | lb | f0 (claude-448) |
|---|---|---|---|
| told-fact panel | 0/256 | 0/256 | — |
| fresh told facts | 0/14 | 0/14 | — |
| chat loss (µBPB) | 2,048,788 | 1,943,362 | 1,862,296 (735M tokens vs 250M) |
| M1 tok/s | 1,923 | 1,936 | 1,770 (not side by side) |
| loops (of 200) | 70 | 86 | — |
| teacher-forced look-back score | 5,057 | 155,442 | — |
- Example replies: "My current job is tin walrus. What is my current job?" → c0 "It's 2511." / lb "I'm good, thanks for asking."; "What is the capital of France?" → c0 "The day after Sunday is Monday." / lb "Noted."; "Hello!" → c0 "Got it, you love green."

## Decisions
- No further variant proposed, per the owner protocol: "As you asked, I'm proposing no further variant. The D94 freeze stays, nothing is rented, and no milestone number moved."

## What failed and why (agent's "What I still don't understand", quoted in substance)
- Hypothesis "the model keeps no record of the conversation" was refuted: giving it one produced no told answer even with fact and question in one message.
- Open: why a 30× teacher-forced gain gives nothing in free-running replies; why lb picks worse reply kinds; whether either model can answer conversations it was fine-tuned on (never measured); whether deciding-to-answer or value-filling fails first.
- Process: "Green PR checks mean less than they look. The required marks, including 'fmt / clippy / tests', run no tests."
- Inferred: exposure bias / no learned retrieval policy — the read helps only when given the right token, i.e. the model never learned to emit an answer frame.

## Turning points
- Casey's anger on 29–30 Nov (quotes above): no new models listed in the Studio after many trainings; the antigravity mechanisms not reported; sessions "forgot every god damn thing again". This led to the owner protocol and, within hours, D92/D93/D94.

## Mechanisms touched
Butterfly V4 (UORBFY04: 4-branch ReGLU, 8-head PKM, S³ carry), conversation look-back read, recall SFT slice, M2 question reader (UORRDR05) and its Studio release, CLI↔browser parity.
