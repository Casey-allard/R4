# Working notes: Plan and deliver the R4 web studio (12 Dec 2026)
- Phase 1 (ingest + plan) done, read only. Six subagent notes + plan + index in /mnt/project-files/r4-program/ (00-plan.md, 00-index.md, 01..06).
- Plan published as a Claude Doc "R4 programme plan": https://claude.ai/artifact/GVpnWERmejyzRjrDi5xafP (same text as 00-plan.md).
- GitHub API (issues/PRs) blocked here; uor-r4 open issues were read via Firecrawl scrape (in 01 §8). add_repo push was denied by auto mode; public clones work.
- Wick session (session_014aP9YAosKnH6GsSoHw1MDj) read at 23:27Z: v18.1 Gate 2D.1 done (val BPB 2.160, top-1 42.35%, Rung 3 fails, 10.4-10.7k tok/s 1T on wick); v19 Gate 2E (UORL v8, 6m tier) being launched.
- Older claude.ai project uor-r4 has Sept docs 00-13 (stuck-point review, lab plan, red-team); index read, rest not needed.
- Next: Casey's answers to plan Q1-Q3 (canonical studio/model line; remote models as v1 default; companion binary OK?). Then S0 consolidation, G2 baseline on next wick run, S1 wasm port.
- Clones on session disk only: /home/user/src/{r4,a1,a2,b,c,d,e}.

## 13 Dec: direction changed to full thesis audit (Casey, 00:56Z)
- Pipeline in /mnt/project-files/r4-program/PIPELINE.md; stages 0-5 all done by ~02:05Z.
- stage0 manifests; stage1 18 group files (~550 MECH); stage2 timeline (18 eras, 145 events) + session notes; stage3 ledger (166 canonical, 96 contradictions, 179 results, 70 figure specs, 34 questions); stage4 concept chapters; stage5 site.
- Thesis published as artifact "R4 programme thesis": https://claude.ai/artifact/YJMPZdL1eoT4TsGfr5XmqK (slug fd7781fa-2117-4b93-a46a-9f70e23092b2, version 1797127518-5792). Built from stage5/site/ch/*.md + site/figs/*.svg by /home/user/scripts/stage5/build/build.py (pandoc --katex) into stage5/out; publish copy in /home/user/thesis (session disk). To rebuild: rerun build.py, copy out/ to a folder under /home/user, publish_files with slug + base_version.
- Not visually verified in a browser (no renderer); figures were previewed via cairosvg by builders.
- Gaps: session transcripts mostly read from newest pages only; Drive archive sampled; 54 MECH citations unmapped in chapters.
- Open to Casey (asked 01:4xZ): prime router meaning; was w_rotor meant to train; lead with icosian result?
