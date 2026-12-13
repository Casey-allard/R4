# The read problem: attention, memory and addressing without softmax

**In brief.** A language model that answers from context has to *read*: form an address from the question, compare it with what it has stored, and pull out the right value. Across eleven months and four codebases the programme built some thirty read mechanisms, and the record converges on one sentence the project wrote about itself on 6 December: "Every address the model had to learn failed; every address that was given worked" [repo:UOR-Foundation/uor-r4 docs/program/TRUNK-SPEC.md:13; L-READ-21]. Its second half holds only for lookups: 7 of the 11 given-address reads passed a fair test, while #969 path attention, the prime-zeta codebook and the six-layer row trunk failed (section 5; Figure D 02). The reason is mathematical, not a bug: every attention weight the charter allowed after 12 October (sparsemax, entmax15, top-k, argmax) has exactly zero score gradient once the read is sharp, and never pushes a wrong candidate down from outside its support (READ-MATH Prop 5.1, machine-checked for sparsemax) [L-READ-21]. The measured consequence is that the models learned to *copy* a told value (Gate 0c, 59/64 novel facts) but never learned to *choose* which of two told values a question asks for (best sealed panel 51/128 against a bar of 52) [L-READ-18]. Two experiments that would bridge the gap — snapping a trained softmax model's query/key blocks to the 600-cell, and training sign keys with a margin loss — were specified and never run [L-READ-27; L-READ-21].

## 1. Why reading is the crux

Most of what a small language model does can be bought cheaply. Count tables of the last two or three tokens are hard to beat at the byte level: in December the Butterfly V4 model trailed a two-token count table by 0.031 bits/byte, and six trained layers on a context-row table lost to no layers at all [L-READ-21; repo:UOR-Foundation/uor-r4 docs/program/TRUNK-SPEC.md E1–E2]. What a table cannot do is answer from the conversation: "My job is in Leeds. My home is in York. Where do I work?" The answer token is not predictable from the last few tokens; it has to be fetched from earlier in the context, and fetched *selectively* — the job fact, not the home fact.

That operation is what a transformer's attention does. Given a query $q$ at the current position and keys $k_j$, values $v_j$ at earlier positions,

$$
\hat v(q) \;=\; \sum_j w_j(q)\, v_j, \qquad w_j = \frac{\exp(\beta\langle q,k_j\rangle)}{\sum_i \exp(\beta\langle q,k_i\rangle)} .
$$

The programme's goal — a language model with no transformer, no softmax and no dense matrix multiply, built on S³→S² Hopf structure and integer serving — meant that this one operation had to be rebuilt from other parts. Everything else (embeddings, FFN, output head) was quantised or replaced with comparatively little drama; the read never was. The project's own diagnosis of the November failure located it precisely: "The replies fail at one position: the reply's first token, where the model has to choose which value in the prompt the question asks for" [repo:UOR-Foundation/uor-r4 docs/loop/tasks/one-model-end-to-end/claude-326/ASSESSMENT.md; L-READ-12].

It helps to separate three jobs that are often lumped together as "memory":

1. **Store** — keep (key, value) bindings. This was never the problem. Exact stores of every kind worked from the first day they were built [L-READ-13; L-READ-24].
2. **Copy** — when the value's location is known, move it into the output. Solved in-model on 30 November (Gate 0c) [L-READ-18].
3. **Choose** — form, from a question worded in a new way, an address that ranks the right binding above the others. This is the part that has to be learned, and it is the part that never worked without a softmax-family gradient.

Figure R 01 shows the distinction on the evaluation the project actually used.

[[fig:read-01]]

## 2. What a read is, mathematically

The project's November–December theory note, READ-MATH, recasts attention as kernel regression, and this framing is the cleanest way to see what the softmax ban did and did not remove [repo:UOR-Foundation/uor-r4 docs/program/READ-MATH.md; L-READ-21].

**Softmax is a Gaussian kernel with a norm prior (Prop 1.2).** Expanding the square,

$$
\exp(\beta\langle q,k\rangle) = \exp\!\big(\tfrac{\beta}{2}\|q\|^2\big)\,\exp\!\big(\tfrac{\beta}{2}\|k\|^2\big)\,\exp\!\big(-\tfrac{\beta}{2}\|q-k\|^2\big).
$$

The first factor cancels in the normalisation. So softmax attention is a Nadaraya–Watson smoother with Gaussian kernel of bandwidth $\beta^{-1/2}$, times a per-key prior $\exp(\beta\|k_j\|^2/2)$. That prior matters: an unnormalised dot-product read prefers long keys regardless of the query. Section 7 shows it deciding answers in the December KV read.

**What the exponential buys is isolation (Prop 1.3).** With score gap $\Delta$ between the gold key and the best distractor among $N$ keys, $w_g \ge 1-(N-1)e^{-\beta\Delta}$.

**For a hard read the kernel shape is irrelevant (Prop 1.4).** If the read returns the top-1 entry, any strictly increasing function of the score returns the same entry; the only thing that matters is $\Delta>0$.

**The lawful weights are the classical compact kernels (Prop 1.5).** With unit-norm query and keys, $\langle q,k_j\rangle = 1-d_j^2/2$ where $d_j=\|q-k_j\|$, and

- sparsemax $w_j=(\beta\langle q,k_j\rangle-\tau)_+ \propto (h^2-d_j^2)_+$ is the **Epanechnikov** kernel;
- entmax15 $\propto (h^2-d_j^2)_+^2$ is the **biweight** kernel;
- top-$k$ with equal weights is the **uniform** kernel with a $k$-nearest-neighbour bandwidth;
- entmax-$\alpha$ is $(1-u^2)_+^{1/(\alpha-1)}$, and $\alpha\to 1$ recovers the Gaussian, i.e. softmax.

The threshold $\tau$ is set by the data so that the weights sum to one: an adaptive bandwidth [repo:UOR-Foundation/uor-r4 docs/program/READ-MATH.md:43-52]. In kernel regression the shape of the kernel changes the error constant by a few percent; bandwidth and metric decide the estimator. READ-MATH's conclusion is therefore pointed: "softmax-free attention is not an approximation problem … The in-house reads did not fail for lack of an exponential" [ibid.:52].

[[fig:read-02]]

The same picture places the December attention used in Hopf-MoE and Gemma QAT. Tsallis-16 sets $w\propto \mathrm{relu}\big(1+(s-\max s)/16\big)^{16}$ [repo:UOR-Foundation/uor-r4 crates/uor-r4-hopf-train/src/model.rs:54-61; L-READ-25]. Since $(1+x/p)^p\to e^x$ and $e^x(1-x^2/2p)\le(1+x/p)^p\le e^x$ on $0\le x\le p$ [READ-MATH §4], at $p=16$ this kernel hugs the Gaussian over the whole range that carries mass: it is a softmax approximant with support "all logits within 16 of the max", which in practice is full support. That is not a criticism of the mechanism; it is the reason it trains (section 3).

Two further results bound what any read can do, independent of its weight function:

- **No free paraphrase (Prop 2.2).** If, given everything the mechanism has observed, an alias is uniformly ambiguous over a set $C$ of keys, no read answers it with probability above $1/|C\cap\text{store}|$. Paraphrase recall must come from the *representation* (shared sub-tokens, context statistics, trained closeness), not from the read arithmetic.
- **The key must span the binding (Prop 2.3).** If the key at a position is a function of the last $w$ tokens only, two value positions with identical $w$-token prefixes but different entities named earlier score equally under every query. A key built from the current token cannot encode which entity a fact is about. This is precisely the "copy heads match the current token, so they cannot make the choice by construction" diagnosis of claude-326 [L-READ-12].
- **Capacity of a fixed state (Thm 3.1).** A memory $S=\sum_j v_j\,\phi(k_j)^\top$ with $\phi(k)\in\mathbb R^m$, read linearly, cannot recall more than $m$ bindings exactly. A bundled hypervector of $n$ bits holds about $n/(4\ln(V/\varepsilon))$ pairs — roughly 91 at $n=4{,}096$ (Prop 3.2) [L-READ-21; L-READ-26].

## 3. The zero-gradient theorem for sharp sparse selectors

If the weight shape does not matter for retrieval, what did the softmax ban remove? The gradient.

**Proposition 5.1 (zero gradient at a sharp pick)** [repo:UOR-Foundation/uor-r4 docs/program/READ-MATH.md:189-197]. Let $z$ be the scores.

- *Sparsemax.* If $z_g-z_j\ge 1$ for all $j\ne g$, then $\mathrm{sparsemax}(z)=e_g$ and the Jacobian is $0$ on the open region where the inequality is strict. In general $\partial p/\partial z = \mathrm{diag}(\mathbf 1_S)-\mathbf 1_S\mathbf 1_S^\top/|S|$ on the support $S$: the score gradient is the loss gradient centred over the support and zero outside it.
- *Entmax15.* The same with threshold 2; its Jacobian $\mathrm{diag}(g)-gg^\top/\sum g$, $g_j=\sqrt{p_j}$, vanishes on a singleton support.
- *Top-k / argmax.* Piecewise constant; gradient zero almost everywhere.

*Proof for sparsemax.* Take $\tau=z_g-1$. Then $(z_j-\tau)_+=(z_j-z_g+1)_+=0$ for $j\ne g$ and the weights sum to one, so this is the unique Euclidean projection onto the simplex. ∎

The sparsemax case is machine-checked for integer fixed-point scores in `formal/ReadMath/Sparsemax.lean`: `sparsemax_threshold_unique` (the threshold is forced), `sparsemax_onehot_of_margin` (the output is one-hot) and `sparsemax_constant_on_margin_region` (it is constant on the margin region) [repo:UOR-Foundation/uor-r4 formal/ReadMath/Sparsemax.lean:60,77,95]. The entmax15 and top-k lines are not machine-checked.

Softmax differs in exactly one respect. Its Jacobian $\mathrm{diag}(p)-pp^\top$ is non-zero on every entry, so on every step every wrong candidate is pushed down a little. The consequence for learning is stated in the note itself: "a read that works receives no gradient through any lawful weight, and a read that does not yet work receives gradient only among the entries it already supports" [READ-MATH:197]. A read that has locked onto the wrong key with margin $\ge 1$ cannot be corrected by the loss at all: the gold key is outside the support and receives nothing.

Figure R 03 makes this concrete. Panel A takes two candidates and sweeps the gap $\Delta=z_g-z_{\text{other}}$: softmax cross-entropy gives a gradient on the gold score everywhere, largest when the read is wrong; sparsemax gives a constant $-1/2$ inside the band $|\Delta|<1$ and exactly zero outside it — including the whole region where the read is wrong; argmax gives zero everywhere; the multiclass hinge $\max(0,\gamma-\Delta)$ gives $-1$ whenever the margin is unmet. Panel B takes a read that is currently wrong (a distractor scores 1.0, the gold 0.8, six others lower) and raises the sharpness $\beta$: softmax keeps pushing all eight scores at every $\beta$; sparsemax's support shrinks from 6 to 2 entries, and at $\beta=5$ — the moment $\beta(z_{\text{top}}-z_g)$ reaches 1 — the gold drops out and the gradient on every score becomes exactly zero [data: site/data/read-03a-two-candidates.csv, read-03b-wrong-read-sharpening.csv, computed from the formulas above].

[[fig:read-03]]

The in-house integer reads sat permanently at the right-hand edge of panel B. Hamming scores $n-2d_H$ differ by at least 2, so an integer sparsemax over them always has singleton support; READ-MATH's own harness design notes that "dividing the scores by n would widen the support and let gradient through, which would not test Prop 5.1" [READ-MATH:294].

**The measurement that preceded the proof.** Three weeks before READ-MATH, the NCQ audit series on the Butterfly V4 KV-read model found that the real gradients of the query and key maps $W_Q, W_K$ were zero on all 22,528 coordinates; integer AdamW moved the weights in 48 of 72 trials and changed the loss in 0 of 72 [repo:UOR-Foundation/uor-r4 docs/program/ARCHITECTURE-GAP-ANALYSIS.md:46; L-READ-19]. The same audits ruled out rounding (a late-rounded i128 adjoint changed gradients and repaired nothing) and showed that forcing the correct coarse cell at the first divergence recovers the full reply [L-READ-19]. Path A's own code comment concedes the point: "top-k and sparsemax are not claimed to possess an exact smooth Jacobian" [L-READ-20]. The gap analysis is careful that the 22,528 count was "measured on the older checkpoint. Whether it holds on the Stage 2 trunk is unconfirmed" [ARCHITECTURE-GAP-ANALYSIS:46]; Prop 5.1 predicts it in general.

**The exit, and why it is close to softmax.** READ-MATH Prop 5.2 shows that the multiclass hinge is cross-entropy at zero temperature:

$$
\max\!\big(0,\gamma+\max_{j\ne g}s_j-s_g\big)\;\le\;\tfrac1\beta\ln\sum_j e^{\beta(s_j-s_g+\gamma\mathbf 1[j\ne g])}\;\le\;\max\!\big(0,\gamma+\max_{j\ne g}s_j-s_g\big)+\tfrac{\ln N}{\beta}.
$$

The hinge needs no exponential; it is non-zero exactly while $\Delta<\gamma$; and its Weston–Watkins sum form puts $+1$ on every violator, restoring the full-support push [READ-MATH:199-207]. For sign codes there is published precedent with no softmax anywhere: Norouzi, Fleet and Salakhutdinov's Hamming-distance triplet hinge (kNN error 1.27% on MNIST with 128 bits) [READ-MATH §5]. The note itself flags that whether "the limit of a banned loss" is lawful under the charter was the owner's call [READ-MATH:16, item 6f].

**The timing.** On 10 October the project measured softmax-free reads at +0.040 (rank read) and +0.259 (Hamming rank) bits/byte worse than softmax, against a 0.01 bar, and wrote "Softmax stays in serving" [L-READ-09]. Two days later D23 banned softmax "anywhere ever no matter what", including log-softmax inside cross-entropy and teachers, until D97 re-allowed it for training on 7 December (56 days) [L-PROCESS-03]. The ban removed the one gradient Prop 5.1 says a learned key needs, and it was adopted against the project's own measurement rather than because of one.

## 4. The read mechanisms, one by one

Every read below is written as a state, an update and a read-out, with what it can hold and for how long. The table summarises; the subsections give the equations and the evidence. "Address" records how the key that selects a binding is formed: **given** (token identity, prime, hash, supplied position), **teacher** (learned only through a softmax teacher or surrogate), or **learned** (from the loss through a hard or sparse selector).

| Read | Dates (2026) | Address | Capacity / horizon | Best fair result | Ledger |
|---|---|---|---|---|---|
| R4-block softmax transformer (#1014/#1017) | Aug–Sep | learned (softmax) | 256-token window, full | attention-off costs 2.677 nats | L-READ-01 |
| #969 S³ path attention over 2I | Aug | given (`token % 120`) | one 2I element, ≈6.9 bits | transfer 0/6 | L-READ-02 |
| Integrated attention A1 | 24 Sep | learned (positive-only) | 4 lanes × 2I, 27.6 bits/position | correct source first 0/28 | L-READ-04 |
| Product-key memory, pointer key, read binding | 9–12 Oct | learned (softmax) | slot table | pointer 19–23/40 vs bar 25 | L-READ-07 |
| Starling → Flock / Route / Relation | Oct–Nov | teacher / learned | k-of-n over 600-cell neighbourhood, K ≤ 8 | recall 0.780 with teacher; Flock-g answer ≤ 0.023 | L-READ-10 |
| One-model reads, V2(a)/V2(b) | 28 Oct–18 Nov | learned (current-token keys) | per-window | 0/256 complete | L-READ-12 |
| Exact stores: sieve, turn memory, pair rows | Sep–Nov | given | 26,450 keys × 8 ids; 187,413 pair rows | removing turn memory: 377–441 → 171–211 exact replies | L-READ-13, -14 |
| M2 readers A / C | Nov | given (token id) | template lookup | 512/512, outside the model | L-READ-16 |
| D94 KV read and pointer copy | 30 Nov–4 Dec | learned (integer sparsemax) | top-8 of context, 64-dim keys | copy 59/64; choose 51/128 best sealed | L-READ-18 |
| NCQ audits | late Nov | (diagnostic) | — | $W_Q,W_K$ gradient 0 on 22,528 coordinates | L-READ-19 |
| Path A in-trunk integer sparsemax | 3 Dec | learned (sparsemax) | 4 heads × top-8, layers 2/4/6/8 | 624‰ vs gate 800‰ | L-READ-20 |
| Clifford object store | 11–12 Dec | given (64-bit hash) | 4,096–8,192 exact slots, no decay | Rung 1 100% (store off 0%) | L-READ-24 |
| R4 spherical-harmonic memory (hmem) | 11–12 Dec | learned (gated linear) | rank ≤ 8 per head; half-life 1.0–88.4 tokens | never recall-tested | L-READ-23 |
| Tsallis-16 attention | Dec | learned (near-softmax) | full context | no held-out evaluation | L-READ-25 |

### 4.1 The R4-block softmax transformer (#1014/#1017): the read that worked

A llama2.c-style causal LM: $d=288$, 6 layers × 6 heads, head width 48 split into 12 quaternion ("R4") blocks with H4 frame transport, RoPE, context 256, vocabulary 4,096, 7,155,360 parameters, ordinary $\mathrm{softmax}(QK^\top/\sqrt d)V$ [repo:UOR-Foundation/uor-r4 archive/r4_softmax_end_to_end_attention_1014_raw.json; L-READ-01]. Switching attention off cost 2.677 nats per token (#1014, 30M tokens): the attention was load-bearing. #1017 reached 1.573 nats/token at about 150M tokens against KN5 + cache at 2.392, but missed an absolute gate of 1.50, and was parked on 1 September; D8 revived it as a teacher on 24 September; D23 banned it as a trainer on 12 October [L-READ-01]. The R4 block structure was "free" only in the trivial sense that orthogonal transport preserves dot products [L-READ-01]. This was the only learned, load-bearing read the programme ever had, and no path distilled its scores into an integer read (section 8).

### 4.2 #969: causal least-cost path attention on S³ over 2I

The state is a group element: $P_{k+1}=P_k\circ\mathrm{route}(x_k)\in 2I$, the 120-element binary icosahedral group. A candidate $c$ is scored by $Q_t(c)=P_t\circ\mathrm{route}(c)$ and
$$
\mathrm{cost}(c)=\min_{K\in\text{retained prefixes}} \big(\text{shell}(K^{-1}Q_t),\ \text{lease age}\big),
$$
where the shell is one of the nine exact angular classes of the 600-cell (coincident to antipodal); ties abstain [repo:UOR-Foundation/uor-r4 archive/local_geometric_attention_969.md; L-READ-02]. It produced order-sensitive, byte-identical decodes on two-unit fixtures, and transferred to 0 of 6 cases beyond them; document placement scored 8.37% against 8.38% for an order-shuffled control [L-READ-02]. The diagnosis is in the archive's own words: token-to-group placement "remains identity-derived" (`token % 120`), so the geometry computes order over labels that carry no learned semantics. Its prime-router ancestor scored candidates by shared-prime count × 100 + cosine and, in serving, compared a routing vector with a content vector — a category error that put self-query at chance (0.4938 percentile) [L-READ-02]. A group-valued path is a good *state*; it becomes a *read* only when the token-to-group map is learned.

### 4.3 Integrated attention A1 (D7)

Four lanes of 2I codes per position (27.6 bits), an exact event tape, prefix-page admission by exact hash, energy ranking, and a sparse head; $q$ and $k$ trained only by cross-entropy toward the other side's hard argmax [L-READ-04]. It reached 9.38–9.53 bits/token, ranked the correct source first 0 of 28 times, and its 64 admitted candidates collapsed to one code (output `:::encherialencherial…`). The design document named four causes: no gradient path from the language loss into selection; positive-only $q\leftrightarrow k$ alignment, whose global minimum is the constant map (VQ index collapse); admission key equal to ranking key, so ties are structural; and about $4.7\times10^4$ token-visits where induction heads need $10^7$–$10^9$ [L-READ-04]. Positive-only alignment is Prop 5.1's twin — nothing pushes wrong candidates down — seen ten weeks before it was named.

### 4.4 Product-key memory, pointer key and read binding (9–12 October)

Three learned reads built in the Laboratories in one week [L-READ-07]:

- product-key memory (two sub-key halves, top-$k$ over their product, after Lample et al.): 19/40 against a 27/40 brief;
- a pointer key $p(v)=(1-g)\,\mathrm{softmax}(z)_v+g\sum_{j:x_j=v}a_j$ with prime-gcd source admission: memory 19–23/40 against a bar of 25 and a control of 22; the learned pointer copied the most recent value — a recency prior, not a question-conditioned choice;
- read binding, an auxiliary loss $-\log(\max_h m^{(h)}_{\text{bound}}+10^{-6})$ on teacher-marked bound positions: wrong-value reads 47 → 30 of 120 over three seeds, a KEEP — on a softmax read.

A fused memory kernel result was retracted when it turned out the kernel was not in the binary [L-READ-07]. The note written at the time — "The mechanism is not the problem; the key and the write are" — was right; the port of these reads to the softmax-free Flock/Relation family was never done after D23. Product-key memory reappeared as eight heads in Butterfly V4 [L-READ-07].

### 4.5 Starling, Flock, Route and Relation

The float *starling* read placed tokens on the 120 vertices of the 600-cell; a query read its own vertex plus 12 neighbours and kept the nearest 7 (a k-of-n read, no softmax), with icosian transport [L-READ-10]. From scratch it sat at chance: "hard selection gives unchosen keys no gradient". A softmax surrogate lifted recall to 0.141; light distillation from a softmax teacher at twice the training budget reached 0.780 on 5 of 5 seeds — a real result, and one that needed the teacher [L-READ-10].

The discrete M1 versions replaced floats with a ternary binder tree (capacity $3^5=243$). Flock ranks nodes by $(d_{L1}(f_n,f_q),\,d_H,\,-\mathrm{last}(n),\,n)$, keeps $K\le 8$, transports each payload $c_n=\mathrm{BFS}[f_n\to f_q](p_n)$, sums and snaps; Relation adds a reranker over five edge types,
$$
r^{(t)}_i = r^{(t-1)}_i + \sum_e g[e,\ell(i)]\sum_{j\in N_e(i)} s^{(t-1)}_j
$$
[repo:UOR-Foundation/uor-r4 docs/mechanisms/flock-read.md, relation-read.md; L-READ-10]. In the V2(b) selection test (claude-386), Flock-g picked the asked fact on 504/512 prompts, yet the answer rate $R_{\text{ask}}$ stayed at 0.000–0.023 against a 0.90 bar: the payload, injected after the last layer and averaged over four picks, had median norm ratio $|p|/|x|=0.026$ and did not change the prediction (claude-387) [L-READ-10; repo:UOR-Foundation/uor-r4 docs/loop/tasks/one-model-end-to-end/claude-386/REPORT.md]. A read can learn *where* and still not matter if what it reads is not routed into the computation. Ledger contradiction C1 records that two Stage 1 sources attribute these numbers to claude-380 and claude-387; the report that contains them is claude-386 [L-READ-10].

### 4.6 One-model reads and V2(a)/V2(b)

The "one model" line (28 October–18 November, 226 runs) trained a float trunk with an XOR/popcount Hamming read keyed on the previous token, Flock payload reads, copy heads keyed on the current token, and question/ask heads, then exported to the D11 integer engine and scored on `m2-fresh256` (two facts told, one asked) [L-READ-12]. Every served configuration scored 0 complete replies and 0 pairs against bars of 104/256 and 52/128; the integer Hamming read diverged from its float form, with a served address margin 670× smaller than float replay [L-READ-12]. The V-roadmap's V0 showed that the facts in the replies that did work came almost entirely from the exact turn table (21/15/16 with it, 1/0/0 without) [L-READ-12]. Prop 2.3 explains the core defect: a key built from the current token cannot encode the question.

### 4.7 Exact stores: prime sieve, turn memory, pair rows, slot memory, readers

The cleanest form of "given addresses work" is divisibility. A clause address is the product of its content primes, $A_c=\prod_{p\in S_c}p$; a query $q$ admits the clause iff $\gcd(q,A_c)>1$, computed by a sorted merge of factor lists; candidates are ranked by shared primes, recency and order [L-READ-13; repo:Casey-allard/lexlean-r4 `R4.DurableMemory`]. With unique primes this is an exact set-membership test (with shared prime pools the gcd read fell to 0.62/0.25) [L-READ-22]. The evidence is uniformly positive and uniformly about the address:

- object-store oracle with the true address: 40/40 current, 20/20 previous, 20/20 abstention, against 0/80 without memory [L-READ-13];
- turn memory (26,450 keys × 8 ids; one hash lookup and one 256-coordinate read per token): removing it drops exact replies from 377–441 to 171–211 of 2,218 [L-READ-13];
- pair rows (187,413 rows of 256 int16 values, one per unordered token pair, addressed by the prime product $p_a p_b$): exact replies 423 → 524 and 409 → 516, at a cost of 19.3 → 116.1 MB; facts stayed at 0–1 of 34 — the rows bought style, not facts [L-READ-14];
- Cl(0,6) slot memory: a tagger forms an address and Clifford binding gives exact unbinding; 40/40 on unseen recombinations against 0/40 for the pair table, and 0/40 when the vocabulary was learned instead — "the parse is doing the work the model cannot yet learn" [L-READ-15];
- M2 reader A: 512/512 complete on `m2-reply512`, keyed by token id and run outside the speaking model; dropped by D92/D93 and frozen as a release artifact [L-READ-16].

Two given-address results failed, and they sharpen the slogan rather than refute it. The prime-zeta codebook (phases $\theta_k=\gamma_k\ln p \bmod 2\pi$ over 512 Riemann zeros) lost to injective nulls (122/173 and 122/179): "zeros buy resolution, not meaning" [L-READ-22]. And six layers on a 2²²-entry context-row table lost to zero layers [L-READ-21]. Given addresses work as *lookups*; they do not supply semantic nearness, and Prop 2.2 says nothing can supply it for free.

### 4.8 The D94 KV read and pointer copy (Gate 0 series)

After D94 (30 November) allowed bounded integer dot products in KV reads, Butterfly V4 (`UORBFY04`) gained a 64-dimensional geometric KV query, an integer dot score, top-8 selection and an exact integer sparsemax in Q15:
$$
k^\star=\max\{k: \mathrm{ONE}+k\,z_{(k)}>\textstyle\sum_{i\le k}z_{(i)}\},\quad \tau=\Big\lfloor\frac{\sum_{i\le k^\star}z_{(i)}-\mathrm{ONE}}{k^\star}\Big\rfloor,\quad p_i=\max(z_i-\tau,0),
$$
with $\sum p\in[\mathrm{ONE},\mathrm{ONE}+k^\star-1]$; because the scores are sorted integers, $z_{(k^\star+1)}\le\tau$, so the support is exactly the first $k^\star$ [repo:UOR-Foundation/uor-r4 crates/uor-r4-native-vector/src/butterfly_kvread.rs:169-197; L-READ-18]. A learned copy gate $g$ mixes a pointer distribution onto the 64 × 64 coarse/fine head; `kv_advance_cursor` steps copy votes along the passage.

Gate 0 failed because the no-KV model already scored 20/20 (the gate measured memorisation); Gate 0b failed; Gate 0c passed [L-READ-18]. Section 7 takes the passing and the failing results apart.

### 4.9 NCQ: the audits that found the zero

The NCQ series (frozen-replay-parity diagnostics on the V4 KV-read model) is an instrument, not a read, but it belongs here because it is where Prop 5.1 was first seen. Besides the zero $W_Q/W_K$ gradient, it found that the first value token was correct 64/64 while the whole value was right 0/64 (source mass full at onset, zero at divergence); that the aggregate gradients opposed on 809 of 1,024 coordinates of the shared coarse output row (a squared-target loss spending credit on calibration inside an already-correct cell); and that the harmful interference came from shared embeddings and the trunk, not from the KV read [L-READ-19]. Its candidate repairs were rejected (`FAIL_INDEPENDENT_TRANSFER`).

### 4.10 Path A: integer sparsemax attention inside the trunk

Path A put four-head causal integer sparsemax self-attention (butterfly $W_q,W_k,W_v$, integer QK-norm, top-8 then sparsemax) at layers 2, 4, 6 and 8 of 10, with backward pass $\partial z_i=\partial p_i-\lfloor\sum_{S}\partial p/|S|\rfloor$ on the support — the discrete form of the sparsemax Jacobian [repo:UOR-Foundation/uor-r4 butterfly_attn.rs:525-528; L-READ-20]. Stage 1 met its bars with GPU, CPU and M1 replay digests equal; after a 300M-token pretrain the Stage 2 probe of whether the last hidden state knows the question scored 624‰ (639/1,024) against a gate of 800‰, above the permuted maximum of 501‰ [L-READ-20]. The query state was detectably but insufficiently question-aware: credit reached only the supported entries, as Prop 5.1 says it must. The gap analysis adds that half of the $W_q/W_k/W_v$ output width received zero gradient and that top-8 picks were no more local than at random initialisation [ARCHITECTURE-GAP-ANALYSIS:47].

### 4.11 The Clifford object store and the R4 rungs

In Casey-allard/R4 (December), slots map a key to (next token, speaker). The key is a full-width SplitMix64 hash over carrier bit-planes, the S³ state, a Cl(0,6) frame and the token id; `recall_exact` scans the slots for exact `sign_code_64` equality and the same speaker (a U(1) phasor), breaking ties by Hopf S² geodesic distance; a recalled token gets +2048 added to its logit [repo:Casey-allard/R4 uor-r4-native/crates/uor-r4-core/src/lib.rs:494-506, model.rs:1742,1797; L-READ-24]. The store holds 4,096–8,192 exact entries with no decay; access is a linear scan, $O(\text{slots})$ per query [contradiction C-16]. Rung 1 recall is 100% at 64 to 4,096 tokens with zero cross-speaker leaks, and 0% with the store off — including on 20-step smoke models [L-READ-24]. That last fact is the problem: Rung 1 measures the hash table, so once implemented it cannot fail and cannot rank models. Exact recall is trivially available as a logit bias; the open question is whether the network knows when to use it.

### 4.12 R4 spherical-harmonic memory: gated linear attention over eight modes

The December R4 model (UORL v2–v8) is the programme's first recurrent associative state with a real update rule. For each block, head $h$ and mode $m<8$, the S³ state's Hopf base point $s\in S^2$ gives the 25 real spherical harmonics $Y(s)$ with $l\le 4$, evaluated in Q15 as polynomials. Scalar keys and queries per mode are $k_m=\mathrm{clamp}\big((w^{sh}_k[h,m]\cdot Y \gg 19)+k_{\text{proj}}[h,m],\pm 256\big)$, likewise $q_m$, with ternary $W_q,W_k$ from v6. The memory is $M_{h,m}\in\mathbb Z^{d_{\text{head}}}$, and in v7/v8 [repo:Casey-allard/R4 uor-r4-native/crates/uor-r4-core/src/model.rs:1048-1072; L-READ-23]:
$$
M_{h,m}\leftarrow \mathrm{clamp}\!\Big(\big((M_{h,m}\lambda_h \gg 8)(256-|k_m|)\big)\gg 8 \;+\; (k_m v)\gg 6,\ \pm 16384\Big),\qquad \mathrm{acc}_h \mathrel{+}= (q_m M_{h,m})\gg 12,
$$
with $v$ the normed input (v7) or a learned ternary projection clamped to $\pm2048$ (v8), and per-head decays $\lambda=[128,176,208,224,236,244,250,254]$ in Q8 [model.rs:36].

Three properties follow directly, all re-derived and checked against the code in the ledger [L-READ-23]:

- **Half-life.** The per-step retention is $a=\lambda(256-|k|)/2^{16}$. With no write, $t_{1/2}=\ln 2/(-\ln(\lambda/256))$ = 1.0, 1.85, 3.34, 5.19, 8.52, 14.4, 29.2 and **88.4 tokens** for the eight heads. After 300 tokens the longest head keeps 9.5% of a binding; every other head keeps under 0.1%. Writes shorten this further: a head writing every step with $|k|=64$ has a half-life of 0.7–2.4 tokens [data: site/data/read-04-sh-heads.csv].
- **Boundedness.** $|M'|\le a|M|+32|k|$ when $|v|\le 2048$, so the invariant bound is $\max_k 32k/(1-a(k))=8{,}192$, reached at $|k|=256$. The code comment "impossible to saturate ±16384" is correct for v7/v8; observed $\max|M|$ was 5,429–6,446. The v6 write $(k x)/16$ can reach 32,768 in one step, which is why v6 sat at the clamp (16,384) at every evaluation; v2–v4 had no $(1-\lambda)$ factor at all (DC gain up to 256×) and saturated by $t\approx 32$ [L-READ-23].
- **Capacity.** Each head's state is $\sum_t(\text{decay})\,k_t v_t^\top$ with $k_t\in\mathbb Z^8$: a rank-$\le 8$ linear memory, so by Thm 3.1 at most 8 exactly recallable bindings per head (512 across 8 heads × 8 blocks), within about 88 tokens.

The code calls this a "gated delta rule". It is not one. DeltaNet updates $S\leftarrow S(I-\beta kk^\top)+\beta v k^\top$, subtracting the memory's current prediction along $k$ (a rank-1 projection erase that can overwrite a key). R4 multiplies each mode's row by the scalar $(256-|k_m|)/256$ and adds $k_m v$: a data-dependent diagonal forget gate of the gated-linear-attention / Mamba-2 family, in which nothing is subtracted and modes never interfere (ledger contradiction C6) [L-READ-23; L-READ-28]. As arithmetic the memory is sound: zero float, zero softmax, bounded. As a read it is untested: there was no memory-on versus memory-off ablation at equal data and no recall test of the learned memory (Rung 1 tests the Clifford store) [L-READ-23]. Its basis is evaluated at the Hopf base point of a state that is not itself trained toward retrieval, and an earlier backward pass had a sign error on odd modes ("gradient ascent on 50% of SH modes", v9) [L-READ-23].

[[fig:read-04]]

### 4.13 Tsallis-16 attention

Hopf-MoE (403M total, about 91.5M active) and the Gemma-4 E4B QAT conversion use float $Q,K,V$ with $w\propto\mathrm{relu}(1+(s-\max s)/16)^{16}$ and a fused CUDA kernel with exact backward (8.0 against 24.4 ms/layer) [repo:UOR-Foundation/uor-r4 crates/uor-r4-hopf-train/src/model.rs:54-61; L-READ-25]. Its Jacobian is non-zero on every key within 16 logits of the maximum, so it escapes Prop 5.1 by being nearly softmax (Figure R 02). Evidence so far is a smoke test with no held-out evaluation, and 6/8 probes on Gemma QAT after review caught a causal-mask leak in the kernel [L-READ-25]. "Zero softmax" is literally true; "not softmax-like" is not.

## 5. Every address the model had to learn failed

Figure R 05 sorts the mechanisms by how their address was formed and plots their fair-test outcome. A fair test here means a learned read against a matched control or ablation, on data the read was not tuned on [L-READ-21, ledger §4].

[[fig:read-05]]

The pattern is close to a partition:

- **Given addresses** pass whenever the job is lookup: object-store oracle 80/80, turn memory, pair rows, slot memory 40/40, probe addressing (served recall 14.1% → 93.1% with 2,560 instead of 8,192 comparisons, for near-copy queries), reader A, Clifford store [L-READ-08; L-READ-13–16; L-READ-24]. They fail when asked for meaning (prime-zeta P8, the row trunk) [L-READ-21; L-READ-22].
- **Teacher-trained addresses** pass or partly pass: #1014 softmax attention, read binding on a softmax read, starling through a softmax teacher [L-READ-01; L-READ-07; L-READ-10].
- **Learned addresses through a hard or sparse selector** fail: A1 0/28, AERM triggers 0/826 held-out, pointer key 19–23/40, rank reads +0.04/+0.26 bits/byte, one-model reads 0/256, Flock-g answer ≤ 0.023, KV read best sealed 51/128, Path A 624‰ [L-READ-04; L-READ-06; L-READ-07; L-READ-09; L-READ-10; L-READ-12; L-READ-18; L-READ-20]. D20's geometric MQAR read is the instructive near-miss: 0.0073, 0.9995 and 1.0000 on three seeds against 0.253 for matched attention — it can solve the task perfectly, but one seed in three collapses, the signature of a hard selector with no full-support gradient [L-READ-03].

The one learned-sparsemax pass, Gate 0c, is a copy with a single candidate value in the passage — the case in which choosing is not required (section 7). The slogan the project wrote, "every address the model had to learn failed; every address that was given worked" [TRUNK-SPEC.md:13], is therefore accurate in its first half and slightly too generous in its second: given addresses worked as stores and pointers, never as a source of paraphrase.

## 6. What passed a fair test

Only three classes of read ever passed a fair test [L-READ-21, ledger §4]:

1. **Softmax attention** — #1014 load-bearing at 2.677 nats; read binding on a softmax read (47 → 30 wrong of 120).
2. **Reads whose address was given** — exact stores, sieve, turn memory, pair rows, probe addressing for near-copy queries, and pointer copy once the source was located.
3. **Starling, through a softmax teacher** — recall 0.780 on 5/5 seeds, at twice the budget.

No read with a learned address and no softmax-family gradient passed. MQAR, the standard probe for exactly this capability, reproduced the published 99.17% in its stock Zoology cell in August, was used once as a matched comparison (D20, 6 October), and was then removed with all transformer comparisons by D28 (13 October); it was never rerun on V4 or Path A [L-READ-03; L-PROCESS-11].

## 7. Copying versus choosing

**Copying was solved.** Gate 0c (claude-459, 30 November) trained the integer pointer on 1,652 passages, each with a different random word in one of 16 "any-word" templates (password, label, boat name …), and tested on 32 passage pairs with 64 unseen words. The trained model answered 59/64 exactly; the no-KV model and the same model with the copy gate switched off answered 0/64. The five misses copied the right word and ended the sentence early. The read put 32,630 of 32,768 (99.6%) of its mass on the value at the fact step [repo:UOR-Foundation/uor-r4 docs/loop/tasks/end-to-end-integration/claude-459/REPORT.md:7-14,58,75]. The report itself records the limit: "The gate is not selective" — mean $g$ was 24,784 at fact steps and 20,921 at frame steps, so the model leaned on the pointer for most of every reply [ibid.:14]. Each passage held one candidate value; nothing had to be chosen. (The Stage 2 timeline's "novel 0/64" refers to the controls, not the trained model.)

**Choosing was never achieved.** On `m2-fresh256`, where two facts are told and one is asked, the advancing-copy model (claude-466) completed 85/256 replies and 0/128 pairs: 85 copied the asked fact, 82 copied the other one, 89 copied neither, and the role-swapped control scored 79/256 [repo:UOR-Foundation/uor-r4 docs/loop/tasks/end-to-end-integration/claude-466/REPORT.md:1,9-15]. That is the output of a reader that copies one of the two told values regardless of the question. Two causes were isolated. First, "the pretrained trunk does not separate job from home at the query position" (claude-479). Second, the unnormalised dot read carries Prop 1.2's norm prior: with raw keys the job key won on 21 of 365 failing job rows; equalising key lengths raised that to 85, while on the other 280 "the query's direction points closer to the home key" [repo:UOR-Foundation/uor-r4 docs/loop/tasks/end-to-end-integration/claude-480/REPORT.md:8-10]. The flips came from wordings sharing "job" or "work"; "occupation", "trade" and "line of work" flipped 0–2 rows each [ibid.:14] — Prop 2.2 in miniature.

**Dev versus blind.** Figure R 06 shows what happened when the KV read was tuned against its development panel. The claude-468 checkpoint scored 105/128 pairs on the development panel; on the first sealed blind panel it scored 51 against a bar of 52. Four more checkpoints scored 15, 22, 7 and 21 sealed (60, 56 and 72 on development; the last recorded none); every no-KV, no-memory and ablated control scored 0 [L-READ-18; repo:UOR-Foundation/uor-r4 docs/loop/tasks/*/claude-468…484/REPORT.md; data: site/data/read-06-devblind.csv]. The development panel had been relabelled after reading, and 55 of 128 pairs gave both questions the same value [L-READ-18]. The contradictions register [contradiction N-08] notes that the intermediate development scores must not be mixed into the sealed series.

[[fig:read-06]]

## 8. The untested bridge

Two experiments would test, directly, whether the programme's geometry can carry a read. Both were specified and neither was run.

**Snapping a trained softmax model's q/k to the 600-cell (D8 Rung 0.5).** With heads split into quaternion blocks,
$$
\langle q,k\rangle=\sum_b \|q_b\|\,\|k_b\|\,\mathrm{Re}\big(\hat q_b^{-1}\hat k_b\big).
$$
Snapping each unit block to the nearest of the 120 roots of 2I and each norm to a few bits turns the inner product into a class lookup: $\hat q_b^{-1}\hat k_b$ is again in 2I, and its real part takes only nine values ($1,\varphi/2,\tfrac12,1/(2\varphi),0,\dots,-1$, the nine shells of 12, 20, 12, 30, … vertices around any vertex), so
$$
\mathrm{score}=\sum_{b=1}^{12}\mathrm{LUT}\big[\|q_b\|,\|k_b\|\big]\cdot c\big(\mathrm{class}(\hat q_b^{-1}\hat k_b)\big),
$$
an integer lookup-and-accumulate attention kernel inherited from a trained softmax model [L-READ-27; L-GEOMETRY-20]. On isotropic unit blocks the 600-cell quantiser's mean squared error is 0.0705 against 0.0720 for k-means with 120 centroids and 0.105 for random points; on Gaussian blocks k-means wins. The D5 contest on project keys gave recall@1 0.9696 (600-cell arm) against 0.9813 (k-means-120), judged "confounded by magnitude" [L-READ-27]. It was never run on #1017's query and key blocks, the one trained attention that was load-bearing. This is where the Hopf/S³ data structure would meet integer attention and QAT, and it is the most important untested read in the record.

**Hinge-trained sign keys (READ-MATH harness H-C).** One integer vector $u(t)$ per token, code $\mathrm{sign}(u(t))$, $n=256$, trained by the perceptron form of the Weston–Watkins hinge on the free pointer label $P_t=\{j:x_{j+1}=x_{t+1}\}$: for a violating triple, $u(a)\mathrel{+}=c(k)-c(k')$, $u(k)\mathrel{+}=c(a)$, $u(k')\mathrel{-}=c(a)$. Arm Z, the control, trains the same codes only through an integer sparsemax read with raw scores $n-2d_H$ — exactly the regime Prop 5.1 says is dead [READ-MATH:216,293-296]. The note pre-registers both outcomes: if arm H fails on seen aliases, trained sign keys do not train in this integer form; if arm Z learns, "Prop 5.1 does not describe the in-house failure and the diagnosis in this page is wrong". The "train on angle, serve on bits" bound then carries an angular margin $\theta_1<\theta_2$ to $n$ sign bits with error at most $(N-1)\exp(-n(\theta_2-\theta_1)^2/2\pi^2)$ [READ-MATH:216]. The 6 December stop order ("no model training until the read mechanism works in-model") halted the line before H-C ran [L-READ-21].

[[fig:read-07]]

The published working recipe for a fixed-size recurrent read — matrix-valued state, delta-rule (projection) update, keys trained with a full-support gradient, as in Gated DeltaNet, RWKV-7 and xLSTM — was cited in September and never implemented as specified [L-READ-28]. R4's harmonic memory is the nearest analogue, and it is diagonal-gated, not delta.

## Key takeaways

- Reading — choosing which stored value a question asks for — is the capability that separates a language model from a count table, and it is the one capability the programme never obtained in-model without softmax [L-READ-12; L-READ-21].
- The cause is a theorem, not a bug: sparsemax, entmax15 and top-k have zero score gradient once the pick is sharp and give nothing to candidates outside the support (Prop 5.1, Lean-checked for sparsemax); the NCQ audits had measured it as zero $W_Q/W_K$ gradient on 22,528 coordinates [L-READ-19; L-READ-21].
- Every read that passed a fair test had either a given address (stores, sieve, turn memory, pair rows, Clifford store) or a softmax-family gradient (#1014, read binding, starling via teacher). Given addresses supply lookup, never paraphrase [L-READ-13; L-READ-22].
- Copying was solved (Gate 0c 59/64 novel one-word facts, controls 0/64); choosing was not (85 asked / 82 other / 89 neither; sealed pairs 51, 15, 22, 7, 21 of 128 against a bar of 52 after a 105/128 development score) [L-READ-18].
- The softmax ban came two days after the project measured softmax-free reads at +0.04 to +0.26 bits/byte, and removed the gradient a learned key needs until D97 [L-READ-09; L-PROCESS-03].
- R4's harmonic memory is sound bounded arithmetic — gated linear attention over eight SH modes, rank ≤ 8 per head, half-life ≤ 88 tokens — but it is not a delta rule and has never been ablated or recall-tested [L-READ-23].
- Tsallis-16 trains because it is nearly softmax; it should be described that way [L-READ-25].
- The two bridging experiments — 600-cell snap of #1017's q/k, and hinge-trained sign keys — are small, specified, and decisive [L-READ-21; L-READ-27].

## Open questions for Casey

1. Was D23 meant to cover training-time teachers and losses, or only serving? Every learned read that worked needed one, and D97 now allows it — is a softmax-trained, integer-served read (Rung 0.5) the intended R4 path?
2. Was the 600-cell snap of #1017's q/k ever run anywhere (Drive, wick)? If not, should it be the first R4 read experiment, with MQAR restored as its gate?
3. Is the 88-token half-life of R4's harmonic memory intended (a short cache, with the Clifford store for long range), or should the longest head approach $\lambda=255$–256 with a true projection erase?
4. Is the hinge (Prop 5.2, the zero-temperature limit of cross-entropy) lawful under the charter, so that H-C can run on integer sign keys?
5. For the thesis, should the Clifford store's Rung 1 be replaced by a failable recall test of the network itself — for example, recall with the +2048 bias removed, or a test that requires choosing between two stored values?
