# What this would need to run in production

This is a portfolio demo on free tiers. It is not enterprise software. The page records what it does, where it would break first, and what a real deployment would change. Figures are as of 2026-12-11.

## Where it stands

| Area | In place | Missing for production |
|---|---|---|
| Retrieval quality | 94 golden questions with intervals, gated on every pull request | Labels reviewed by a person; questions from real users |
| Answer quality | Rule checks and an LLM judge on the dev questions, gated | A judge calibrated against enough human labels (30 of 60 test answers are labelled); a nightly full run |
| Prompt injection | Hardened prompt, tested on 17 attack cases | A defence against false passages in the corpus itself; one attack in each set still succeeds in part |
| Access control | Verified tokens, a separate restricted index, leak tests. Switched off until a provider is configured | A run against a real provider; per-user audit log; document-level permissions instead of one staff role; revocation before token expiry |
| Observability | One log line per question; OpenTelemetry spans ready to export | A collector, dashboards and alerts on error rate, latency and token use |
| Availability | Cold-start screen, BM25 fallback, a probe four times a day | An instance that does not sleep, more than one of them, an uptime target |
| Corpus freshness | Weekly report of upstream changes and broken labels | A routine for applying updates, and someone who owns the labels |
| Data protection | Redacted feedback, no question text in logs, Lab documents kept in memory only (passages go to the model provider when the assistant is asked about one). A Lab session id, which opens its upload, appears in request paths in the host's own logs | A retention policy, a deletion process, a review of what the model and vector providers keep |

## What breaks first

**The model quota.** The generator runs on Groq's free tier: 8,000 tokens a minute and 200,000 a day for `openai/gpt-oss-120b`, shared by the live demo and the evaluations. A question measured 1,316 tokens on average, so about 6 questions a minute and 150 a day. Everything below is far above this ceiling. [Groq's rate-limits page](https://console.groq.com/docs/rate-limits) listed these under the free plan on 2026-12-11. A third-party article reported a cut from 2026-12-14; the page showed no such notice, so check the account's Limits page after that date.

**The single instance.** The free host has 512 MB of memory (about 310 MB in use), sleeps after 15 idle minutes and takes about a minute to wake. Rate limits, the daily cap, Lab documents and the answers that can be rated live in the process's memory, so a restart clears them and a second instance would not share them.

**Threads, much later.** A local load test ran the real app with real dense retrieval and a fake model that waits as long as the real one (`python -m evals.load_test`, results in `evals/results/load-local.json`):

| Questions at once | Answered per second | Total time p50 | p95 |
|---|---|---|---|
| 1 | 0.9 | 1.17 s | 1.19 s |
| 8 | 6.6 | 1.21 s | 1.23 s |
| 32 | 23.2 | 1.35 s | 1.43 s |
| 64 | 27.8 | 1.99 s | 3.13 s |

No request failed. The rise at 64 is consistent with the server's default pool of 40 worker threads, which each streaming answer occupies. This ran on a 16-thread laptop with 128 requests a level. It says nothing about the free host's much smaller CPU share or about network time to the vector store.

## What a real deployment would change, roughly in order

1. A paid model plan with its own quota, separate keys for evaluation and serving, and a spend alarm.
2. An instance that stays up, then two or more, with rate limits and session state moved to a shared store.
3. Single sign-on with the company's identity provider, permissions per document group, and an audit log of who searched what.
4. Traces sent to a collector, with alerts on errors, latency and token use.
5. Human-reviewed golden labels, a calibrated judge, and real questions from users feeding the golden set.
6. Bot protection on the public endpoint, and a security review by someone who did not build it.
7. A written data retention and incident process.

Several of these need accounts, money or a person's judgement, which is why they are not done here.
