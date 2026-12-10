import type { Metadata } from "next";
import Link from "next/link";
import summary from "@/data/evals-summary.json";
import { deltaVerdict, fmtDelta, fmtInterval, retrievalRows, type Interval, type Metrics } from "@/lib/evals";
import { IntervalChart } from "@/components/IntervalChart";
import styles from "./evals.module.css";

export const metadata: Metadata = {
  title: "Evaluation results · Ask the FastAPI docs",
  description: "Retrieval results, model bake-off, answer judge and CI gate behind the FastAPI docs demo.",
};

const REPO = "https://github.com/beherarajesh90/rag-eval-gate";

const RUNTIME_LABEL: Record<string, string> = {
  "cpu-1-thread": "laptop CPU, 1 thread",
  "ollama-gpu": "laptop GPU, Ollama",
};

const STAGE_TITLE: Record<string, string> = {
  dense: "Dense embedding model",
  sparse: "Sparse (keyword) model",
  fusion: "Dense alone or fused with sparse",
  rerank: "Reranker",
};

const METRIC_LABEL: Record<string, string> = {
  answered: "Answerable questions answered",
  gold_in_context: "Correct section given to the model",
  cites_gold: "Correct section cited",
  valid_citations: "Citations point at given passages",
  abstained: "Unanswerable questions refused",
  correct: "Answer correct (judge)",
};

type BakeoffRow = {
  name: string;
  status: string;
  reason?: string;
  "recall@4"?: Interval;
  vs_winner?: Interval;
  latency_p50_ms?: number;
  runtime?: string;
};

function Verdict({ d }: { d: Interval }) {
  const v = deltaVerdict(d);
  return (
    <span className={v === "not separated" ? styles.muted : v === "better" ? styles.better : styles.worse}>{v}</span>
  );
}

export default function EvalsPage() {
  const test = summary.retrieval.test;
  const rows = retrievalRows(test.systems as Record<string, Metrics>, summary.served_system);
  const confirm = summary.bakeoff.confirm;
  const multiHop = test.multi_hop;
  const judge = summary.judge;
  const gate = summary.gate;
  const demo = gate.demo;

  return (
    <main className={styles.main}>
      <header>
        <p className={styles.back}>
          <Link href="/">← Ask a question</Link>
        </p>
        <h1>Evaluation results</h1>
        <p className={styles.lead}>
          How well the demo finds the right part of the FastAPI docs, measured on questions with known answers. Each
          number is a mean with its 95% bootstrap interval in brackets. A difference between two systems counts only
          when its paired interval leaves out zero; otherwise it is marked <em>not separated</em>.
        </p>
        <p className={styles.note}>
          Live retrieval: {summary.served_label}. These numbers come from the commit this site was built from.
        </p>
      </header>

      <section>
        <h2>Retrieval on held-out test questions</h2>
        <p className={styles.note}>
          {test.n} test questions, never used to pick a system. recall@4: share of questions with a correct section in
          the top 4 results (the answer model sees 4).
        </p>
        <div className={styles.charts}>
          {(["recall@4", "mrr@10"] as const).map((metric) => (
            <IntervalChart
              key={metric}
              title={`${metric}, mean with 95% interval`}
              rows={rows.map((r) => ({ label: r.label, value: r.metrics[metric], emphasis: r.served }))}
            />
          ))}
        </div>
        <div className={styles.scroll}>
          <table className={styles.table}>
            <thead>
              <tr>
                <th>System</th>
                <th>recall@4</th>
                <th>MRR@10</th>
                <th>nDCG@10</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.label} className={r.served ? styles.served : undefined}>
                  <td>{r.label}</td>
                  <td>{fmtInterval(r.metrics["recall@4"])}</td>
                  <td>{fmtInterval(r.metrics["mrr@10"])}</td>
                  <td>{fmtInterval(r.metrics["ndcg@10"])}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {multiHop && (
          <>
            <h3>The trade-off: questions that need two pages</h3>
            <p className={styles.note}>
              Share of the {multiHop.n} multi-hop test questions with both needed sections in the top 10. Dense alone
              finds none; keyword search finds them more often. Too few questions to separate, but the live system gives
              this up.
            </p>
            <div className={styles.scroll}>
              <table className={styles.table}>
                <thead>
                  <tr>
                    <th>System</th>
                    <th>Both sections in top 10</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r) => {
                    const name = r.served ? summary.served_system : r.label;
                    const v = (multiHop.systems as Record<string, Interval>)[name];
                    return v ? (
                      <tr key={r.label} className={r.served ? styles.served : undefined}>
                        <td>{r.label}</td>
                        <td>{fmtInterval(v)}</td>
                      </tr>
                    ) : null;
                  })}
                </tbody>
              </table>
            </div>
          </>
        )}
      </section>

      <section>
        <h2>Model bake-off (dev questions)</h2>
        <p className={styles.note}>
          Each stage compares candidates on {summary.retrieval.dev.n} dev questions. The cheapest candidate (local
          before hosted, then smallest model) that no other candidate beats with a separated difference wins. Latency is
          the median per query on the runtime shown; laptop GPU and CPU figures are not comparable.
        </p>
        {summary.bakeoff.stages.map((st) => (
          <div key={st.stage} className={styles.stage}>
            <h3>
              {STAGE_TITLE[st.stage] ?? st.stage}: <span className={styles.winner}>{st.winner}</span>
            </h3>
            <IntervalChart
              title="recall@4 on dev questions, mean with 95% interval (winner in green)"
              rows={(st.rows as BakeoffRow[]).flatMap((r) =>
                r.status === "ok" && r["recall@4"]
                  ? [{ label: r.name, value: r["recall@4"], emphasis: r.name === st.winner }]
                  : [],
              )}
            />
            <div className={styles.scroll}>
              <table className={styles.table}>
                <thead>
                  <tr>
                    <th>Candidate</th>
                    <th>recall@4</th>
                    <th>vs winner</th>
                    <th>Median latency</th>
                  </tr>
                </thead>
                <tbody>
                  {(st.rows as BakeoffRow[]).map((r) =>
                    r.status !== "ok" ? (
                      <tr key={r.name} className={styles.muted}>
                        <td>{r.name}</td>
                        <td colSpan={3}>not run: {r.reason}</td>
                      </tr>
                    ) : (
                      <tr key={r.name} className={r.name === st.winner ? styles.served : undefined}>
                        <td>{r.name}</td>
                        <td>{r["recall@4"] && fmtInterval(r["recall@4"])}</td>
                        <td>
                          {r.name === st.winner || !r.vs_winner ? (
                            "winner"
                          ) : (
                            <>
                              {fmtDelta(r.vs_winner)} <Verdict d={r.vs_winner} />
                            </>
                          )}
                        </td>
                        <td>
                          {r.latency_p50_ms !== undefined &&
                            `${r.latency_p50_ms.toLocaleString("en-US")} ms (${RUNTIME_LABEL[r.runtime ?? ""] ?? r.runtime})`}
                        </td>
                      </tr>
                    ),
                  )}
                </tbody>
              </table>
            </div>
          </div>
        ))}
      </section>

      {confirm && (
        <section>
          <h2>Confirmation on test questions</h2>
          <p className={styles.note}>
            The bake-off&apos;s pick ({confirm.pick}) against the system served before it (hybrid: BM25 and dense
            fused), on the {test.n} test questions.
          </p>
          <div className={styles.scroll}>
            <table className={styles.table}>
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>Pick</th>
                  <th>Before (hybrid)</th>
                  <th>Difference</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(confirm.vs_served).map(([metric, d]) => (
                  <tr key={metric}>
                    <td>{metric}</td>
                    <td>{fmtInterval((confirm.chosen as Metrics)[metric])}</td>
                    <td>{fmtInterval((confirm.served_before as Metrics)[metric])}</td>
                    <td>
                      {fmtDelta(d)} <Verdict d={d} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      <section>
        <h2>Chunking ablation (dev questions)</h2>
        <p className={styles.note}>
          How the docs are cut into passages, per retrieval system. Each difference is against the same system on
          heading-based chunks (the served chunking), so it measures the chunking alone.
        </p>
        <div className={styles.scroll}>
          <table className={styles.table}>
            <thead>
              <tr>
                <th>Chunking</th>
                <th>System</th>
                <th>Passages</th>
                <th>recall@4</th>
                <th>vs heading, same system</th>
              </tr>
            </thead>
            <tbody>
              {summary.ablation.map((r) => (
                <tr key={`${r.config}-${r.system}`}>
                  <td>{r.config}</td>
                  <td>{r.system}</td>
                  <td>{r.chunks.toLocaleString("en-US")}</td>
                  <td>{fmtInterval(r["recall@4"])}</td>
                  <td>
                    {r["delta_recall@4"] ? (
                      <>
                        {fmtDelta(r["delta_recall@4"])} <Verdict d={r["delta_recall@4"]} />
                      </>
                    ) : (
                      "reference"
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section>
        <h2>The answer judge, against other models&apos; labels</h2>
        <p className={styles.note}>
          A language model ({judge.model}) judges each answer. It was compared with labels from two other models, Gemma 4
          31B and DeepSeek V4.1 Flash, on {judge.n} answers, {judge.n - judge.real_n} of them built to be wrong. These
          figures use no human labels, so they show how far models agree, not who is right. Hand labelling of the test
          answers has started; there are too few to show here (see the calibration report). Cohen&apos;s kappa is 1 for
          full agreement and 0 for chance.
        </p>
        <IntervalChart
          title="Judge agreement (kappa) with 95% interval, correct in green"
          rows={judge.metrics.flatMap((m) =>
            (["gemma", "deepseek"] as const).map((ref) => ({
              label: `${m.metric}, ${ref === "gemma" ? "Gemma" : "DeepSeek"}`,
              value: m.kappa[ref],
              emphasis: m.metric === "correct",
            })),
          )}
        />
        <div className={styles.scroll}>
          <table className={`${styles.table} ${styles.wrapHead}`}>
            <thead>
              <tr>
                <th>Verdict</th>
                <th>Kappa, Gemma</th>
                <th>Kappa, DeepSeek</th>
                <th>Says yes on {judge.real_n} real answers: judge / Gemma / DeepSeek</th>
                <th>Their &quot;no&quot; also caught: Gemma / DeepSeek</th>
              </tr>
            </thead>
            <tbody>
              {judge.metrics.map((m) => (
                <tr key={m.metric} className={m.metric === "correct" ? styles.served : undefined}>
                  <td>{m.metric}</td>
                  <td>{fmtInterval(m.kappa.gemma)}</td>
                  <td>{fmtInterval(m.kappa.deepseek)}</td>
                  <td>
                    {m.real_yes.judge.toFixed(2)} / {m.real_yes.gemma.toFixed(2)} / {m.real_yes.deepseek.toFixed(2)}
                  </td>
                  <td>
                    {m.caught.gemma[0]} of {m.caught.gemma[1]} / {m.caught.deepseek[0]} of {m.caught.deepseek[1]}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className={styles.note}>
          Only <em>correct</em> is steady enough to act on. The judge says yes to <em>faithful</em> far more often than
          either labeler, so its faithful and citation rates are not published as quality figures. Details in the{" "}
          <a href={`${REPO}/blob/master/docs/judge-calibration.md`}>calibration report</a>.
        </p>
      </section>

      <section>
        <h2>CI gate</h2>
        <p className={styles.note}>
          Every pull request reruns retrieval on the golden set and replays saved model replies for the dev questions. A
          metric fails the check only when it drops by more than {gate.threshold} and the paired interval of the drop
          leaves out zero. A missing reply also fails it.
        </p>
        <div className={styles.scroll}>
          <table className={styles.table}>
            <thead>
              <tr>
                <th>Gated on answers (dev questions)</th>
                <th>Questions</th>
                <th>Current baseline</th>
              </tr>
            </thead>
            <tbody>
              {gate.answers
                .filter((a) => a.gated)
                .map((a) => (
                  <tr key={a.metric}>
                    <td>{METRIC_LABEL[a.metric] ?? a.metric}</td>
                    <td>{a.n}</td>
                    <td>{a.value.toFixed(3)}</td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
        <h3>A bad change it failed</h3>
        <p className={styles.note}>
          {demo.change}. It reads like a harmless tightening and every unit test passed, but the retrieval check failed (
          <a href={demo.pull_request}>pull request</a>, {demo.date}, not merged).
        </p>
        <div className={styles.scroll}>
          <table className={styles.table}>
            <thead>
              <tr>
                <th>Metric ({demo.retrieval.n} questions)</th>
                <th>Before</th>
                <th>After</th>
                <th>Difference</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(demo.retrieval.metrics).map(([metric, r]) => (
                <tr key={metric}>
                  <td>{metric}</td>
                  <td>{r.before.toFixed(3)}</td>
                  <td>{r.after.toFixed(3)}</td>
                  <td>
                    {fmtDelta(r.delta)} <Verdict d={r.delta} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className={styles.note}>
          The answer check failed on that change too, but only because {demo.smoke.not_run} of {demo.smoke.of} questions
          had no saved reply: it has not yet been shown catching worse answers. Flake check: {demo.flake_check.runs} runs
          of an unchanged commit, {demo.flake_check.failures} failures.
        </p>
      </section>

      <section>
        <h2>Not yet measured</h2>
        <ul className={styles.list}>
          <li>Answer quality, and judge calibration against enough human labels to quote (phase P2).</li>
          <li>Whether the judge&apos;s sensitivity to passage order and filler is real: hints on one route, not confirmed.</li>
          <li>CI results over time. The nightly full run is not built (phase P3).</li>
          <li>Cost per query. The live demo uses free tiers only.</li>
        </ul>
      </section>

      <footer className={styles.footer}>
        <p>
          Reproduce: <code>python -m evals.run_retrieval</code>, <code>python -m evals.bakeoff</code>,{" "}
          <code>python -m evals.smoke.run</code> and{" "}
          <code>python -m evals.summary</code> in the <a href={REPO}>repository</a>. Golden set{" "}
          <code>{summary.golden_digest.slice(0, 12)}</code>, chunks <code>{summary.chunks_digest.slice(0, 12)}</code>.
        </p>
      </footer>
    </main>
  );
}
