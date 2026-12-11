"use client";

import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent, type MouseEvent } from "react";
import { MAX_QUESTION_CHARS, NOT_CONFIGURED_MESSAGE, isValidQuestion, sendFeedback, streamQuery, type Rating } from "@/lib/api";
import { applyEvent, detailRows, dropRestricted, isOutage, newTurn, savedTurn, type Turn } from "@/lib/thread";
import { showWakeNote } from "@/lib/wake";
import { Answer } from "@/components/Answer";
import { Scope } from "@/components/Scope";
import { Sources } from "@/components/Sources";
import { attachment, useAttachment } from "@/lib/attachment";
import { getHealth } from "@/lib/health";
import { useHealth } from "@/lib/useHealth";
import { useWide } from "@/lib/useWide";
import { getAuth } from "@/lib/auth";
import { useAuth } from "@/lib/useAuth";
import { EXAMPLES, findPreset, presetNote } from "@/lib/presets";
import corpus from "@/data/corpus.json";
import styles from "./page.module.css";

const CORPUS_URL = `https://github.com/fastapi/fastapi/tree/${corpus.commit}/docs/en/docs`;

export default function Home() {
  const [question, setQuestion] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [selected, setSelected] = useState("");
  const [highlight, setHighlight] = useState<number | null>(null);
  const [waitedMs, setWaitedMs] = useState(0);
  const abortRef = useRef<AbortController | null>(null);
  const nextId = useRef(1);
  const endRef = useRef<HTMLDivElement>(null);
  const auth = useAuth();
  const health = useHealth();
  const wide = useWide();
  const attached = useAttachment();

  // Adjusted during render, so restricted text is never painted after sign-out.
  if (auth.role !== "staff" && dropRestricted(turns).length < turns.length) setTurns(dropRestricted(turns));

  const last = turns.at(-1);
  const busy = last?.status === "waiting" || last?.status === "streaming";
  const shown = turns.find((t) => t.id === selected) ?? last;

  // Tick while waiting for the first event, so a slow (sleeping) backend shows the wake note.
  const waiting = last?.status === "waiting";
  useEffect(() => {
    if (!waiting) return;
    const started = Date.now();
    const timer = setInterval(() => setWaitedMs(Date.now() - started), 500);
    return () => clearInterval(timer);
  }, [waiting, last?.id]);

  // A new question scrolls into view once; the stream is not chased after that.
  const turnCount = turns.length;
  useEffect(() => {
    if (turnCount) endRef.current?.scrollIntoView({ block: "end" });
  }, [turnCount]);

  useEffect(() => {
    if (highlight === null || !shown) return;
    const source = document.getElementById(`cite-${shown.id}-${highlight}`);
    source?.scrollIntoView({ block: "nearest" });
    source?.focus({ preventScroll: true });
  }, [highlight, shown]);

  const update = (id: string, change: (turn: Turn) => Turn) =>
    setTurns((all) => all.map((t) => (t.id === id ? change(t) : t)));

  async function ask(q: string) {
    if (!isValidQuestion(q) || busy) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    const id = `t${nextId.current++}`;
    setQuestion("");
    setSelected(id);
    setHighlight(null);
    setWaitedMs(0);

    // Example questions have saved answers: shown at once, no server call, no quota.
    // Saved answers are public ones about the documentation, so a staff member, or a question
    // about an attached document, gets a live answer instead.
    const preset = auth.role === "staff" || attached ? undefined : findPreset(q);
    if (preset) {
      setTurns((all) => [...all, savedTurn(id, q, preset, presetNote())]);
      return;
    }
    setTurns((all) => [...all, newTurn(id, q, auth.role === "staff", attached?.name)]);

    await streamQuery(
      q,
      (event) => {
        if (controller.signal.aborted) return;
        if (event.type !== "error") getHealth().confirm(); // a streamed event proves the backend is awake
        else if (isOutage(event.message)) void getHealth().recheck();
        update(id, (turn) => applyEvent(turn, event));
      },
      {
        signal: controller.signal,
        token: auth.token,
        onUnauthorized: () => getAuth()?.drop(),
        document: attached?.id,
        onGone: () => attachment.set(null),
      },
    );
  }

  async function rate(turn: Turn, rating: Rating) {
    if (!turn.answerId || turn.rated !== null) return;
    update(turn.id, (t) => ({ ...t, rated: "sending" }));
    const result = await sendFeedback(turn.answerId, rating);
    update(turn.id, (t) => ({ ...t, rated: result === "ok" ? rating : "failed" }));
  }

  function reset() {
    abortRef.current?.abort();
    setTurns([]);
    setSelected("");
    setHighlight(null);
    document.getElementById("question")?.focus();
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    ask(question);
  }

  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key !== "Enter" || e.shiftKey || e.nativeEvent.isComposing) return;
    e.preventDefault();
    ask(question);
  }

  /** A citation opens its answer's sources and moves to the passage. */
  function onCite(e: MouseEvent, id: string) {
    const link = (e.target as HTMLElement).closest('a[href^="#cite-"]');
    if (!link) return;
    e.preventDefault();
    setSelected(id);
    setHighlight(Number(link.getAttribute("href")!.split("-").pop()));
  }

  const select = (id: string) => {
    setSelected(id);
    setHighlight(null);
  };

  return (
    <main className={styles.workspace} data-panel={wide && turns.length > 0}>
      <div className={styles.thread}>
        <header className={styles.header}>
          <h1>Assistant</h1>
          {turns.length > 0 && (
            <button type="button" className={styles.quiet} onClick={reset}>
              New conversation
            </button>
          )}
        </header>

        {turns.length === 0 && (
          <div className={styles.intro}>
            <p>
              Answers come only from {attached ? "the document you attached" : "the indexed documents"}, with numbered
              citations. If {attached ? "it doesn't" : "they don't"} cover a question, the assistant says so.
            </p>
            {!attached && (
              <>
                <dl className={styles.facts}>
                  <dt>Documents</dt>
                  <dd>FastAPI documentation, public</dd>
                  <dt>Passages</dt>
                  <dd>{(health.passages ?? corpus.passages).toLocaleString("en-US")}</dd>
                  <dt>Version</dt>
                  <dd>
                    <a href={CORPUS_URL} target="_blank" rel="noopener noreferrer">
                      commit {corpus.commit.slice(0, 7)}
                    </a>
                  </dd>
                </dl>
                {auth.role === "staff" && (
                  <p>
                    Staff access: answers may also cite a made-up company handbook. Try &ldquo;What must never be logged at
                    Lanternfish?&rdquo;
                  </p>
                )}
                <h2>Try one of these</h2>
                <ul className={styles.examples}>
                  {EXAMPLES.map((example) => (
                    <li key={example}>
                      <button type="button" onClick={() => ask(example)}>
                        {example}
                      </button>
                    </li>
                  ))}
                </ul>
              </>
            )}
          </div>
        )}

        {turns.map((turn) => (
          <article key={turn.id} className={styles.turn} aria-busy={turn.status === "waiting" || turn.status === "streaming"}>
            <h2 className={styles.question}>{turn.question}</h2>
            {turn.source && <p className={styles.asked}>Asked of {turn.source}</p>}
            <div onClick={(e) => onCite(e, turn.id)}>
              {turn.status === "waiting" && (
                <p className={styles.note}>
                  {showWakeNote(turn.status, waitedMs)
                    ? "Waiting for the server. A cold start can take about a minute."
                    : "Searching the documents…"}
                </p>
              )}
              {turn.answer && <Answer text={turn.answer} citationNumbers={turn.citations.map((c) => c.n)} scope={turn.id} />}
              {turn.error && (
                <p className={styles.error} role="alert">
                  {turn.error}
                </p>
              )}
            </div>

            {turn.saved && <p className={styles.note}>{turn.saved}</p>}
            {turn.details && (
              <dl className={styles.details}>
                {detailRows(turn.details).map(([name, value]) => (
                  <div key={name}>
                    <dt>{name}</dt>
                    <dd>{value}</dd>
                  </div>
                ))}
              </dl>
            )}

            <div className={styles.actions}>
              {turn.citations.length > 0 && !(shown?.id === turn.id) && (
                <button type="button" className={styles.quiet} onClick={() => select(turn.id)}>
                  Show sources ({turn.citations.length})
                </button>
              )}
              {turn.status === "done" && turn.answerId && (
                <>
                  <span>Was this useful?</span>
                  {(["up", "down"] as const).map((rating) => (
                    <button
                      key={rating}
                      type="button"
                      className={styles.quiet}
                      disabled={turn.rated !== null}
                      aria-pressed={turn.rated === rating}
                      onClick={() => rate(turn, rating)}
                    >
                      {rating === "up" ? "Useful" : "Not useful"}
                    </button>
                  ))}
                  <span className={styles.note} aria-live="polite">
                    {turn.rated === null && turn.id === last?.id &&
                      "Rating sends this question and the answer (emails, phone and card numbers removed), so failures can become test cases."}
                    {turn.rated === "sending" && "Sending…"}
                    {(turn.rated === "up" || turn.rated === "down") && "Thanks, recorded."}
                    {turn.rated === "failed" && "Could not record the rating."}
                  </span>
                </>
              )}
            </div>

            {!wide && shown?.id === turn.id && <Sources turn={turn} highlight={highlight} />}
          </article>
        ))}

        {/* One short announcement per state; the streamed answer itself is not a live region,
            because re-rendering markdown on every token would make screen readers re-read it. */}
        <p className={styles.visuallyHidden} role="status">
          {last?.status === "waiting" && "Waiting for the answer…"}
          {last?.status === "streaming" && "Answering…"}
          {last?.status === "done" && "Answer ready."}
        </p>

        <div className={styles.composer}>
          {health.phase === "unconfigured" && <p className={styles.error}>{NOT_CONFIGURED_MESSAGE}</p>}
          <Scope name={attached?.name ?? null} onAttach={attachment.set} onRemove={() => attachment.set(null)} />
          <form onSubmit={onSubmit} className={styles.ask}>
            <label htmlFor="question" className={styles.visuallyHidden}>
              Your question
            </label>
            <div className={styles.box}>
              <textarea
                id="question"
                value={question}
                maxLength={MAX_QUESTION_CHARS}
                rows={2}
                placeholder={attached ? "Ask about your document" : "Ask about the FastAPI docs"}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={onKeyDown}
              />
              <button type="submit" disabled={!isValidQuestion(question) || busy}>
                {busy ? "Answering…" : "Ask"}
              </button>
            </div>
            <p className={styles.note}>
              Each question is answered on its own. {question.length}/{MAX_QUESTION_CHARS}
            </p>
          </form>
        </div>
        <div ref={endRef} />
      </div>

      {wide && shown && (
        <aside className={styles.panel} aria-label="Sources">
          <p className={styles.panelFor}>{shown.question}</p>
          <Sources turn={shown} highlight={highlight} />
          {!shown.citations.length && (
            <p className={styles.note}>
              {shown.status === "waiting" && "Searching…"}
              {shown.status === "error" && "No sources: this question was not answered."}
              {(shown.status === "done" || shown.status === "streaming") && "No passages matched this question."}
            </p>
          )}
        </aside>
      )}
    </main>
  );
}
