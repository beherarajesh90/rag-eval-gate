"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";
import Link from "next/link";
import {
  MAX_QUESTION_CHARS,
  NOT_CONFIGURED_MESSAGE,
  checkHealth,
  isConfigured,
  isValidQuestion,
  streamQuery,
} from "@/lib/api";
import type { Citation } from "@/lib/sse";
import { showWakeNote, type AskStatus } from "@/lib/wake";
import { normalizeCitations } from "@/lib/cite";
import styles from "./page.module.css";

type Server = "checking" | "ready" | "waking" | "unconfigured";

const EXAMPLES = [
  "How do I declare a path parameter?",
  "How do I enable CORS?",
  "How do I run background tasks after returning a response?",
];

const HEALTH_POLL_MS = 5000;
const HEALTH_POLL_LIMIT = 36; // about 3 minutes

export default function Home() {
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [citations, setCitations] = useState<Citation[]>([]);
  const [cited, setCited] = useState<number[] | null>(null);
  const [status, setStatus] = useState<AskStatus>("idle");
  const [error, setError] = useState("");
  const [server, setServer] = useState<Server>("checking");
  const abortRef = useRef<AbortController | null>(null);
  const [waitedMs, setWaitedMs] = useState(0);

  // Tick while waiting for the first event, so a slow (sleeping) backend shows the wake note.
  useEffect(() => {
    if (status !== "waiting") return;
    const started = Date.now();
    const timer = setInterval(() => setWaitedMs(Date.now() - started), 500);
    return () => clearInterval(timer);
  }, [status]);

  // Cold start: the free backend sleeps when idle. Poll /health until it answers.
  useEffect(() => {
    let cancelled = false;
    let attempts = 0;
    async function poll() {
      if (!isConfigured()) {
        setServer("unconfigured");
        return;
      }
      while (!cancelled && attempts < HEALTH_POLL_LIMIT) {
        attempts += 1;
        if (await checkHealth()) {
          if (!cancelled) setServer("ready");
          return;
        }
        if (!cancelled) setServer("waking");
        await new Promise((r) => setTimeout(r, HEALTH_POLL_MS));
      }
    }
    poll();
    return () => {
      cancelled = true;
    };
  }, []);

  async function ask(q: string) {
    if (!isValidQuestion(q)) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setAnswer("");
    setCitations([]);
    setCited(null);
    setError("");
    setWaitedMs(0);
    setStatus("waiting");

    await streamQuery(
      q,
      (event) => {
        if (abortRef.current !== controller) return; // a newer question owns the page
        if (event.type !== "error") setServer("ready"); // a streamed event proves the backend is awake
        switch (event.type) {
          case "citations":
            setCitations(event.items);
            setStatus("streaming");
            break;
          case "token":
            setAnswer((prev) => prev + event.text);
            break;
          case "cited":
            setCited(event.ns);
            break;
          case "done":
            setStatus("done");
            break;
          case "error":
            setError(event.message);
            setStatus("error");
            break;
        }
      },
      { signal: controller.signal },
    );
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    ask(question);
  }

  const busy = status === "waiting" || status === "streaming";
  const citedSet = new Set(cited ?? []);
  const primary = cited === null ? citations : citations.filter((c) => citedSet.has(c.n));
  const others = cited === null ? [] : citations.filter((c) => !citedSet.has(c.n));

  return (
    <main className={styles.main}>
      <header className={styles.header}>
        <h1>Ask the FastAPI docs</h1>
        <p className={styles.sub}>
          Answers come only from the FastAPI documentation, with numbered citations. If the docs don&apos;t
          cover it, the assistant says so. <Link href="/evals">How well does it retrieve?</Link>
        </p>
        <p className={styles.server} aria-live="polite">
          {server === "checking" && "Checking server…"}
          {server === "ready" && "Server ready"}
          {server === "waking" && "Waking the server, which can take about a minute on the free tier…"}
          {server === "unconfigured" && NOT_CONFIGURED_MESSAGE}
        </p>
      </header>

      <form onSubmit={onSubmit} className={styles.form}>
        <label htmlFor="question" className={styles.label}>
          Your question
        </label>
        <textarea
          id="question"
          className={styles.input}
          value={question}
          maxLength={MAX_QUESTION_CHARS}
          rows={3}
          placeholder="How do I declare a path parameter?"
          onChange={(e) => setQuestion(e.target.value)}
        />
        <div className={styles.row}>
          <span className={styles.count}>
            {question.length}/{MAX_QUESTION_CHARS}
          </span>
          <button type="submit" disabled={!isValidQuestion(question) || busy}>
            {busy ? "Answering…" : "Ask"}
          </button>
        </div>
        <div className={styles.examples}>
          {EXAMPLES.map((ex) => (
            <button
              key={ex}
              type="button"
              className={styles.example}
              disabled={busy}
              onClick={() => {
                setQuestion(ex);
                ask(ex);
              }}
            >
              {ex}
            </button>
          ))}
        </div>
      </form>

      <section className={styles.result} aria-live="polite">
        {showWakeNote(status, waitedMs) && (
          <p className={styles.note}>Waiting for the server. A cold start can take about a minute.</p>
        )}
        {answer && <pre className={styles.answer}>{normalizeCitations(answer)}</pre>}
        {error && <p className={styles.error}>{error}</p>}

        {primary.length > 0 && (
          <div>
            <h2 className={styles.h2}>{cited === null ? "Retrieved passages" : "Cited sources"}</h2>
            <ol className={styles.citations}>
              {primary.map((c) => (
                <CitationItem key={c.n} c={c} highlighted={cited !== null} />
              ))}
            </ol>
          </div>
        )}
        {others.length > 0 && (
          <div>
            <h2 className={styles.h2}>Also retrieved</h2>
            <ol className={styles.citations}>
              {others.map((c) => (
                <CitationItem key={c.n} c={c} highlighted={false} />
              ))}
            </ol>
          </div>
        )}
      </section>
    </main>
  );
}

function CitationItem({ c, highlighted }: { c: Citation; highlighted: boolean }) {
  return (
    <li className={highlighted ? styles.cited : styles.citation}>
      <a href={c.url} target="_blank" rel="noopener noreferrer">
        [{c.n}] {c.source.replace("docs/en/docs/", "")}#{c.anchor}
      </a>
      <p className={styles.snippet}>{c.snippet}</p>
    </li>
  );
}
