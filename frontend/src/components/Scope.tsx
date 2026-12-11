"use client";

import { useState, type FormEvent } from "react";
import type { Attachment } from "../lib/attachment";
import { ACCEPT, MAX_URL_CHARS, ingestUrl, uploadDocument, type LabDocument, type Result } from "../lib/lab";
import styles from "./Scope.module.css";

type Props = { name: string | null; onAttach: (a: Attachment) => void; onRemove: () => void };

/** What the next question searches: the documentation, or one document the visitor attaches. */
export function Scope({ name, onAttach, onRemove }: Props) {
  const [open, setOpen] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [link, setLink] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function load(send: () => Promise<Result<LabDocument>>, label: string) {
    setBusy(true);
    setError("");
    const result = await send();
    setBusy(false);
    if (!result.ok) return setError(result.error);
    setOpen(false);
    setFile(null);
    setLink("");
    onAttach({ id: result.data.id, name: label });
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    if (file) void load(() => uploadDocument(file), file.name);
    else if (link.trim()) void load(() => ingestUrl(link), link.trim());
  }

  if (name !== null) {
    return (
      <div className={styles.scope}>
        <div className={styles.line}>
          <span>
            Searching <strong>{name}</strong> only
          </span>
          <button type="button" onClick={onRemove}>
            Remove
          </button>
        </div>
        <p>Not saved, forgotten within an hour. Passages go to the model provider (Groq). Not covered by the evaluation.</p>
      </div>
    );
  }

  return (
    <div className={styles.scope}>
      <div className={styles.line}>
        <span>
          Searching <strong>FastAPI docs</strong>
        </span>
        <button type="button" aria-expanded={open} aria-controls="attach-form" onClick={() => setOpen(!open)}>
          Attach a document
        </button>
      </div>
      {open && (
        <form id="attach-form" onSubmit={onSubmit} className={styles.attach}>
          <label>
            File
            <input type="file" accept={ACCEPT} onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
          </label>
          <label>
            Or a public link
            <input type="url" value={link} maxLength={MAX_URL_CHARS} placeholder="https://" onChange={(e) => setLink(e.target.value)} />
          </label>
          <button type="submit" disabled={busy || (!file && !link.trim())}>
            {busy ? "Reading…" : "Attach"}
          </button>
          <p>
            Markdown, PDF or HTML, up to 5 MB. Not saved, but passages are sent to the model provider (Groq) to answer, so
            don&apos;t attach confidential material.
          </p>
          {error && (
            <p role="alert" className={styles.error}>
              {error}
            </p>
          )}
        </form>
      )}
    </div>
  );
}
