"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState, type ReactNode } from "react";
import { describeHealth } from "../lib/health";
import { useHealth } from "../lib/useHealth";
import { AuthControl } from "./AuthControl";
import styles from "./Shell.module.css";

export type Corpus = { commit: string; passages: number };

const ICONS: Record<string, string> = {
  assistant: "M3 4h14v9H9l-4 3v-3H3z",
  ingestion: "M10 3l7 3.5-7 3.5-7-3.5zM3 10.5l7 3.5 7-3.5M3 14l7 3.5 7-3.5",
  evaluation: "M3 17h14M5.5 14V9M10 14V4M14.5 14v-7",
  external: "M8 4H4v12h12v-4M11 4h5v5M16 4l-7 7",
};

const GROUPS = [
  {
    name: "Workspace",
    pages: [
      { href: "/", label: "Assistant", icon: "assistant" },
      { href: "/lab", label: "Ingestion", icon: "ingestion" },
    ],
  },
  { name: "Quality", pages: [{ href: "/evals", label: "Evaluation", icon: "evaluation" }] },
];

const OUTSIDE = [
  { href: "https://github.com/beherarajesh90/rag-eval-gate", label: "Source code" },
  { href: "https://fastapi.tiangolo.com", label: "FastAPI docs" },
];

function Icon({ name }: { name: string }) {
  return (
    <svg viewBox="0 0 20 20" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d={ICONS[name]} />
    </svg>
  );
}

/** The frame every page sits in: where you are, whether the system is up, and what it is serving. */
export function Shell({ corpus, children }: { corpus: Corpus; children: ReactNode }) {
  const here = usePathname();
  const [open, setOpen] = useState(false);
  const health = useHealth();
  const status = describeHealth(health);
  const passages = health.passages ?? corpus.passages;

  return (
    <div className={styles.app}>
      <a className={styles.skip} href="#content">
        Skip to content
      </a>
      <aside className={styles.side} data-open={open} aria-label="Product">
        <div className={styles.bar}>
          <span className={styles.name}>Knowledge Assistant</span>
          <span className={styles.barStatus} data-tone={status.tone}>
            {status.label}
          </span>
          <button type="button" className={styles.menu} aria-expanded={open} aria-controls="site-menu" onClick={() => setOpen(!open)}>
            Menu
          </button>
        </div>
        <div className={styles.panel} id="site-menu">
          <nav aria-label="Site" className={styles.nav} onClick={() => setOpen(false)}>
            {GROUPS.map((group) => (
              <div key={group.name} role="group" aria-label={group.name} className={styles.group}>
                <p aria-hidden="true">{group.name}</p>
                {group.pages.map((page) => (
                  <Link key={page.href} href={page.href} aria-current={page.href === here ? "page" : undefined}>
                    <Icon name={page.icon} />
                    {page.label}
                  </Link>
                ))}
              </div>
            ))}
            <div role="group" aria-label="References" className={styles.group}>
              <p aria-hidden="true">References</p>
              {OUTSIDE.map((site) => (
                <a key={site.href} href={site.href} target="_blank" rel="noopener noreferrer">
                  <Icon name="external" />
                  {site.label}
                </a>
              ))}
            </div>
          </nav>
          <div className={styles.foot}>
            <div className={styles.status} aria-live="polite">
              <p className={styles.state} data-tone={status.tone}>
                {status.label}
              </p>
              <p>{status.detail}</p>
              <p>
                {passages.toLocaleString("en-US")} passages, FastAPI docs at <code>{corpus.commit.slice(0, 7)}</code>
              </p>
              <p>Public demo on free tiers</p>
            </div>
            <AuthControl />
          </div>
        </div>
      </aside>
      <div className={styles.content} id="content" tabIndex={-1}>
        {children}
      </div>
    </div>
  );
}
