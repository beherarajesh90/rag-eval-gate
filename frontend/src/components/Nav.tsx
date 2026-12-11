"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { AuthControl } from "./AuthControl";
import styles from "./Nav.module.css";

const PAGES = [
  { href: "/", label: "Ask the docs" },
  { href: "/lab", label: "Ingestion Lab" },
  { href: "/evals", label: "Results" },
];

const OUTSIDE = [
  { href: "https://github.com/beherarajesh90/rag-eval-gate", label: "Code on GitHub" },
  { href: "https://fastapi.tiangolo.com", label: "FastAPI docs" },
];

export function Nav() {
  const here = usePathname();
  return (
    <nav className={styles.nav} aria-label="Site">
      {PAGES.map((page) => (
        <Link key={page.href} href={page.href} aria-current={page.href === here ? "page" : undefined}>
          {page.label}
        </Link>
      ))}
      {OUTSIDE.map((site) => (
        <a key={site.href} href={site.href} target="_blank" rel="noopener noreferrer">
          {site.label}
        </a>
      ))}
      <AuthControl />
    </nav>
  );
}
