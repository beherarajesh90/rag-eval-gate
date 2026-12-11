import { sourceGroups, type Turn } from "../lib/thread";
import styles from "./Sources.module.css";

export function Sources({ turn, highlight }: { turn: Turn; highlight: number | null }) {
  return sourceGroups(turn).map((group) => (
    <section key={group.title} className={styles.sources}>
      <h3>{group.title}</h3>
      <ol>
        {group.items.map((c) => {
          const label = `[${c.n}] ${c.source.replace("docs/en/docs/", "")}${c.anchor ? `#${c.anchor}` : ""}`;
          return (
            <li key={c.n} id={`cite-${turn.id}-${c.n}`} tabIndex={-1} data-used={group.used} data-current={highlight === c.n}>
              {c.url ? (
                <a href={c.url} target="_blank" rel="noopener noreferrer">
                  {label}
                </a>
              ) : (
                <strong>{label}</strong>
              )}
              <p>{c.snippet}</p>
            </li>
          );
        })}
      </ol>
    </section>
  ));
}
