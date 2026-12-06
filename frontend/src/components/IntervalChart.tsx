/**
 * Dot-and-interval chart: one row per system, a dot at the mean and a line across its 95% interval,
 * on a shared 0 to 1 axis. One row can be emphasised (accent colour, bold, value printed); the others
 * stay gray and show their value on hover or focus (tap on a phone); the table below has every number. Plain HTML and CSS, so it scales with the
 * page and needs no script.
 */
import { axisPercent } from "../lib/evals";
import styles from "./IntervalChart.module.css";

export type IntervalRow = { label: string; value: number[]; emphasis?: boolean };

const TICKS = [0, 0.25, 0.5, 0.75, 1];

const pct = (x: number) => Number(axisPercent(x).toFixed(2));

function describe(r: IntervalRow): string {
  const [mean, low, high] = r.value;
  return `${r.label}: ${mean.toFixed(3)}, 95% interval ${low.toFixed(3)} to ${high.toFixed(3)}`;
}

export function IntervalChart({ title, rows }: { title: string; rows: IntervalRow[] }) {
  return (
    <figure className={styles.figure}>
      <figcaption className={styles.title}>{title}</figcaption>
      <ul className={styles.rows}>
        {rows.map((r) => {
          const [mean, low, high] = r.value;
          const left = pct(low);
          return (
            <li
              key={r.label}
              className={r.emphasis ? `${styles.row} ${styles.emphasis}` : styles.row}
              tabIndex={0}
              aria-label={describe(r)}
              title={describe(r)}
            >
              <span className={styles.name}>{r.label}</span>
              <span className={styles.plot}>
                <span
                  className={styles.whisker}
                  style={{ left: `${left}%`, width: `${Number((pct(high) - left).toFixed(2))}%` }}
                />
                <span className={styles.dot} style={{ left: `${pct(mean)}%` }} />
              </span>
              <span className={styles.value}>{mean.toFixed(3)}</span>
            </li>
          );
        })}
      </ul>
      <div className={styles.axis} aria-hidden="true">
        <span />
        <span className={styles.ticks}>
          {TICKS.map((t) => (
            <span key={t} style={{ left: `${t * 100}%` }}>
              {t}
            </span>
          ))}
        </span>
        <span />
      </div>
    </figure>
  );
}
