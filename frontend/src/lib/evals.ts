/** Formatting and verdicts for the /evals page. Every metric is [mean, low, high] of a 95% bootstrap interval. */

export type Interval = [number, number, number] | number[];
export type Metrics = Record<string, Interval>;

const MINUS = "−";

function signed(x: number): string {
  const s = Math.abs(x).toFixed(3);
  return x < 0 && s !== "0.000" ? `${MINUS}${s}` : `+${s}`;
}

export function fmtInterval([mean, low, high]: Interval): string {
  return `${mean.toFixed(3)} [${low.toFixed(3)}, ${high.toFixed(3)}]`;
}

export function fmtDelta([mean, low, high]: Interval): string {
  return `${signed(mean)} [${signed(low)}, ${signed(high)}]`;
}

export type Verdict = "better" | "worse" | "not separated";

/** A paired difference counts only when its interval excludes 0; touching 0 is not separated. */
export function deltaVerdict([, low, high]: Interval): Verdict {
  if (low > 0) return "better";
  if (high < 0) return "worse";
  return "not separated";
}

export type RetrievalRow = { label: string; served: boolean; metrics: Metrics };

const ORDER = ["served", "dense", "hybrid", "bm25"];

function same(a: Metrics, b: Metrics): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

/** Rows for the retrieval table, served first; served merges into dense when they score the same. */
export function retrievalRows(systems: Record<string, Metrics>, servedName: string): RetrievalRow[] {
  const served = systems[servedName];
  const merged = served !== undefined && systems.dense !== undefined && same(served, systems.dense);
  const names = Object.keys(systems).sort((a, b) => rank(a) - rank(b));
  const rows: RetrievalRow[] = [];
  for (const name of names) {
    if (merged && name === "dense") continue;
    const isServed = name === servedName;
    rows.push({ label: isServed && merged ? "dense alone (served)" : name, served: isServed, metrics: systems[name] });
  }
  return rows;
}

function rank(name: string): number {
  const i = ORDER.indexOf(name);
  return i < 0 ? ORDER.length : i;
}

/** Position on a 0..1 axis as a percentage, kept inside the plot. */
export function axisPercent(x: number): number {
  return Math.min(100, Math.max(0, x * 100));
}
