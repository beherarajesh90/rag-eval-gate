export type AskStatus = "idle" | "waiting" | "streaming" | "done" | "error";

/** No answer yet after this long probably means the free backend is waking from sleep. */
export const WAKE_NOTE_AFTER_MS = 3000;

/** Show the cold-start note based on how long this question has waited, not on an earlier health poll. */
export function showWakeNote(status: AskStatus, waitedMs: number): boolean {
  return status === "waiting" && waitedMs >= WAKE_NOTE_AFTER_MS;
}
