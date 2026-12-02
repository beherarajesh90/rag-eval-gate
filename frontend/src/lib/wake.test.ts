import { describe, expect, it } from "vitest";
import { WAKE_NOTE_AFTER_MS, showWakeNote } from "./wake";

describe("showWakeNote", () => {
  it("stays hidden for a fast answer even when the health poll said waking", () => {
    expect(showWakeNote("waiting", WAKE_NOTE_AFTER_MS - 1)).toBe(false);
  });

  it("appears when no answer has started after the threshold, even if the server was ready earlier", () => {
    expect(showWakeNote("waiting", WAKE_NOTE_AFTER_MS)).toBe(true);
  });

  it("never appears once the answer streams or finishes", () => {
    for (const status of ["idle", "streaming", "done", "error"] as const) {
      expect(showWakeNote(status, 60_000)).toBe(false);
    }
  });
});
