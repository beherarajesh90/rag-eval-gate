import { describe, expect, it, vi } from "vitest";
import { createStore } from "./attachment";

describe("attachment store", () => {
  it("holds one document and tells listeners when it changes", () => {
    const store = createStore();
    const listener = vi.fn();
    const stop = store.subscribe(listener);
    expect(store.get()).toBeNull();
    store.set({ id: "abc", name: "handbook.md" });
    store.set(null);
    stop();
    store.set({ id: "d", name: "later" });
    expect(listener).toHaveBeenCalledTimes(2);
    expect(store.get()).toEqual({ id: "d", name: "later" });
  });
});
