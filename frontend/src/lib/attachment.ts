/**
 * The document the assistant is asking about, if any (D30). Held in memory only: the id is
 * the one thing that opens that upload on the server, so it never goes into an address.
 */
import { useSyncExternalStore } from "react";

export type Attachment = { id: string; name: string };

export function createStore() {
  let value: Attachment | null = null;
  const listeners = new Set<() => void>();
  return {
    get: () => value,
    set(next: Attachment | null) {
      value = next;
      listeners.forEach((listener) => listener());
    },
    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => void listeners.delete(listener);
    },
  };
}

export const attachment = createStore();

export function useAttachment(): Attachment | null {
  return useSyncExternalStore(attachment.subscribe, attachment.get, () => null);
}
