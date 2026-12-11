import { useSyncExternalStore } from "react";

// Matches the breakpoint in page.module.css: room for the thread and the sources side by side.
const QUERY = "(min-width: 1100px)";

export function useWide(): boolean {
  return useSyncExternalStore(
    (listener) => {
      const media = window.matchMedia(QUERY);
      media.addEventListener("change", listener);
      return () => media.removeEventListener("change", listener);
    },
    () => window.matchMedia(QUERY).matches,
    () => false,
  );
}
