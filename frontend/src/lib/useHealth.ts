import { useEffect, useSyncExternalStore } from "react";
import { CHECKING, getHealth, type Health } from "./health";

export function useHealth(): Health {
  useEffect(() => {
    void getHealth().start();
  }, []);
  return useSyncExternalStore(
    (listener) => getHealth().subscribe(listener),
    () => getHealth().getState(),
    () => CHECKING,
  );
}
