import { useSyncExternalStore } from "react";
import { getAuth, SIGNED_OUT, type AuthState } from "./auth";

const never = () => () => {};

export function useAuth(): AuthState {
  return useSyncExternalStore(
    (listener) => getAuth()?.subscribe(listener) ?? never(),
    () => getAuth()?.getState() ?? SIGNED_OUT,
    () => SIGNED_OUT,
  );
}
