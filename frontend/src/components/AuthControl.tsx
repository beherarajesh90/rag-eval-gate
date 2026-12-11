"use client";

import { useEffect, useSyncExternalStore } from "react";
import { getAuth } from "../lib/auth";
import { useAuth } from "../lib/useAuth";
import styles from "./Shell.module.css";

const never = () => () => {};

/** Sign in and out. Renders nothing unless sign-in is configured for this build. */
export function AuthControl() {
  const state = useAuth();
  // False on the server and during hydration, so the first browser render matches.
  const enabled = useSyncExternalStore(never, () => getAuth() !== null, () => false);

  useEffect(() => {
    getAuth()
      ?.start(window.location.href)
      .then((returned) => {
        if (returned) window.history.replaceState(null, "", window.location.pathname);
      });
  }, []);

  if (!enabled) return null;
  const auth = getAuth()!;
  return (
    <span className={styles.account} aria-live="polite">
      {state.note && <span>{state.note}</span>}
      {state.status === "in" && <span>{state.role === "staff" ? "Staff access" : "Public access only"}</span>}
      <button type="button" onClick={() => (state.status === "in" ? auth.signOut() : auth.signIn())}>
        {state.status === "in" ? "Sign out" : "Staff sign in"}
      </button>
    </span>
  );
}
