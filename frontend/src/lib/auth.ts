/**
 * Optional sign-in (D27): OpenID Connect with PKCE, no secret in the browser.
 *
 * The access token lives in memory only, so a reload signs you out; the provider's own
 * session makes signing in again one click. The server decides the role. Nothing here
 * grants access: it only carries the token the server will check.
 */
import { InMemoryWebStorage, UserManager, WebStorageStateStore } from "oidc-client-ts";

export type Role = "public" | "staff";
export type AuthState = { status: "out" | "in"; role: Role; token: string | null; note: string };
export type AuthConfig = { issuer: string; clientId: string; audience: string };
export type Manager = {
  signinRedirect(): Promise<unknown>;
  signinCallback(url?: string): Promise<{ access_token: string } | undefined>;
  signoutRedirect(): Promise<unknown>;
  removeUser(): Promise<unknown>;
};
export type Auth = ReturnType<typeof createAuth>;

export const SIGNED_OUT: AuthState = { status: "out", role: "public", token: null, note: "" };
export const REFUSED_NOTE = "The server did not accept this sign-in.";
export const FAILED_NOTE = "Sign-in did not finish. Try again.";

export function authConfig(env: Partial<AuthConfig>): AuthConfig | null {
  const { issuer, clientId, audience } = env;
  return issuer && clientId && audience ? { issuer, clientId, audience } : null;
}

/** `fetchRole` resolves to null when the server refuses the token. */
export function createAuth(manager: Manager, fetchRole: (token: string) => Promise<Role | null>, reload: () => void = () => {}) {
  let state = SIGNED_OUT;
  let returning: Promise<boolean> | null = null;
  const listeners = new Set<() => void>();
  const set = (next: AuthState) => {
    state = next;
    listeners.forEach((listener) => listener());
  };

  async function drop(note = "") {
    set({ ...SIGNED_OUT, note });
    await manager.removeUser().catch(() => {});
  }

  async function finish(url: string) {
    try {
      const user = await manager.signinCallback(url);
      if (!user) throw new Error("no user");
      const role = await fetchRole(user.access_token);
      if (role === null) await drop(REFUSED_NOTE);
      else set({ status: "in", role, token: user.access_token, note: "" });
    } catch {
      await drop(FAILED_NOTE);
    }
    return true;
  }

  return {
    getState: () => state,
    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => void listeners.delete(listener);
    },
    /** Call on page load. True when the address held a sign-in answer and should be cleaned. */
    start(url: string): Promise<boolean> {
      const query = new URL(url).searchParams;
      if (!query.has("state") || !(query.has("code") || query.has("error"))) return Promise.resolve(false);
      returning ??= finish(url);
      return returning;
    },
    signIn: () => manager.signinRedirect().catch(() => set({ ...SIGNED_OUT, note: FAILED_NOTE })),
    async signOut() {
      try {
        await manager.signoutRedirect();
        set(SIGNED_OUT);
      } catch {
        await drop();
        reload(); // pages kept in the background still hold what was shown
      }
    },
    drop,
  };
}

let shared: Auth | null | undefined;

/** The browser's one instance, or null when this build has no sign-in configured. */
export function getAuth(): Auth | null {
  if (typeof window === "undefined") return null;
  if (shared !== undefined) return shared;
  const config = authConfig({
    // Public identifiers, not secrets. Next inlines them only when named in full.
    issuer: process.env.NEXT_PUBLIC_AUTH_ISSUER,
    clientId: process.env.NEXT_PUBLIC_AUTH_CLIENT_ID,
    audience: process.env.NEXT_PUBLIC_AUTH_AUDIENCE,
  });
  if (!config) return (shared = null);
  const home = `${window.location.origin}/`;
  const manager = new UserManager({
    authority: config.issuer,
    client_id: config.clientId,
    redirect_uri: home,
    post_logout_redirect_uri: home,
    response_type: "code",
    scope: "openid",
    extraQueryParams: { audience: config.audience }, // asks for a token this API can verify
    automaticSilentRenew: false,
    userStore: new WebStorageStateStore({ store: new InMemoryWebStorage() }),
    stateStore: new WebStorageStateStore({ store: window.sessionStorage }),
  });
  return (shared = createAuth(manager, fetchRole, () => window.location.reload()));
}

async function fetchRole(token: string): Promise<Role | null> {
  const api = (process.env.NEXT_PUBLIC_API_URL ?? "").replace(/\/+$/, "");
  const response = await fetch(`${api}/me`, { headers: { Authorization: `Bearer ${token}` }, cache: "no-store" });
  if (response.status === 401) return null;
  if (!response.ok) throw new Error(`me ${response.status}`);
  return (await response.json())?.role === "staff" ? "staff" : "public";
}
