import { describe, expect, it, vi } from "vitest";
import { authConfig, createAuth, REFUSED_NOTE, type Manager } from "./auth";

const user = { access_token: "tok" };
const manager = (over: Partial<Manager> = {}): Manager => ({
  signinRedirect: vi.fn().mockResolvedValue(undefined),
  signinCallback: vi.fn().mockResolvedValue(user),
  signoutRedirect: vi.fn().mockResolvedValue(undefined),
  removeUser: vi.fn().mockResolvedValue(undefined),
  ...over,
});
const BACK = "https://site.example/?code=abc&state=xyz";

describe("authConfig", () => {
  it("is off unless all three public settings are present", () => {
    const all = { issuer: "https://t.example/", clientId: "id", audience: "api" };
    expect(authConfig(all)).toEqual(all);
    for (const key of ["issuer", "clientId", "audience"] as const) {
      expect(authConfig({ ...all, [key]: "" })).toBeNull();
      expect(authConfig({ ...all, [key]: undefined })).toBeNull();
    }
  });
});

describe("createAuth", () => {
  it("finishes a sign-in that returned to the page and asks the server for the role", async () => {
    const role = vi.fn().mockResolvedValue("staff");
    const auth = createAuth(manager(), role);
    const seen: string[] = [];
    auth.subscribe(() => seen.push(auth.getState().status));
    expect(await auth.start(BACK)).toBe(true); // true: the address should be cleaned
    expect(role).toHaveBeenCalledWith("tok");
    expect(auth.getState()).toEqual({ status: "in", role: "staff", token: "tok", note: "" });
    expect(seen).toEqual(["in"]);
  });

  it("does nothing on an ordinary page load", async () => {
    const m = manager();
    const auth = createAuth(m, vi.fn());
    expect(await auth.start("https://site.example/?q=code")).toBe(false);
    expect(m.signinCallback).not.toHaveBeenCalled();
    expect(auth.getState().status).toBe("out");
  });

  it("handles a return only once, however often the page asks", async () => {
    const m = manager();
    const auth = createAuth(m, vi.fn().mockResolvedValue("public"));
    await Promise.all([auth.start(BACK), auth.start(BACK)]);
    expect(m.signinCallback).toHaveBeenCalledTimes(1);
  });

  it("stays signed out when the server refuses the token", async () => {
    const m = manager();
    const auth = createAuth(m, vi.fn().mockResolvedValue(null));
    await auth.start(BACK);
    expect(auth.getState()).toEqual({ status: "out", role: "public", token: null, note: REFUSED_NOTE });
    expect(m.removeUser).toHaveBeenCalled();
  });

  it("stays signed out when the provider reports an error", async () => {
    const auth = createAuth(manager({ signinCallback: vi.fn().mockRejectedValue(new Error("denied")) }), vi.fn());
    expect(await auth.start("https://site.example/?error=access_denied&state=xyz")).toBe(true);
    expect(auth.getState().status).toBe("out");
    expect(auth.getState().note).not.toBe("");
  });

  it("drops the token when told to", async () => {
    const auth = createAuth(manager(), vi.fn().mockResolvedValue("staff"));
    await auth.start(BACK);
    auth.drop("expired");
    expect(auth.getState()).toEqual({ status: "out", role: "public", token: null, note: "expired" });
  });

  it("signs out locally when the provider offers no sign-out page", async () => {
    const m = manager({ signoutRedirect: vi.fn().mockRejectedValue(new Error("no end session endpoint")) });
    const auth = createAuth(m, vi.fn().mockResolvedValue("staff"));
    await auth.start(BACK);
    await auth.signOut();
    expect(m.removeUser).toHaveBeenCalled();
    expect(auth.getState().token).toBeNull();
  });
});

describe("signOut", () => {
  it("reloads the page when the provider cannot redirect, so nothing a member saw stays behind", async () => {
    const reload = vi.fn();
    const m = manager({ signoutRedirect: vi.fn().mockRejectedValue(new Error("no end_session_endpoint")) });
    const auth = createAuth(m, vi.fn().mockResolvedValue("staff"), reload);
    await auth.start(BACK);
    await auth.signOut();
    expect(auth.getState().status).toBe("out");
    expect(m.removeUser).toHaveBeenCalled();
    expect(reload).toHaveBeenCalledTimes(1);
  });

  it("leaves the page to the provider when the redirect works", async () => {
    const reload = vi.fn();
    const auth = createAuth(manager(), vi.fn(), reload);
    await auth.signOut();
    expect(reload).not.toHaveBeenCalled();
  });
});
