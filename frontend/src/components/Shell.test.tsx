import { describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { Shell } from "./Shell";

const path = vi.hoisted(() => ({ value: "/" }));
vi.mock("next/navigation", () => ({ usePathname: () => path.value }));

const corpus = { commit: "7249dc22a18a6292dc784876fd2d9853cead2cf7", passages: 1193 };
const render = (at: string) => {
  path.value = at;
  return renderToStaticMarkup(
    <Shell corpus={corpus}>
      <p>page body</p>
    </Shell>,
  );
};
const links = (at: string) =>
  [...render(at).matchAll(/<a ([^>]*)>(.*?)<\/a>/g)].map(([, attrs, inner]) => ({
    text: inner.replace(/<[^>]*>/g, ""),
    href: /href="([^"]*)"/.exec(attrs)?.[1],
    current: attrs.includes('aria-current="page"'),
    newTab: attrs.includes('target="_blank"'),
  }));

describe("Shell", () => {
  it("links every page that exists, then the outside references", () => {
    expect(links("/").map((l) => [l.text, l.href, l.newTab])).toEqual([
      ["Skip to content", "#content", false],
      ["Assistant", "/", false],
      ["Ingestion", "/lab", false],
      ["Evaluation", "/evals", false],
      ["Source code", "https://github.com/beherarajesh90/rag-eval-gate", true],
      ["FastAPI docs", "https://fastapi.tiangolo.com", true],
    ]);
  });

  it("marks only the page you are on", () => {
    expect(links("/evals").filter((l) => l.current).map((l) => l.text)).toEqual(["Evaluation"]);
  });

  it("shows which documents are being served, and the page inside", () => {
    const html = render("/");
    expect(html).toContain("7249dc2");
    expect(html).toContain("1,193 passages");
    expect(html).toContain("page body");
    expect(html).toMatch(/aria-expanded="false"/);
  });
});
