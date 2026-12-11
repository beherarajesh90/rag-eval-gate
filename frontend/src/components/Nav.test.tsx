import { describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { Nav } from "./Nav";

const path = vi.hoisted(() => ({ value: "/" }));
vi.mock("next/navigation", () => ({ usePathname: () => path.value }));

const links = (at: string) => {
  path.value = at;
  const html = renderToStaticMarkup(<Nav />);
  return [...html.matchAll(/<a ([^>]*)>([^<]*)<\/a>/g)].map(([, attrs, text]) => ({
    text,
    href: /href="([^"]*)"/.exec(attrs)?.[1],
    current: attrs.includes('aria-current="page"'),
    newTab: attrs.includes('target="_blank"'),
  }));
};

describe("Nav", () => {
  it("links every page of the site, the code and the source docs", () => {
    expect(links("/").map((l) => [l.text, l.href, l.newTab])).toEqual([
      ["Ask the docs", "/", false],
      ["Ingestion Lab", "/lab", false],
      ["Results", "/evals", false],
      ["Code on GitHub", "https://github.com/beherarajesh90/rag-eval-gate", true],
      ["FastAPI docs", "https://fastapi.tiangolo.com", true],
    ]);
  });

  it("marks only the page you are on", () => {
    expect(links("/evals").filter((l) => l.current).map((l) => l.text)).toEqual(["Results"]);
  });
});
