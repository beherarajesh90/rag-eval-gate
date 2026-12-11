import { describe, expect, it } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { newTurn } from "../lib/thread";
import { Sources } from "./Sources";

const turn = (url: string, source: string) => ({
  ...newTurn("t1", "q", false),
  citations: [{ n: 1, source, anchor: "leave", snippet: "25 days", url }],
});
const render = (url: string, source: string) => renderToStaticMarkup(<Sources turn={turn(url, source)} highlight={null} />);

describe("Sources", () => {
  it("links a documentation passage to its page", () => {
    const html = render("https://fastapi.tiangolo.com/tutorial/cors/#a", "docs/en/docs/tutorial/cors.md");
    expect(html).toContain('href="https://fastapi.tiangolo.com/tutorial/cors/#a"');
    expect(html).toContain("tutorial/cors.md#leave");
  });

  it("names an uploaded passage without a link, since there is no page to open", () => {
    const html = render("", "handbook.md");
    expect(html).toContain("handbook.md#leave");
    expect(html).not.toContain("<a ");
  });
});
