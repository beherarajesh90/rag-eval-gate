import { describe, expect, it } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { Answer } from "./Answer";

const html = (text: string, ns = [1, 2, 3]) => renderToStaticMarkup(<Answer text={text} citationNumbers={ns} />);

describe("Answer", () => {
  it("renders markdown: emphasis, lists and fenced code", () => {
    const out = html("Use **this**:\n\n1. one\n2. two\n\n```python\nx = 1\n```");
    expect(out).toContain("<strong>this</strong>");
    expect(out).toContain("<ol>");
    expect(out).toMatch(/<pre><code class="language-python">x = 1\n<\/code><\/pre>/);
  });

  it("links known citation numbers to their source", () => {
    const one = html("Set it on the decorator ([3]).");
    expect(one).toContain('href="#cite-3"');
    expect(one).not.toContain("_blank"); // in-page jump, not a new tab
    const many = html("See [1, 2] and [1][2].");
    expect(many.match(/href="#cite-1"/g)).toHaveLength(2);
    expect(many.match(/href="#cite-2"/g)).toHaveLength(2);
  });

  it("leaves unknown numbers and code alone", () => {
    const out = html("Not a source [9]. Inline `x[1]`.\n\n```python\nitems[2] = 0\n```");
    expect(out).not.toContain("#cite-9");
    expect(out).toContain("[9]");
    expect(out).toContain("<code>x[1]</code>");
    expect(out).toContain("items[2] = 0");
    expect(out).not.toContain("#cite-1");
    expect(out).not.toContain("#cite-2");
  });

  it("rewrites fullwidth citation markers before linking", () => {
    expect(html("runs after the response【1】.")).toContain('href="#cite-1"');
  });

  it("never renders raw HTML or images, and opens model links in a new tab", () => {
    const out = html(
      [
        'Text <b onclick="x">bold</b>',
        "<script>alert(1)</script>",
        "![x](https://evil.example/?q=secret) [docs](https://fastapi.tiangolo.com)",
      ].join("\n\n"),
    );
    expect(out).not.toContain("<b ");
    expect(out).not.toContain("<script");
    expect(out).not.toContain("<img");
    expect(out).toContain('href="https://fastapi.tiangolo.com" target="_blank" rel="noopener noreferrer nofollow"');
  });

  it("drops javascript: links", () => {
    expect(html("[click](javascript:alert(1))")).not.toContain("javascript:");
  });
});

describe("Answer in a conversation", () => {
  it("scopes citation anchors to its own turn", () => {
    expect(renderToStaticMarkup(<Answer text="Yes [1]." citationNumbers={[1]} scope="t2" />)).toContain('href="#cite-t2-1"');
  });
});
