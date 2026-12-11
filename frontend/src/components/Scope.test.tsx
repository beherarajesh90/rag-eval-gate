import { describe, expect, it } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { Scope } from "./Scope";

const render = (name: string | null) => renderToStaticMarkup(<Scope name={name} onAttach={() => {}} onRemove={() => {}} />);

describe("Scope", () => {
  it("says the documentation is searched and offers to attach", () => {
    const html = render(null);
    expect(html).toContain("FastAPI docs");
    expect(html).toContain("Attach a document");
    expect(html).not.toContain('type="file"'); // asked for only after the button
  });

  it("says what happens to an attached document", () => {
    const html = render("handbook.md");
    expect(html).toContain("handbook.md");
    expect(html).toContain("model provider");
    expect(html).toContain("Not covered by the evaluation");
    expect(html).toContain("Remove");
    expect(html).not.toContain("FastAPI docs");
  });
});
