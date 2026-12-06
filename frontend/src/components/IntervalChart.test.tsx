import { describe, expect, it } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { IntervalChart } from "./IntervalChart";

const rows = [
  { label: "dense alone (served)", value: [0.865, 0.757, 0.973], emphasis: true },
  { label: "bm25", value: [0.73, 0.595, 0.865] },
];
const html = () => renderToStaticMarkup(<IntervalChart title="recall@4" rows={rows} />);

describe("IntervalChart", () => {
  it("places the interval and the mean on a 0 to 1 axis", () => {
    const out = html();
    expect(out).toContain("left:75.7%"); // low end of the served interval
    expect(out).toContain("width:21.6"); // 0.973 - 0.757 as a percentage of the axis
    expect(out).toContain("left:86.5%"); // the mean
  });

  it("gives every row an accessible name with the numbers", () => {
    const out = html();
    expect(out).toContain('aria-label="dense alone (served): 0.865, 95% interval 0.757 to 0.973"');
    expect(out).toContain('aria-label="bm25: 0.730, 95% interval 0.595 to 0.865"');
  });

  it("renders every row's value, hidden by CSS on gray rows until hover or focus, and keeps the caption", () => {
    const out = html();
    expect(out).toContain("<figcaption");
    expect(out).toContain("recall@4");
    expect(out).toContain(">0.865<");
    expect(out).toContain(">0.730<");
    expect(out.match(/<li[^>]*emphasis/g)).toHaveLength(1);
  });

  it("labels the axis ends", () => {
    const out = html();
    expect(out).toContain(">0<");
    expect(out).toContain(">1<");
  });
});
