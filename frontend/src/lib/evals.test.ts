import { describe, expect, it } from "vitest";
import { axisPercent, deltaVerdict, fmtDelta, fmtInterval, retrievalRows } from "./evals";

describe("fmtInterval", () => {
  it("shows the mean then the 95% interval, three decimals", () => {
    expect(fmtInterval([0.865, 0.757, 0.973])).toBe("0.865 [0.757, 0.973]");
    expect(fmtInterval([1, 0.9, 1])).toBe("1.000 [0.900, 1.000]");
  });
});

describe("fmtDelta", () => {
  it("signs every number so a difference reads as one", () => {
    expect(fmtDelta([0.027, -0.081, 0.162])).toBe("+0.027 [−0.081, +0.162]");
    expect(fmtDelta([0.043, 0, 0.106])).toBe("+0.043 [+0.000, +0.106]");
  });
});

describe("deltaVerdict", () => {
  it("calls a difference separated only when the interval excludes 0", () => {
    expect(deltaVerdict([0.1, 0.02, 0.2])).toBe("better");
    expect(deltaVerdict([-0.1, -0.2, -0.01])).toBe("worse");
  });

  it("treats an interval that touches or spans 0 as not separated", () => {
    expect(deltaVerdict([0.043, 0, 0.106])).toBe("not separated");
    expect(deltaVerdict([0.027, -0.081, 0.162])).toBe("not separated");
  });
});

describe("retrievalRows", () => {
  const m = (v: number) => ({ "recall@4": [v, v, v], "mrr@10": [v, v, v], "ndcg@10": [v, v, v] });

  it("merges served into dense when they score the same, and puts it first", () => {
    const rows = retrievalRows({ bm25: m(0.7), dense: m(0.86), hybrid: m(0.83), served: m(0.86) }, "served");
    expect(rows.map((r) => r.label)).toEqual(["dense alone (served)", "hybrid", "bm25"]);
    expect(rows[0].served).toBe(true);
  });

  it("keeps both rows when served differs from dense", () => {
    const rows = retrievalRows({ dense: m(0.86), served: m(0.8) }, "served");
    expect(rows.map((r) => r.label)).toEqual(["served", "dense"]);
  });
});

describe("axisPercent", () => {
  it("maps 0..1 to 0..100 and clamps outside values", () => {
    expect(axisPercent(0.865)).toBeCloseTo(86.5);
    expect(axisPercent(-0.2)).toBe(0);
    expect(axisPercent(1.3)).toBe(100);
  });
});
