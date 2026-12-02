/**
 * gpt-oss models often cite as 【2】 or 【2†L3-L5】 despite the prompt asking for [2].
 * Rewrite complete markers for display. Apply to the whole accumulated answer at
 * render time, because a marker can be split across streamed tokens.
 */
export function normalizeCitations(text: string): string {
  return text.replace(/【(\d+(?:\s*,\s*\d+)*)(?:†[^】]*)?】/g, "[$1]");
}
