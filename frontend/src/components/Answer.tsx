/**
 * Renders a model answer as markdown. Citation markers such as [2] or [1, 3] in prose
 * become links to the matching source (#cite-n); numbers in code, and numbers with no
 * matching source, stay as text. Raw HTML is never rendered, images are dropped (an
 * image URL could carry the question to another site), and links the model writes
 * open in a new tab.
 */
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { normalizeCitations } from "../lib/cite";
import styles from "./Answer.module.css";

type MdNode = { type: string; value?: string; url?: string; children?: MdNode[] };

const MARKER = /\[(\d+(?:\s*,\s*\d+)*)\]/g;

function splitCitations(value: string, known: Set<number>, scope: string): MdNode[] {
  const out: MdNode[] = [];
  let last = 0;
  for (const m of value.matchAll(MARKER)) {
    const ns = m[1].split(",").map((s) => Number(s.trim()));
    if (!ns.every((n) => known.has(n))) continue;
    if (m.index > last) out.push({ type: "text", value: value.slice(last, m.index) });
    ns.forEach((n, i) => {
      if (i > 0) out.push({ type: "text", value: " " });
      out.push({ type: "link", url: `#cite-${scope}${n}`, children: [{ type: "text", value: `[${n}]` }] });
    });
    last = m.index + m[0].length;
  }
  if (last === 0) return [{ type: "text", value }];
  if (last < value.length) out.push({ type: "text", value: value.slice(last) });
  return out;
}

/** remark plugin: link citation markers in prose text (code and existing links are skipped). */
function remarkCitations(known: Set<number>, scope: string) {
  const walk = (node: MdNode) => {
    if (!node.children || node.type === "link" || node.type === "linkReference") return;
    node.children = node.children.flatMap((child) =>
      child.type === "text" && child.value ? splitCitations(child.value, known, scope) : (walk(child), [child]),
    );
  };
  return () => (tree: MdNode) => walk(tree);
}

const components: Components = {
  a: ({ href, children }) =>
    href?.startsWith("#cite-") ? (
      <a href={href} className={styles.cite}>
        {children}
      </a>
    ) : (
      <a href={href} target="_blank" rel="noopener noreferrer nofollow">
        {children}
      </a>
    ),
};

type Props = { text: string; citationNumbers: number[]; /** Keeps anchors apart when several answers are shown. */ scope?: string };

export function Answer({ text, citationNumbers, scope }: Props) {
  return (
    <div className={styles.answer}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkCitations(new Set(citationNumbers), scope ? `${scope}-` : "")]}
        disallowedElements={["img"]}
        components={components}
      >
        {normalizeCitations(text)}
      </ReactMarkdown>
    </div>
  );
}
