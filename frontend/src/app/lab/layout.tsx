import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Ingestion · Knowledge Assistant",
  description: "Upload a document and see how it is loaded, chunked and retrieved, with no language model.",
};

export default function LabLayout({ children }: { children: React.ReactNode }) {
  return children;
}
