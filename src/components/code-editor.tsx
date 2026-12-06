import { useMemo, useRef, type KeyboardEvent, type UIEvent } from "react";
import { highlight } from "@/aegis";

const KIND: Record<string, string> = {
  keyword: "tok-keyword",
  string: "tok-string",
  number: "tok-number",
  comment: "tok-comment",
  op: "tok-op",
  ident: "tok-ident",
  plain: "tok-plain",
};

export function CodeEditor({
  source,
  onChange,
  errorLine,
}: {
  source: string;
  onChange: (next: string) => void;
  errorLine: number | null;
}) {
  const preRef = useRef<HTMLPreElement>(null);
  const gutterRef = useRef<HTMLDivElement>(null);
  const spans = useMemo(() => highlight(source), [source]);
  const lines = source.split("\n");

  function insert(el: HTMLTextAreaElement, text: string) {
    const start = el.selectionStart;
    const end = el.selectionEnd;
    const next = source.slice(0, start) + text + source.slice(end);
    onChange(next);
    const caret = start + text.length;
    requestAnimationFrame(() => {
      el.selectionStart = caret;
      el.selectionEnd = caret;
    });
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Tab") {
      event.preventDefault();
      insert(event.currentTarget, "  ");
      return;
    }
    if (event.key === "Enter") {
      event.preventDefault();
      const el = event.currentTarget;
      const start = el.selectionStart;
      const lineStart = source.lastIndexOf("\n", start - 1) + 1;
      const indent = /^[ ]*/.exec(source.slice(lineStart, start))?.[0] ?? "";
      insert(el, `\n${indent}`);
    }
  }

  function onScroll(event: UIEvent<HTMLTextAreaElement>) {
    const top = event.currentTarget.scrollTop;
    const left = event.currentTarget.scrollLeft;
    if (preRef.current) {
      preRef.current.scrollTop = top;
      preRef.current.scrollLeft = left;
    }
    if (gutterRef.current) gutterRef.current.scrollTop = top;
  }

  return (
    <div className="flex min-h-0 flex-1 bg-bg">
      <div
        ref={gutterRef}
        aria-hidden
        className="aegis-layer w-11 shrink-0 overflow-hidden bg-surface py-4 text-right font-mono text-base leading-7 md:text-sm md:leading-6"
      >
        {lines.map((_, index) => {
          const line = index + 1;
          const breach = line === errorLine;
          return (
            <div
              key={line}
              className={breach ? "is-breach-line pr-2 text-breach" : "pr-2 text-muted"}
            >
              {line}
            </div>
          );
        })}
      </div>
      <div className="relative min-w-0 flex-1">
        <pre
          ref={preRef}
          aria-hidden
          className="aegis-layer pointer-events-none absolute inset-0 overflow-auto px-4 py-4 font-mono text-base leading-7 whitespace-pre md:text-sm md:leading-6"
        >
          {spans.map((span, index) => (
            <span key={index} className={KIND[span.kind]}>
              {span.text}
            </span>
          ))}
        </pre>
        <textarea
          value={source}
          onChange={(event) => onChange(event.target.value.replace(/\t/g, "  "))}
          onKeyDown={onKeyDown}
          onScroll={onScroll}
          spellCheck={false}
          autoCapitalize="off"
          autoCorrect="off"
          wrap="off"
          aria-label="Aegis source"
          className="aegis-input absolute inset-0 h-full w-full resize-none overflow-auto bg-transparent px-4 py-4 font-mono text-base leading-7 whitespace-pre text-transparent outline-none md:text-sm md:leading-6"
        />
      </div>
    </div>
  );
}
