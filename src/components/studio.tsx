import { useEffect, useMemo, useState, type ReactNode } from "react";
import {
  BookOpen,
  Play,
  Plus,
  Save,
  Shield,
  Terminal,
  Trash2,
  TriangleAlert,
} from "lucide-react";
import { blankProgram, examples, runAegis, type RunResult } from "@/aegis";
import { deviceLine, probeGpu } from "@/aegis/gpu";
import { CodeEditor } from "@/components/code-editor";

type Pane = "code" | "out" | "guide";

interface SavedProgram {
  id: string;
  name: string;
  source: string;
  updated: number;
}

const DRAFT_KEY = "aegis.draft.v2";
const SAVED_KEY = "aegis.saved.v1";

const GUIDE = [
  {
    title: "Names",
    body: "let count = 0 starts a name. Later, count = count + 1 changes it. A second let in the same block is refused.",
  },
  {
    title: "Shields",
    body: "guard runs inside a function. If the core can prove it, the check is erased and costs nothing. If it can prove the shield is false, the program is refused before it runs.",
  },
  {
    title: "Seals",
    body: "seal { owner: \"ada\", balance: 80 } locks the field list. Read and write fields with a dot. A new field is refused.",
  },
  {
    title: "Permits",
    body: "clock() and roll(n) stay sealed. permit clock and permit entropy open them, and only at the top of the program. hash(text) needs no permit.",
  },
  {
    title: "Vectors",
    body: "vec [1, 2, 3] is a packed row of numbers. + and * work element by element, and a number broadcasts. dot, norm, dist, lerp, clamp, remap, relu, softmax, and matmul are the kernels. Build a vector once, then reuse it.",
  },
  {
    title: "Flow",
    body: "if, else if, else, while, and for n in range(1, 10). Only false and null are falsy. 0 and \"\" still pass a guard.",
  },
  {
    title: "Values",
    body: "Numbers, text, true, false, null, lists, seals, and vectors. Ask with is: n is number, row is seal, w is vec. Integers trap on overflow instead of wrapping.",
  },
  {
    title: "Builtins",
    body: "len, str, num, type, range, abs, floor, min, max, sum, push, pop, slice, reverse, join, split, upper, lower, contains, hash, dot, norm, dist, lerp, clamp, remap, relu, softmax, matmul. clock and roll need a permit.",
  },
];

function loadSaved(): SavedProgram[] {
  try {
    const raw = localStorage.getItem(SAVED_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as SavedProgram[];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function Studio() {
  const first = examples[0];
  const [source, setSource] = useState(first.source);
  const [name, setName] = useState(first.title);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [saved, setSaved] = useState<SavedProgram[]>([]);
  const [pane, setPane] = useState<Pane>("code");
  const [result, setResult] = useState<RunResult | null>(null);
  const [ready, setReady] = useState(false);
  const [device, setDevice] = useState(deviceLine());

  useEffect(() => {
    const draft = localStorage.getItem(DRAFT_KEY);
    if (draft) {
      try {
        const parsed = JSON.parse(draft) as { source?: string; name?: string; activeId?: string | null };
        if (typeof parsed.source === "string") setSource(parsed.source);
        if (typeof parsed.name === "string") setName(parsed.name);
        if (typeof parsed.activeId === "string" || parsed.activeId === null) {
          setActiveId(parsed.activeId ?? null);
        }
      } catch {
        /* keep the sample */
      }
    }
    setSaved(loadSaved());
    setReady(true);
    void probeGpu().then(() => setDevice(deviceLine()));
  }, []);

  useEffect(() => {
    if (!ready) return;
    localStorage.setItem(DRAFT_KEY, JSON.stringify({ source, name, activeId }));
  }, [source, name, activeId, ready]);

  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
        event.preventDefault();
        execute();
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const errorLine = result && !result.ok ? (result.error?.line ?? null) : null;

  function execute() {
    const next = runAegis(source);
    setResult(next);
    if (window.matchMedia("(max-width: 767px)").matches) setPane("out");
  }

  function openExample(id: string) {
    const example = examples.find((item) => item.id === id);
    if (!example) return;
    setSource(example.source);
    setName(example.title);
    setActiveId(null);
    setResult(null);
    setPane("code");
  }

  function openSaved(program: SavedProgram) {
    setSource(program.source);
    setName(program.name);
    setActiveId(program.id);
    setResult(null);
    setPane("code");
  }

  function fresh() {
    setSource(blankProgram);
    setName("Untitled");
    setActiveId(null);
    setResult(null);
    setPane("code");
  }

  function persist() {
    const trimmed = name.trim() || "Untitled";
    setName(trimmed);
    const next = saved.slice();
    const now = Date.now();
    if (activeId) {
      const index = next.findIndex((item) => item.id === activeId);
      if (index >= 0) next[index] = { ...next[index], name: trimmed, source, updated: now };
      else next.unshift({ id: activeId, name: trimmed, source, updated: now });
    } else {
      const id = crypto.randomUUID();
      setActiveId(id);
      next.unshift({ id, name: trimmed, source, updated: now });
    }
    setSaved(next);
    localStorage.setItem(SAVED_KEY, JSON.stringify(next));
  }

  function removeSaved() {
    if (!activeId) return;
    const next = saved.filter((item) => item.id !== activeId);
    setSaved(next);
    localStorage.setItem(SAVED_KEY, JSON.stringify(next));
    setActiveId(null);
  }

  const status = useMemo(() => {
    if (!result) return "Write a program, then run it.";
    if (!result.ok) return "Shield breached";
    const erased = result.core?.proved ?? 0;
    return `Shield held · ${result.steps} cycles · ${erased} erased · ${result.ms} ms`;
  }, [result]);

  return (
    <div className="flex h-dvh flex-col bg-bg text-fg">
      <header className="flex items-center gap-3 border-b border-line bg-surface px-3 py-2">
        <div className="flex size-11 shrink-0 items-center justify-center rounded-lg bg-primary text-primary-fg">
          <Shield className="size-5" aria-hidden />
        </div>
        <div className="min-w-0 flex-1">
          <h1 className="truncate text-lg leading-tight font-semibold">Aegis</h1>
          <p className="truncate text-xs text-muted">Sealed core</p>
        </div>
        <button
          type="button"
          onClick={execute}
          className="inline-flex h-11 items-center gap-2 rounded-lg bg-primary px-4 text-sm font-semibold text-primary-fg"
        >
          <Play className="size-4" aria-hidden />
          Run
        </button>
      </header>

      <div className="flex min-h-0 flex-1">
        <aside className="hidden w-60 shrink-0 flex-col border-r border-line bg-surface md:flex">
          <Library
            name={name}
            saved={saved}
            activeId={activeId}
            onName={setName}
            onExample={openExample}
            onSaved={openSaved}
            onNew={fresh}
            onSave={persist}
            onDelete={removeSaved}
          />
        </aside>

        <section className={`min-w-0 flex-1 flex-col ${pane === "code" ? "flex" : "hidden md:flex"}`}>
          <div className="flex gap-2 overflow-x-auto border-b border-line bg-surface px-3 py-2 md:hidden">
            {examples.map((example) => (
              <button
                key={example.id}
                type="button"
                onClick={() => openExample(example.id)}
                className="h-11 shrink-0 rounded-lg bg-raised px-3 text-sm text-fg"
              >
                {example.title}
              </button>
            ))}
            {saved.map((program) => (
              <button
                key={program.id}
                type="button"
                onClick={() => openSaved(program)}
                className="h-11 shrink-0 rounded-lg bg-bg px-3 text-sm text-fg"
              >
                {program.name}
              </button>
            ))}
          </div>
          <div className="flex gap-2 border-b border-line bg-surface px-3 py-2 md:hidden">
            <input
              value={name}
              onChange={(event) => setName(event.target.value)}
              aria-label="Program name"
              className="h-11 min-w-0 flex-1 rounded-lg border border-line bg-bg px-3 text-base text-fg outline-none"
            />
            <button
              type="button"
              onClick={persist}
              className="inline-flex h-11 items-center gap-2 rounded-lg bg-raised px-3 text-sm font-medium text-fg"
            >
              <Save className="size-4" aria-hidden />
              Save
            </button>
            <button
              type="button"
              onClick={fresh}
              aria-label="New program"
              className="inline-flex size-11 items-center justify-center rounded-lg bg-raised text-fg"
            >
              <Plus className="size-4" aria-hidden />
            </button>
          </div>
          <CodeEditor source={source} onChange={setSource} errorLine={errorLine} />
          <div className="flex items-center justify-between gap-3 border-t border-line bg-surface px-4 py-2 text-xs text-muted">
            <span className={result && !result.ok ? "text-breach" : "text-muted"}>{status}</span>
            <span className="hidden sm:inline">Ctrl or Cmd + Enter</span>
          </div>
        </section>

        <aside
          className={`min-h-0 w-full flex-col border-line bg-surface md:flex md:w-80 md:border-l ${
            pane === "code" ? "hidden" : "flex"
          }`}
        >
          <div className="flex gap-2 border-b border-line px-3 py-2">
            <PaneButton active={pane !== "guide"} onClick={() => setPane("out")} icon={<Terminal className="size-4" />}>
              Output
            </PaneButton>
            <PaneButton active={pane === "guide"} onClick={() => setPane("guide")} icon={<BookOpen className="size-4" />}>
              Guide
            </PaneButton>
          </div>
          {pane === "guide" ? <Guide /> : <Output result={result} device={device} />}
        </aside>
      </div>

      <nav className="grid grid-cols-3 border-t border-line bg-surface md:hidden">
        <TabButton active={pane === "code"} onClick={() => setPane("code")}>
          Code
        </TabButton>
        <TabButton active={pane === "out"} onClick={() => setPane("out")}>
          Output
        </TabButton>
        <TabButton active={pane === "guide"} onClick={() => setPane("guide")}>
          Guide
        </TabButton>
      </nav>
    </div>
  );
}

function Library({
  name,
  saved,
  activeId,
  onName,
  onExample,
  onSaved,
  onNew,
  onSave,
  onDelete,
}: {
  name: string;
  saved: SavedProgram[];
  activeId: string | null;
  onName: (value: string) => void;
  onExample: (id: string) => void;
  onSaved: (program: SavedProgram) => void;
  onNew: () => void;
  onSave: () => void;
  onDelete: () => void;
}) {
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="border-b border-line px-3 py-3">
        <label className="mb-2 block text-xs font-medium tracking-wide text-muted uppercase">
          Program
        </label>
        <input
          value={name}
          onChange={(event) => onName(event.target.value)}
          aria-label="Program name"
          className="mb-2 h-11 w-full rounded-lg border border-line bg-bg px-3 text-sm text-fg outline-none"
        />
        <div className="flex gap-2">
          <button
            type="button"
            onClick={onSave}
            className="inline-flex h-11 flex-1 items-center justify-center gap-2 rounded-lg bg-raised text-sm font-medium text-fg"
          >
            <Save className="size-4" aria-hidden />
            Save
          </button>
          <button
            type="button"
            onClick={onNew}
            aria-label="New program"
            className="inline-flex size-11 items-center justify-center rounded-lg bg-raised text-fg"
          >
            <Plus className="size-4" aria-hidden />
          </button>
          <button
            type="button"
            onClick={onDelete}
            disabled={!activeId}
            aria-label="Delete saved program"
            className="inline-flex size-11 items-center justify-center rounded-lg bg-raised text-fg disabled:opacity-40"
          >
            <Trash2 className="size-4" aria-hidden />
          </button>
        </div>
      </div>
      <div className="min-h-0 flex-1 overflow-auto px-2 py-3">
        <p className="px-2 pb-2 text-xs font-medium tracking-wide text-muted uppercase">Examples</p>
        <ul className="flex flex-col gap-1">
          {examples.map((example) => (
            <li key={example.id}>
              <button
                type="button"
                onClick={() => onExample(example.id)}
                className="w-full rounded-lg px-2 py-2 text-left hover:bg-raised"
              >
                <span className="block text-sm font-medium">{example.title}</span>
                <span className="block text-xs text-muted">{example.blurb}</span>
              </button>
            </li>
          ))}
        </ul>
        <p className="px-2 pt-4 pb-2 text-xs font-medium tracking-wide text-muted uppercase">Saved</p>
        {saved.length === 0 ? (
          <p className="px-2 text-sm text-muted">Nothing saved in this browser yet.</p>
        ) : (
          <ul className="flex flex-col gap-1">
            {saved.map((program) => (
              <li key={program.id}>
                <button
                  type="button"
                  onClick={() => onSaved(program)}
                  className={`w-full rounded-lg px-2 py-2 text-left text-sm hover:bg-raised ${
                    program.id === activeId ? "bg-raised" : ""
                  }`}
                >
                  {program.name}
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}

function Output({ result, device }: { result: RunResult | null; device: string }) {
  if (!result) {
    return (
      <div className="flex flex-1 flex-col justify-center gap-2 px-5 py-8">
        <p className="text-base font-medium">Nothing ran yet</p>
        <p className="text-sm leading-6 text-muted">
          Run compiles straight to JavaScript, so the loop is real machine code. Proved shields are erased in the core listing. Effects stay shut unless a permit opens them.
        </p>
      </div>
    );
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      {result.error ? (
        <div className="m-3 flex gap-3 rounded-lg border border-line bg-bg p-3">
          <TriangleAlert className="mt-0.5 size-5 shrink-0 text-breach" aria-hidden />
          <div>
            <p className="text-sm font-medium text-breach">{result.error.message}</p>
            <p className="mt-1 text-xs text-muted">
              Line {result.error.line}, column {result.error.col}
            </p>
          </div>
        </div>
      ) : null}
      {result.core ? <CoreStrip result={result} device={device} /> : null}
      <div className="min-h-0 flex-1 overflow-auto px-4 py-3 font-mono text-sm leading-6" aria-live="polite">
        {result.lines.length === 0 && !result.error ? (
          <p className="font-sans text-sm text-muted">The program finished without saying anything.</p>
        ) : (
          result.lines.map((line, index) => (
            <div key={`${index}-${line}`} className="whitespace-pre-wrap">
              {line || " "}
            </div>
          ))
        )}
      </div>
    </div>
  );
}

function CoreStrip({ result, device }: { result: RunResult; device: string }) {
  const core = result.core;
  if (!core) return null;
  const effects = core.permits.length > 0 ? core.permits.join(", ") : "none";
  return (
    <div className="shrink-0 border-b border-line px-4 py-3 font-mono text-xs leading-5 text-muted">
      <p className="text-fg">
        {core.instructions} instructions · {core.proved} erased · {core.live} live
      </p>
      <p>effects {effects}</p>
      <p>{device}. A vector loop stays in Aegis. A foreign call is used only when it is faster for the whole array.</p>
      {core.listing.map((line) => (
        <p key={line}>{line}</p>
      ))}
    </div>
  );
}

function Guide() {
  return (
    <div className="min-h-0 flex-1 overflow-auto px-4 py-4">
      <p className="mb-4 text-sm leading-6 text-muted">
        Aegis compiles to a sealed core. A proved shield is deleted. An impossible one is refused. Integers
        cannot wrap. A seal cannot grow fields. clock and roll stay shut until a permit opens them.
      </p>
      <dl className="flex flex-col gap-4">
        {GUIDE.map((item) => (
          <div key={item.title}>
            <dt className="text-sm font-semibold">{item.title}</dt>
            <dd className="mt-1 text-sm leading-6 text-muted">{item.body}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

function PaneButton({
  active,
  onClick,
  icon,
  children,
}: {
  active: boolean;
  onClick: () => void;
  icon: ReactNode;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={`inline-flex h-10 items-center gap-2 rounded-lg px-3 text-sm font-medium ${
        active ? "bg-raised text-fg" : "text-muted"
      }`}
    >
      {icon}
      {children}
    </button>
  );
}

function TabButton({
  active,
  onClick,
  children,
}: {
  active: boolean;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={`h-12 text-sm font-medium ${active ? "text-primary" : "text-muted"}`}
    >
      {children}
    </button>
  );
}
