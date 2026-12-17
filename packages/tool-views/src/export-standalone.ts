/** Markdown, React tool cards and session traces included by the inline export viewer. */
import "./export-markdown-bridge";
import "./tool-render/standalone";
import "./trace-render/standalone";
import { portableCompactionSymbols } from "../../coding-agent/src/session/compaction/portable-symbols";
import { compactionEntryLabel } from "../../coding-agent/src/session/compaction/transcript-label";

// template.js reads raw entries, including journals in snapshots shared by older clients.
Object.assign(globalThis, {
	omsCompactionEntryLabel: (entry: Parameters<typeof compactionEntryLabel>[0]) =>
		compactionEntryLabel(entry, portableCompactionSymbols),
});
