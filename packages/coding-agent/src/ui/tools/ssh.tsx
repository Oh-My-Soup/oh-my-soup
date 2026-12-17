/** @jsxImportSource @oh-my-soup/pi-tui */
/**
 * SSH: named sessions and configured hosts. The call reads
 * `SSH connect build`; the result names the op and session count and lists
 * one row per session (`name → address · auth · platform · kind`, plus its
 * port forwards), `(no sessions)` when there are none, or the error.
 *
 * Terminal look: `ssh` (`src/ui/styles/tools/ssh.ts`).
 */
import { sanitizeText } from "@oh-my-soup/pi-utils";
import type { TspSpan } from "@oh-my-soup/pi-wire";
import { singleLine } from "../../utils/text-width";
import type { ToolPresenter, ToolView } from "./contract";
import { resultText } from "./default";
import { registerToolPresenter } from "./registry";

export interface SshArgs {
	readonly op?: unknown;
	readonly host?: unknown;
	readonly name?: unknown;
	readonly user?: unknown;
}

/** One session as the ssh tool reports it. */
export interface SshSessionDetails {
	readonly name: string;
	readonly address: string;
	readonly auth: string;
	readonly adHoc: boolean;
	readonly hostInfo?: {
		readonly os: string;
		readonly shell: string;
		readonly compatEnabled: boolean;
		readonly compatShell?: string;
	};
	readonly forwards?: readonly { readonly flag: string; readonly spec: string }[];
}

export interface SshDetails {
	readonly op?: string;
	readonly sessions?: readonly SshSessionDetails[];
}

/** Terminal facts of the `ssh` look. */
export type SshTerm = {
	readonly look: "ssh";
	readonly result?: boolean;
	/** The call line after the title (`connect build`). */
	readonly description?: string;
	/** Result facts after the title: op, session count. */
	readonly meta?: readonly string[];
	/** One line per session. */
	readonly lines?: readonly string[];
	readonly error?: string;
};

/** Rows shown while collapsed. */
const SESSIONS_PREVIEW = 8;

function label(...parts: (string | undefined)[]): TspSpan[] {
	const spans: TspSpan[] = [{ s: "toolTitle strong", t: "SSH" }];
	for (const part of parts) if (part) spans.push({ t: " " }, { s: "muted", t: part });
	return spans;
}

/** `linux/bash`, `windows/cmd`, `windows/bash (compat)`, or `probing` before the first probe. */
function platformOf(info: SshSessionDetails["hostInfo"]): string {
	if (!info) return "probing";
	if (info.os !== "windows") return `${info.os}/${info.shell}`;
	if (info.compatEnabled) return `windows/${info.compatShell ?? "bash"} (compat)`;
	return info.shell === "powershell" ? "windows/powershell" : "windows/cmd";
}

export const sshPresenter: ToolPresenter<SshArgs, SshDetails> = {
	inline: true,
	merge: true,
	call(args) {
		const op = typeof args.op === "string" ? args.op : "";
		const target = typeof args.name === "string" ? args.name : typeof args.host === "string" ? args.host : "";
		const description = singleLine(sanitizeText(`${op} ${target}`)).trim();
		return {
			label: label(description),
			term: { look: "ssh", description } satisfies SshTerm,
		};
	},
	result(result, _state, args): ToolView {
		const sessions = result.details?.sessions ?? [];
		const op = singleLine(sanitizeText(result.details?.op ?? (typeof args?.op === "string" ? args.op : "request")));
		const meta = [op, String(sessions.length)];
		if (result.isError) {
			const message = sanitizeText(resultText(result).trim() || "SSH failed");
			return {
				label: label(...meta),
				tone: "error",
				body: <text role="oms.tool.error" spans={[{ s: "error", t: message }]} wrap="word" />,
				term: { look: "ssh", result: true, meta, error: message } satisfies SshTerm,
			};
		}
		const rows = sessions.map(session => {
			const facts = [
				`${session.auth} auth`,
				platformOf(session.hostInfo),
				session.adHoc ? "open session" : "configured host",
			];
			if (session.forwards && session.forwards.length > 0)
				facts.push(`forwards: ${session.forwards.map(forward => `${forward.flag} ${forward.spec}`).join(", ")}`);
			return {
				name: singleLine(sanitizeText(session.name)),
				detail: singleLine(sanitizeText(`${session.address} · ${facts.join(" · ")}`)),
			};
		});
		return {
			label: label(...meta),
			preview: { lines: SESSIONS_PREVIEW },
			body:
				rows.length > 0 ? (
					<list role="oms.tool.ssh.sessions">
						{rows.map(row => (
							<item
								key={row.name}
								label={[{ s: "accent", t: row.name }]}
								detail={[{ s: "muted", t: row.detail }]}
							/>
						))}
					</list>
				) : (
					<text spans={[{ s: "dim", t: "(no sessions)" }]} wrap="word" />
				),
			term: {
				look: "ssh",
				result: true,
				meta,
				lines: rows.map(row => `${row.name} → ${row.detail}`),
			} satisfies SshTerm,
		};
	},
};

registerToolPresenter("ssh", sshPresenter);
