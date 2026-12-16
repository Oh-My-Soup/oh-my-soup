import { beginRewardCheck, recordDiagnosticResult } from "../mnemopi/reward-check";
import { localRewards } from "../mnemopi/reward-owner";
import type { RewardSession } from "../mnemopi/reward-session";
import type { ToolSession } from "../tools";

/** Learning is observational: neither prediction nor settlement can fail an LSP request. */
export async function beginDiagnosticCheck(
	session: ToolSession,
	selection: string,
	scope: { paths?: readonly string[]; languages?: readonly string[] },
	signal?: AbortSignal,
): Promise<((passed: boolean) => Promise<void>) | undefined> {
	try {
		const finish = await beginRewardCheck(
			session,
			{ kind: "diagnostics", cwd: session.cwd, selection, ...scope },
			signal,
		);
		if (!finish) return;
		return async passed => {
			if (signal?.aborted) return;
			try {
				await finish(passed);
			} catch {
				// The server result is authoritative even if the reward store is unavailable.
			}
		};
	} catch {
		return;
	}
}

/** A write can be journaled before (batch/late) or after (inline) its diagnostic report. */
export class WriteDiagnosticEvidence {
	#journaled = false;
	#pending?: () => void;

	static begin(session: ToolSession, signal?: AbortSignal): WriteDiagnosticEvidence | undefined {
		try {
			const id = session.getSessionId?.();
			if (!id || !session.recordFileChange || signal?.aborted) return;
			const owner = localRewards(session, id, session.cwd);
			if (owner) return new WriteDiagnosticEvidence(session, owner, signal);
		} catch {
			return;
		}
	}

	constructor(
		private readonly session: ToolSession,
		private readonly owner: RewardSession,
		private readonly signal?: AbortSignal,
	) {}

	/** Called for a single file's final, synchronized bytes, never for a batch summary. */
	capture(path: string, content: string) {
		try {
			if (this.signal?.aborted) return;
			const version = this.session.getFileMutationVersion?.(path);
			return {
				content,
				report: (errored: boolean) => {
					if (this.session.getFileMutationVersion?.(path) !== version) return;
					const deliver = () => {
						if (this.signal?.aborted) return;
						if (localRewards(this.session, this.owner.sessionId, this.owner.project) !== this.owner) return;
						recordDiagnosticResult(this.session, path, content, errored, this.signal);
					};
					if (this.#journaled) deliver();
					else this.#pending = deliver;
				},
			};
		} catch {
			return;
		}
	}

	journaled(): void {
		this.#journaled = true;
		try {
			this.#pending?.();
		} catch {
			// The write has already committed.
		}
		this.#pending = undefined;
	}
}
