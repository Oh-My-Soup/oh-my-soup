import type { TranscriptFileIdentity } from "@oh-my-soup/pi-wire";

/** Result of one host-backed transcript read for the Agent Hub viewer. */
export interface AgentHubRemoteTranscript {
	/** Whole JSONL lines; a line too large to send arrives as one placeholder entry line. */
	text: string;
	/** Offset to read from next: the end of the lines read, which is not `fromByte` plus the text length. */
	newSize: number;
	/** Terminal read failure reported by the host; guests should surface it instead of retrying hot. */
	error?: string;
	/** The host file read; a caller sends it back with each read that continues from this one. */
	file?: TranscriptFileIdentity;
}

/** Guest-side proxy for hub actions executed on the collab host. */
export interface AgentHubRemote {
	chat(id: string, text: string): void;
	kill(id: string): void;
	revive(id: string): void;
	/**
	 * Bounded read of whole JSONL lines from the first line start at or after
	 * `fromByte` (a mid-line offset skips to the next line); `newSize` is the next
	 * `fromByte`, and is below `fromByte` when the transcript was truncated. An
	 * offset at or past the end returns no text and the file size; null =
	 * temporarily unavailable.
	 * `file`: from the reply this read continues; the host answers newSize 0 when it no longer names the transcript.
	 * `atRecordStart`: a whole record the caller read ends at fromByte; the host answers newSize 0 when none ends there now.
	 */
	readTranscript(
		id: string,
		fromByte: number,
		options?: { atRecordStart?: boolean; file?: TranscriptFileIdentity },
	): Promise<AgentHubRemoteTranscript | null>;
}
