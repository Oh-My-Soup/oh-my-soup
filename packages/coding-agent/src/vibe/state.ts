/** Vibe mode session-level state, mirroring {@link ../plan-mode/state.ts}. */
export interface VibeModeState {
	enabled: boolean;
	/** Pre-vibe toolset workers spawn with; the director itself runs on read + vibe tools. */
	workerToolNames?: string[];
}
