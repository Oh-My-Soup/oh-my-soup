interface OfflineStream {
	acceptWaveform(audio: { samples: Float32Array; sampleRate: number }): void;
}

export interface OfflineRecognizer {
	createStream(): OfflineStream;
	decodeAsync(stream: OfflineStream): Promise<{ text: string }>;
}

export interface OnlineStream extends OfflineStream {
	inputFinished(): void;
}

/** The synchronous online API runs only inside the STT subprocess. */
export interface OnlineRecognizer {
	createStream(): OnlineStream;
	isReady(stream: OnlineStream): boolean;
	decode(stream: OnlineStream): void;
	getResult(stream: OnlineStream): { text: string };
	isEndpoint(stream: OnlineStream): boolean;
	reset(stream: OnlineStream): void;
}
