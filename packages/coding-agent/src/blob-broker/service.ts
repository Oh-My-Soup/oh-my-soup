/**
 * Session-facing image URL service.
 *
 * Owns policy and session state — provider gating, quarantine, the lazy-frame
 * producer registry, and the render-callback server — and delegates URL
 * minting to a {@link BlobBackend}: the project-shared blob service thread
 * when reachable, in-process backends otherwise. Every failure at any layer
 * degrades to inline base64.
 */

import * as path from "node:path";
import { type Context, type ImageContent, type Model, messageImageBlocks } from "@oh-my-soup/pi-ai/types";
import { getBlobsDir, logger } from "@oh-my-soup/pi-utils";
import { LRUCache } from "@oh-my-soup/pi-utils/lru";
import * as snapcompact from "@oh-my-soup/snapcompact";
import type { Settings } from "../config/settings";
import { clampProviderContextImageBytes } from "../session/provider-image-budget";
import type * as LocalBroker from "./broker";
import type { BlobBackend } from "./broker";
import {
	contextHasImages,
	contextHasImageUrls,
	contextHasProviderFiles,
	decorateContextImages,
	inlineContextImages,
	mapContextImages,
	supportsRemoteImageUrls,
} from "./context-images";
import { connectDaemonBlobBackend, type RenderCallbackHost } from "./daemon";
import { type BlobBrokerWorkerConfig, RENDER_CALLBACK_PATH, RENDER_CALLBACK_TOKEN_HEADER } from "./protocol";
import { ProviderFileCache } from "./provider-file-types";
import type { ProviderFileCredentialResolver } from "./provider-file-credential";
import { ProviderFileManager } from "./provider-files";
import type { BlobPublication } from "./publication";
import { BlobBrokerSavingsJournal, type BlobBrokerSavingsRecord, blobBrokerSavingsJournalPath } from "./savings";
import type { LazyBlobFetcher } from "./store";
import type { DestinationOptionValue } from "./uploader-runtime";

import {
	cfgImagesUrlsBackends,
	cfgImagesUrlsBindHost,
	cfgImagesUrlsCommand,
	cfgImagesUrlsCredentials,
	cfgImagesUrlsEnabled,
	cfgImagesUrlsOptions,
	cfgImagesUrlsPublicBaseUrl,
	cfgImagesUrlsSshRemotePort,
	cfgImagesUrlsSshTarget,
	cfgImagesUrlsTtlHours,
} from "./settings";

export { queryBlobBrokerDoctor, queryBlobBrokerProbe, queryBlobBrokerPurge, queryBlobBrokerStatus } from "./daemon";

/**
 * Render-on-fetch hook handed to the snapcompact inline transformer: returns
 * URL-bearing placeholder frames for `text`, or `null` when lazy frames are
 * unavailable (no backend, uploader mode) and the caller must render eagerly.
 */
export interface SnapcompactFrameSink {
	framesFor(text: string, shape: snapcompact.Shape, maxFrames?: number): Promise<ImageContent[] | null>;
	/** Changes when previously returned frames stop resolving; callers re-request cached frames. */
	readonly generation?: number;
}

interface BlockContentHash {
	data: string;
	mimeType: string;
	hash: string;
}

/**
 * Content key per image block. Converted session history keeps block identity
 * across requests, so each screenshot is hashed once instead of every turn;
 * the stored `data`/`mimeType` guard against in-place block mutation.
 */
const contentHashByBlock = new WeakMap<ImageContent, BlockContentHash>();

function blockContentHash(block: ImageContent): string {
	const memo = contentHashByBlock.get(block);
	if (memo?.data === block.data && memo.mimeType === block.mimeType) return memo.hash;
	const hash = new Bun.CryptoHasher("sha256").update(block.mimeType).update("\n").update(block.data).digest("hex");
	contentHashByBlock.set(block, { data: block.data, mimeType: block.mimeType, hash });
	return hash;
}

/**
 * Ordered backend chain that advances when a destination cannot publish.
 *
 * Each ensure call starts at the first backend so healthy persisted
 * publications remain stable while unavailable destinations can be skipped.
 */
export class FallbackBlobBackend implements BlobBackend {
	readonly supportsLazy: boolean;

	constructor(readonly backends: readonly BlobBackend[]) {
		this.supportsLazy = backends.some(backend => backend.supportsLazy);
	}

	async ensureBlob(
		key: string,
		mimeType: string,
		getBytes: () => Uint8Array,
		getBase64?: () => string,
	): Promise<BlobPublication | null> {
		let bytes: Uint8Array | undefined;
		for (const backend of this.backends) {
			try {
				const publication = await backend.ensureBlob(
					key,
					mimeType,
					() => {
						bytes ??= getBytes();
						return bytes;
					},
					getBase64,
				);
				if (publication) return publication;
			} catch (error) {
				logger.warn("blob-broker: backend publication failed; trying next backend", {
					error: error instanceof Error ? error.message : String(error),
				});
			}
		}
		return null;
	}

	async ensureLazy(key: string, mimeType: string, fetcher: LazyBlobFetcher): Promise<BlobPublication | null> {
		for (const backend of this.backends) {
			if (!backend.supportsLazy) continue;
			try {
				const publication = await backend.ensureLazy(key, mimeType, fetcher);
				if (publication) return publication;
			} catch (error) {
				logger.warn("blob-broker: lazy backend failed; trying next backend", {
					error: error instanceof Error ? error.message : String(error),
				});
			}
		}
		return null;
	}

	stop(): void {
		for (const backend of this.backends) backend.stop();
	}
}

/** Coordinates image URL decoration for one session process. */
export class ImageUrlService {
	#projectDir: string;
	#configs: readonly BlobBrokerWorkerConfig[];
	#backendPromises = new Map<string, Promise<BlobBackend | null>>();
	#quarantined = new Set<string>();
	/** Session-side producers answering lazy renders, keyed by blob key. */
	#producers = new Map<string, LazyBlobFetcher>();
	/** Reverse index for inline materialization on provider fallback. */
	#lazyKeyByUrl = new Map<string, string>();
	/** Publication metadata retained by URL for diagnostics and fallback. */
	#publicationByUrl = new Map<string, BlobPublication>();
	/** Backend range and content key retained by URL for ordered fallback. */
	#publicationSourceByUrl = new Map<string, { rangeStart: number; rangeEnd: number; hash: string }>();
	/** Reference each image was first sent with per provider, in the epoch it was sent (see {@link decorateContext}). */
	#sentForms = new LRUCache<string, { epoch: number; url?: string; providerFile?: ImageContent["providerFile"] }>({
		max: 2048,
	});
	#callback: { port: number; token: string; server: Bun.Server<undefined> } | null | undefined;
	#daemonEnabled: boolean;
	#providerFiles: ProviderFileManager | undefined;
	#providerFilePosition: number;
	#savingsJournal: BlobBrokerSavingsJournal | undefined;

	constructor(
		projectDir: string,
		configs: readonly BlobBrokerWorkerConfig[],
		options?: {
			daemon?: boolean;
			providerFiles?: ProviderFileManager;
			providerFilePosition?: number;
			savingsJournal?: BlobBrokerSavingsJournal;
		},
	) {
		this.#projectDir = projectDir;
		this.#configs = configs;
		this.#daemonEnabled = options?.daemon ?? true;
		this.#providerFiles = options?.providerFiles;
		this.#providerFilePosition = options?.providerFilePosition ?? configs.length;
		this.#savingsJournal = options?.savingsJournal;
	}

	/** Kick off service/exposure startup in the background to hide latency. */
	prewarm(): void {
		const position = Math.min(this.#providerFilePosition, this.#configs.length);
		const configs = position > 0 ? this.#configs.slice(0, position) : this.#configs.slice(position);
		const key = position > 0 ? `range:0:${position}` : `range:${position}:${this.#configs.length}`;
		if (configs.length > 0) void this.#ensureBackend(configs, key);
	}

	#ensureBackend(
		configs: readonly BlobBrokerWorkerConfig[] = this.#configs,
		key = "all",
	): Promise<BlobBackend | null> {
		let pending = this.#backendPromises.get(key);
		if (!pending) {
			pending = this.#resolveBackend(configs);
			this.#backendPromises.set(key, pending);
		}
		return pending;
	}

	async #resolveBackend(configs: readonly BlobBrokerWorkerConfig[]): Promise<BlobBackend | null> {
		const backends: BlobBackend[] = [];
		// The project service thread hosts one configuration: the session's primary destination.
		const daemonConfig = configs[0];
		const daemon =
			this.#daemonEnabled && daemonConfig === this.#configs[0]
				? await connectDaemonBlobBackend(this.#projectDir, daemonConfig, this.#callbackHost())
				: null;
		if (daemon) backends.push(daemon);
		for (const config of configs) {
			try {
				// Loaded on first use: tunnels and uploaders stay out of sessions that never need them.
				const { LocalBlobBackend }: typeof LocalBroker = require("./broker");
				backends.push(new LocalBlobBackend(config));
			} catch (error) {
				logger.warn("blob-broker: backend unavailable; trying next backend", {
					destination: config.kind,
					error: error instanceof Error ? error.message : String(error),
				});
			}
		}
		if (backends.length === 0) return null;
		return backends.length === 1 ? backends[0] : new FallbackBlobBackend(backends);
	}

	#callbackHost(): RenderCallbackHost {
		return {
			ensure: async () => this.#ensureCallbackServer(),
			register: (key, fetcher) => {
				this.#producers.set(key, fetcher);
			},
		};
	}

	/**
	 * Loopback server the service thread renders lazy blobs through. Started
	 * once, on the first lazy registration against a shared backend.
	 */
	#ensureCallbackServer(): { port: number; token: string } | null {
		if (this.#callback !== undefined) return this.#callback;
		try {
			const token = crypto.randomUUID();
			const server = Bun.serve({
				hostname: "127.0.0.1",
				port: 0,
				fetch: async request => {
					if (request.headers.get(RENDER_CALLBACK_TOKEN_HEADER) !== token) {
						return new Response(null, { status: 403 });
					}
					const pathname = new URL(request.url).pathname;
					if (!pathname.startsWith(RENDER_CALLBACK_PATH)) return new Response(null, { status: 404 });
					const key = decodeURIComponent(pathname.slice(RENDER_CALLBACK_PATH.length));
					const fetcher = this.#producers.get(key);
					const bytes = fetcher ? await fetcher() : null;
					if (!bytes) return new Response(null, { status: 404 });
					return new Response(bytes, { status: 200, headers: { "content-type": "application/octet-stream" } });
				},
			});
			server.unref();
			const port = server.port;
			if (port === undefined) {
				server.stop(true);
				this.#callback = null;
				return null;
			}
			this.#callback = { port, token, server };
		} catch (error) {
			logger.warn("blob-broker: render callback server failed to start", {
				error: error instanceof Error ? error.message : String(error),
			});
			this.#callback = null;
		}
		return this.#callback;
	}

	/**
	 * Decorate images in configured backend order. The first source that can
	 * represent an image wins; provider-native upload failures continue into
	 * the following URL destinations without changing the session context.
	 * `onSentFormsMoved` moves `sentFormEpoch` (a sanctioned prefix move) and returns the new epoch.
	 */
	async decorateContext(
		context: Context,
		model: Model,
		sentFormEpoch?: number,
		onSentFormsMoved?: () => number,
	): Promise<Context> {
		if (!contextHasImages(context)) return context;
		const position = Math.min(this.#providerFilePosition, this.#configs.length);
		let decorated = context;
		if (position > 0) {
			decorated = await this.#decorateUrls(
				decorated,
				model,
				this.#configs.slice(0, position),
				`range:0:${position}`,
			);
		}
		if (this.#providerFiles) decorated = await this.#providerFiles.decorateContext(decorated, model);
		if (position < this.#configs.length) {
			decorated = await this.#decorateUrls(
				decorated,
				model,
				this.#configs.slice(position),
				`range:${position}:${this.#configs.length}`,
			);
		}
		if (sentFormEpoch !== undefined) {
			const kept = this.#keepSentForms(decorated, model, sentFormEpoch);
			// Images kept inline that now have a reference would push the request over the provider's
			// byte budget, and the clamp would drop images and move the prefix anyway: send the
			// references instead, and keep those from here on: recorded in the epoch the move opens, which
			// the next request reads.
			if (kept !== decorated && clampProviderContextImageBytes(kept, model) !== kept) {
				this.#recordSentForms(decorated, model, onSentFormsMoved?.() ?? sentFormEpoch);
			} else {
				decorated = kept;
			}
		}
		await this.#recordSavings(context, decorated, model);
		return decorated;
	}

	#sentFormKey(model: Model, block: ImageContent): string {
		// Per model, like its head and epoch: a switch back to a warm model resends what it cached.
		return `${model.provider}\0${model.id}\0${block.mimeType}\0${Bun.hash(block.data)}`;
	}

	/** Records every image's form in `context` as the one it was sent with in `epoch`. */
	#recordSentForms(context: Context, model: Model, epoch: number): void {
		mapContextImages(context, block => {
			if (block.data) {
				this.#sentForms.set(this.#sentFormKey(model, block), {
					epoch,
					url: block.url,
					providerFile: block.providerFile,
				});
			}
			return block;
		});
	}

	/**
	 * With `sentFormEpoch` (the cached provider requests), an image keeps the reference it was first
	 * sent with until the epoch moves: one sent inline stays inline after its upload lands, and one sent
	 * by URL keeps that URL while it is still published. Only an unusable reference (quarantined
	 * provider, expired URL) switches, since sending it would fail.
	 */
	#keepSentForms(context: Context, model: Model, epoch: number): Context {
		return mapContextImages(context, block => {
			if (!block.data) return block;
			const { url, providerFile, ...inline } = block;
			const key = this.#sentFormKey(model, block);
			const sent = this.#sentForms.get(key);
			if (sent?.epoch !== epoch) {
				this.#sentForms.set(key, { epoch, url, providerFile });
				return block;
			}
			if (!sent.url && !sent.providerFile) return url || providerFile ? inline : block;
			// A sent reference stays while it still works: a URL while its publication is live, a provider
			// file while it is still the handle this request carries (not quarantined, expired, or re-issued).
			const publication = sent.url ? this.#publicationByUrl.get(sent.url) : undefined;
			const urlUsable =
				!sent.url ||
				(publication !== undefined && (publication.expiresAt === undefined || publication.expiresAt > Date.now()));
			const fileUsable =
				!sent.providerFile ||
				(providerFile?.provider === sent.providerFile.provider &&
					providerFile.id === sent.providerFile.id &&
					providerFile.uri === sent.providerFile.uri);
			if (!urlUsable || !fileUsable) {
				this.#sentForms.set(key, { epoch, url, providerFile });
				return block;
			}
			if (url === sent.url && providerFile === sent.providerFile) return block;
			return {
				...inline,
				...(sent.url ? { url: sent.url } : {}),
				...(sent.providerFile ? { providerFile: sent.providerFile } : {}),
			};
		});
	}

	async #recordSavings(source: Context, decorated: Context, model: Model): Promise<void> {
		if (!this.#savingsJournal || source === decorated) return;
		const sourceImages: ImageContent[] = [];
		const decoratedImages: ImageContent[] = [];
		for (const message of source.messages) {
			if (
				(message.role === "user" || message.role === "developer" || message.role === "toolResult") &&
				Array.isArray(message.content)
			) {
				for (const block of message.content) {
					if (block.type === "image") sourceImages.push(block);
				}
			}
		}
		for (const message of decorated.messages) {
			if (
				(message.role === "user" || message.role === "developer" || message.role === "toolResult") &&
				Array.isArray(message.content)
			) {
				for (const block of message.content) {
					if (block.type === "image") decoratedImages.push(block);
				}
			}
		}

		const counters = new Map<string, { imageCount: number; inlineBytes: number; referenceBytes: number }>();
		const count = Math.min(sourceImages.length, decoratedImages.length);
		for (let index = 0; index < count; index++) {
			const inline = sourceImages[index];
			const reference = decoratedImages[index];
			if (
				inline.data.length === 0 ||
				inline.url ||
				inline.providerFile ||
				(!reference.url && !reference.providerFile)
			) {
				continue;
			}
			const destination = reference.providerFile
				? "provider-files"
				: reference.url
					? this.#publicationByUrl.get(reference.url)?.destination
					: undefined;
			if (!destination) continue;
			const inlineBytes = Buffer.byteLength(inline.data, "utf8");
			const referenceBytes = Buffer.byteLength(
				reference.providerFile ? JSON.stringify(reference.providerFile) : (reference.url ?? ""),
				"utf8",
			);
			const current = counters.get(destination) ?? { imageCount: 0, inlineBytes: 0, referenceBytes: 0 };
			current.imageCount++;
			current.inlineBytes += inlineBytes;
			current.referenceBytes += referenceBytes;
			counters.set(destination, current);
		}
		if (counters.size === 0) return;
		const timestamp = Date.now();
		const records: BlobBrokerSavingsRecord[] = [];
		for (const [destination, counter] of counters) {
			records.push({
				timestamp,
				provider: model.provider,
				model: model.id,
				destination,
				...counter,
				savedBytes: counter.inlineBytes - counter.referenceBytes,
			});
		}
		await this.#savingsJournal.append(records);
	}

	async #decorateUrls(
		context: Context,
		model: Model,
		configs: readonly BlobBrokerWorkerConfig[],
		backendKey: string,
	): Promise<Context> {
		if (configs.length === 0 || this.#quarantined.has(model.provider) || !supportsRemoteImageUrls(model)) {
			return context;
		}
		const backend = await this.#ensureBackend(configs, backendKey);
		if (!backend) return context;

		const byHash = new Map<string, ImageContent[]>();
		for (const block of messageImageBlocks(context.messages)) {
			if (block.url || block.providerFile || block.data.length === 0) continue;
			const hash = blockContentHash(block);
			const group = byHash.get(hash);
			if (group) group.push(block);
			else byHash.set(hash, [block]);
		}
		if (byHash.size === 0) return context;

		const urlByBlock = new Map<ImageContent, string>();
		await Promise.all(
			[...byHash].map(async ([hash, blocks]) => {
				const data = blocks[0].data;
				let publication: BlobPublication | null;
				try {
					publication = await backend.ensureBlob(
						hash,
						blocks[0].mimeType,
						() => Buffer.from(data, "base64"),
						() => data,
					);
				} catch (error) {
					logger.warn("blob-broker: backend publication failed", {
						error: error instanceof Error ? error.message : String(error),
					});
					return;
				}
				if (!publication) return;
				this.#publicationByUrl.set(publication.url, publication);
				const rangeStart = this.#configs.indexOf(configs[0]);
				this.#publicationSourceByUrl.set(publication.url, {
					rangeStart: rangeStart < 0 ? 0 : rangeStart,
					rangeEnd: rangeStart < 0 ? this.#configs.length : rangeStart + configs.length,
					hash,
				});
				for (const block of blocks) urlByBlock.set(block, publication.url);
			}),
		);
		return urlByBlock.size === 0 ? context : decorateContextImages(context, block => urlByBlock.get(block));
	}

	/**
	 * Lazy snapcompact frames: URL-bearing placeholders whose PNG renders only
	 * when a provider fetches them. `null` in uploader mode or when no backend
	 * is reachable — the transformer then renders eagerly as before.
	 */
	get frameSink(): SnapcompactFrameSink {
		return {
			framesFor: async (text, shape, maxFrames) => {
				// A leading provider-file source needs eager bytes so the later
				// model-aware decoration phase can upload them natively.
				if (this.#providerFiles && this.#providerFilePosition === 0) return null;
				const backend = await this.#ensureBackend();
				if (!backend?.supportsLazy) return null;
				const total = await snapcompact.frames(text, { shape });
				const count = maxFrames === undefined ? total : Math.min(total, maxFrames);
				if (count <= 0) return null;
				const textHash = Bun.hash(text).toString(16);
				const shapeHash = Bun.hash(JSON.stringify(shape)).toString(16);
				// One render covers every frame of this text; shared lazily across
				// the per-frame fetchers and dropped once settled frames age out of
				// the backend's byte budget.
				let rendered: Promise<ImageContent[]> | undefined;
				const renderAll = (): Promise<ImageContent[]> => {
					rendered ??= snapcompact.renderMany(text, { shape, ...(maxFrames !== undefined ? { maxFrames } : {}) });
					return rendered;
				};
				const frames: ImageContent[] = [];
				for (let index = 0; index < count; index++) {
					const key = `sc:${textHash}:${shapeHash}:${index}`;
					const fetcher: LazyBlobFetcher = async () => {
						const all = await renderAll();
						const frame = all[index];
						return frame ? Buffer.from(frame.data, "base64") : null;
					};
					const publication = await backend.ensureLazy(key, "image/png", fetcher);
					if (!publication) return null;
					this.#publicationByUrl.set(publication.url, publication);
					this.#publicationSourceByUrl.set(publication.url, {
						rangeStart: 0,
						rangeEnd: this.#configs.length,
						hash: key,
					});
					this.#producers.set(key, fetcher);
					this.#lazyKeyByUrl.set(publication.url, key);
					frames.push({
						type: "image",
						data: "",
						mimeType: "image/png",
						url: publication.url,
					});
				}
				return frames;
			},
		};
	}

	/**
	 * Undo URL decoration for an inline retry: strip URLs and materialize
	 * lazy placeholders (empty `data`) through their session-side producers.
	 */
	inlineContext(context: Context): Promise<Context> {
		return inlineContextImages(context, async block => {
			if (block.data.length > 0) return block.data;
			const key = block.url ? this.#lazyKeyByUrl.get(block.url) : undefined;
			const fetcher = key ? this.#producers.get(key) : undefined;
			const bytes = fetcher ? await fetcher() : null;
			return bytes ? bytes.toBase64() : null;
		});
	}

	#imageUrls(context: Context): string[] {
		const urls: string[] = [];
		for (const block of messageImageBlocks(context.messages)) {
			if (block.url) urls.push(block.url);
		}
		return urls;
	}

	#failedConfigIndex(urls: readonly string[]): number {
		for (const url of urls) {
			const publication = this.#publicationByUrl.get(url);
			const source = this.#publicationSourceByUrl.get(url);
			if (!publication || !source) continue;
			const relativeIndex = this.#configs
				.slice(source.rangeStart, source.rangeEnd)
				.findIndex(config => config.kind === publication.destination);
			if (relativeIndex >= 0) return source.rangeStart + relativeIndex;
		}
		return -1;
	}

	#forgetUrls(urls: readonly string[]): void {
		for (const url of urls) {
			const lazyKey = this.#lazyKeyByUrl.get(url);
			this.#publicationByUrl.delete(url);
			this.#publicationSourceByUrl.delete(url);
			this.#lazyKeyByUrl.delete(url);
			if (lazyKey) this.#producers.delete(lazyKey);
		}
	}

	/**
	 * Advance one rejected image source. Provider-file rejection starts the
	 * URL chain from its beginning. URL rejection resumes strictly after the
	 * destination that produced the failed publication, then falls back inline.
	 */
	async fallbackContext(context: Context, model: Model): Promise<Context> {
		const urls = this.#imageUrls(context);
		if (contextHasProviderFiles(context)) {
			await this.#providerFiles?.invalidateContext(context, model);
			const inline = await this.inlineContext(context);
			this.#forgetUrls(urls);
			const withUrls = await this.#decorateUrls(inline, model, this.#configs, "all");
			const fallback = contextHasImageUrls(withUrls) ? withUrls : inline;
			await this.#recordSavings(inline, fallback, model);
			return fallback;
		}

		const failedIndex = this.#failedConfigIndex(urls);
		const inline = await this.inlineContext(context);
		this.#forgetUrls(urls);
		const nextIndex = failedIndex + 1;
		if (failedIndex < 0 || nextIndex >= this.#configs.length) return inline;
		const withUrls = await this.#decorateUrls(
			inline,
			model,
			this.#configs.slice(nextIndex),
			`range:${nextIndex}:${this.#configs.length}`,
		);
		const fallback = contextHasImageUrls(withUrls) ? withUrls : inline;
		await this.#recordSavings(inline, fallback, model);
		return fallback;
	}

	/** Stop decorating for `provider`; used when inline retry proved URLs were the failure. */
	quarantine(provider: string, reason: string): void {
		if (this.#quarantined.has(provider)) return;
		this.#quarantined.add(provider);
		logger.warn("blob-broker: provider quarantined from image URLs", { provider, reason });
	}

	isQuarantined(provider: string): boolean {
		return this.#quarantined.has(provider);
	}

	stop(): void {
		this.#callback?.server.stop(true);
		this.#callback = null;
		for (const pending of this.#backendPromises.values()) void pending.then(backend => backend?.stop());
		this.#backendPromises.clear();
		this.#publicationByUrl.clear();
		this.#publicationSourceByUrl.clear();
		this.#lazyKeyByUrl.clear();
		this.#producers.clear();
	}
}

function destinationOptions(
	configured: Readonly<Record<string, unknown>> | undefined,
): Record<string, DestinationOptionValue> {
	const options: Record<string, DestinationOptionValue> = {};
	if (!configured) return options;
	for (const key in configured) {
		const value = configured[key];
		if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") {
			options[key] = value;
		}
	}
	return options;
}

/** Deterministic durable provider-file cache path for one project. */
export function providerFileCachePath(settings: Settings, projectDir: string): string {
	const projectHash = Bun.hash.wyhash(path.resolve(projectDir)).toString(16);
	return path.join(getBlobsDir(settings.getAgentDir()), `provider-files-index-${projectHash}.json`);
}

/** Resolve configured URL destinations without constructing their runtimes. */
export function resolveBlobBrokerConfigs(settings: Settings, projectDir: string): BlobBrokerWorkerConfig[] {
	const blobsDir = getBlobsDir(settings.getAgentDir());
	const projectHash = Bun.hash.wyhash(path.resolve(projectDir)).toString(16);
	const savingsPath = blobBrokerSavingsJournalPath(settings, projectDir);
	const optionsByDestination = cfgImagesUrlsOptions.get(settings);
	const credentialsByDestination = cfgImagesUrlsCredentials.get(settings);
	const configs: BlobBrokerWorkerConfig[] = [];
	for (const destination of cfgImagesUrlsBackends.get(settings)) {
		if (destination === "provider-files") continue;
		const options = destinationOptions(optionsByDestination[destination]);
		if (destination === "command" && typeof options.command !== "string") {
			const command = cfgImagesUrlsCommand.get(settings);
			if (command) options.command = command;
		}
		const configuredBaseUrl = options.publicBaseUrl;
		const configuredBindHost = options.bindHost;
		const configuredSshTarget = options.sshTarget ?? options.host;
		const configuredSshRemotePort = options.sshRemotePort;
		configs.push({
			kind: destination,
			options,
			credentials: { ...credentialsByDestination[destination] },
			publicBaseUrl:
				typeof configuredBaseUrl === "string"
					? configuredBaseUrl || undefined
					: cfgImagesUrlsPublicBaseUrl.get(settings) || undefined,
			bindHost:
				typeof configuredBindHost === "string"
					? configuredBindHost || "127.0.0.1"
					: cfgImagesUrlsBindHost.get(settings) || "127.0.0.1",
			sshTarget:
				typeof configuredSshTarget === "string"
					? configuredSshTarget || undefined
					: cfgImagesUrlsSshTarget.get(settings) || undefined,
			sshRemotePort:
				typeof configuredSshRemotePort === "number"
					? configuredSshRemotePort
					: cfgImagesUrlsSshRemotePort.get(settings),
			persist: {
				blobsDir,
				indexPath: path.join(blobsDir, `urls-index-${destination}-${projectHash}.json`),
				savingsPath,
				ttlMs: Math.max(0, cfgImagesUrlsTtlHours.get(settings)) * 3_600_000,
			},
		});
	}
	return configs;
}

/** Build the configured service; `undefined` when disabled or no destination is available. */
export function createImageUrlServiceFromSettings(
	settings: Settings,
	projectDir: string,
	resolveCredential: ProviderFileCredentialResolver,
): ImageUrlService | undefined {
	if (!cfgImagesUrlsEnabled.get(settings)) return undefined;
	const configs = resolveBlobBrokerConfigs(settings, projectDir);
	let providerFilePosition: number | undefined;
	let urlPosition = 0;
	for (const destination of cfgImagesUrlsBackends.get(settings)) {
		if (destination === "provider-files") providerFilePosition ??= urlPosition;
		else urlPosition++;
	}
	if (configs.length === 0 && providerFilePosition === undefined) {
		logger.warn("blob-broker: no configured image backend is available; images stay inline");
		return undefined;
	}
	const savingsJournal = new BlobBrokerSavingsJournal(blobBrokerSavingsJournalPath(settings, projectDir));
	const providerFiles =
		providerFilePosition === undefined
			? undefined
			: new ProviderFileManager(
					new ProviderFileCache(providerFileCachePath(settings, projectDir)),
					resolveCredential,
				);
	return new ImageUrlService(projectDir, configs, {
		providerFiles,
		providerFilePosition: providerFilePosition ?? configs.length,
		savingsJournal,
	});
}
