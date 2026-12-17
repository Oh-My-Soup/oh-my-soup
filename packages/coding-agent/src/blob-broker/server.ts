/**
 * Worker thread entry for the project-shared blob service.
 *
 * Hosts a {@link LocalBlobBackend} (store + exposure or uploader) plus an HTTP
 * control plane on a Unix socket. Sessions register blobs over the socket;
 * providers fetch them through the exposure. Lazy blobs resolve through a
 * loopback callback into the owning session, so nothing renders — and nothing
 * stays resident — until a provider actually asks for the bytes.
 */

import * as fs from "node:fs";
import { probeEndpoint } from "../service/endpoint";
import { endServiceThread, isDirectServiceThread, serveInThread } from "../subprocess/service-thread";
import { LocalBlobBackend } from "./broker";
import { isServeKind } from "./destinations";
import {
	blobBrokerConfigKey,
	type BlobBrokerDoctorRequest,
	type BlobBrokerDoctorResponse,
	type BlobBrokerInstance,
	type BlobBrokerProbeRequest,
	type BlobBrokerProbeResponse,
	type BlobBrokerPurgeRequest,
	type BlobBrokerPurgeResponse,
	type BlobBrokerStatus,
	type BlobBrokerWorkerConfig,
	type EnsureBlobRequest,
	type EnsureBlobResponse,
	type EnsureLazyCallbackRequest,
	RENDER_CALLBACK_PATH,
	RENDER_CALLBACK_TOKEN_HEADER,
} from "./protocol";
import { type BlobBrokerSavingsStatus, readBlobBrokerSavingsStatus } from "./savings";

const CALLBACK_TIMEOUT_MS = 30_000;

function json(body: unknown, status = 200): Response {
	return Response.json(body, { status });
}

async function backendStatus(
	backend: LocalBlobBackend,
	config: BlobBrokerWorkerConfig,
	info: BlobBrokerInstance,
): Promise<BlobBrokerStatus> {
	const emptySavings: BlobBrokerSavingsStatus = {
		journalPath: config.persist?.savingsPath ?? "",
		entries: 0,
		imageCount: 0,
		inlineBytes: 0,
		referenceBytes: 0,
		savedBytes: 0,
		byDestination: {},
	};
	let savings = emptySavings;
	if (config.persist?.savingsPath) {
		try {
			savings = await readBlobBrokerSavingsStatus(config.persist.savingsPath);
		} catch {
			// Status remains available when the optional savings journal is unreadable.
		}
	}
	return {
		baseUrl: info.baseUrl,
		lazy: info.lazy,
		configKey: info.configKey,
		...backend.storeStatus(),
		savings,
	};
}

function createControlHandler(
	backend: LocalBlobBackend,
	config: BlobBrokerWorkerConfig,
	info: BlobBrokerInstance,
): (request: Request) => Promise<Response> {
	return async request => {
		const pathname = new URL(request.url).pathname;
		if (request.method === "GET" && pathname === "/info") return json(info);
		const expected = request.headers.get("if-match");
		if (request.method === "POST" && pathname === "/shutdown") {
			const stopping = expected === info.instanceId;
			// Let Bun write the acknowledgement before closing the control socket.
			if (stopping) setImmediate(endServiceThread);
			return json({ stopping });
		}
		if (expected && expected !== info.instanceId) return json({ error: "service replaced" }, 412);
		if (request.method === "GET" && pathname === "/status") {
			return json(await backendStatus(backend, config, info));
		}
		if (request.method === "POST" && pathname === "/doctor") {
			const body = (await request.json()) as BlobBrokerDoctorRequest;
			const response: BlobBrokerDoctorResponse = {
				status: await backendStatus(backend, config, info),
				checks: [
					{ name: "control", ok: true, status: "pass", detail: "daemon control plane is responding" },
					...(await backend.doctor(body.probe !== false)),
				],
			};
			return json(response);
		}
		if (request.method === "POST" && pathname === "/probe") {
			const body = (await request.json()) as BlobBrokerProbeRequest;
			const response: BlobBrokerProbeResponse = await backend.probePublicHealth(body.timeoutMs);
			return json(response);
		}
		if (request.method === "POST" && pathname === "/purge") {
			const body = (await request.json()) as BlobBrokerPurgeRequest;
			const response: BlobBrokerPurgeResponse = await backend.purge(body);
			return json(response);
		}
		if (request.method === "POST" && pathname === "/blob") {
			const body = (await request.json()) as EnsureBlobRequest;
			if (body.data === undefined) {
				const publication = await backend.lookupBlob(body.key);
				return json((publication ? { publication } : { missing: true }) satisfies EnsureBlobResponse);
			}
			const bytes = Buffer.from(body.data, "base64");
			const publication = await backend.ensureBlob(body.key, body.mimeType, () => bytes);
			if (!publication) return json({ error: "unavailable" }, 503);
			return json({ publication } satisfies EnsureBlobResponse);
		}
		if (request.method === "POST" && pathname === "/lazy") {
			const body = (await request.json()) as EnsureLazyCallbackRequest;
			const callback = `http://127.0.0.1:${body.callbackPort}${RENDER_CALLBACK_PATH}${encodeURIComponent(body.key)}`;
			const token = body.callbackToken;
			const publication = await backend.ensureLazy(body.key, body.mimeType, async () => {
				const response = await fetch(callback, {
					headers: { [RENDER_CALLBACK_TOKEN_HEADER]: token },
					signal: AbortSignal.timeout(CALLBACK_TIMEOUT_MS),
				});
				if (!response.ok) return null;
				return new Uint8Array(await response.arrayBuffer());
			});
			if (!publication) return json({ error: "unavailable" }, 503);
			return json({ publication } satisfies EnsureBlobResponse);
		}
		return json({ error: "not found" }, 404);
	};
}

/** Bind only under the service lease, after the public origin is healthy. */
export function startBlobBrokerThread(): void {
	serveInThread(async ({ endpoint, configJson }, signal) => {
		if (!endpoint || !configJson) throw new Error("Missing blob service worker data");
		const config = JSON.parse(configJson) as BlobBrokerWorkerConfig;
		const backend = new LocalBlobBackend(config);
		let server: Bun.Server<undefined> | undefined;
		let bound: fs.Stats | undefined;
		const close = async () => {
			await Promise.all([server?.stop(true), backend.close()]);
			if (!bound?.isSocket()) return;
			const current = fs.lstatSync(endpoint, { throwIfNoEntry: false });
			if (current?.ino === bound.ino && current.dev === bound.dev) fs.unlinkSync(endpoint);
		};
		// Startup can be interrupted while a tunnel is still waiting for its URL.
		const cancelStartup = () => backend.stop();
		signal.addEventListener("abort", cancelStartup, { once: true });
		try {
			const baseUrl = isServeKind(config.kind) ? await backend.ensureStarted() : "";
			signal.throwIfAborted();
			if (baseUrl === null) throw new Error("Blob broker exposure failed to start");
			const info: BlobBrokerInstance = {
				baseUrl,
				lazy: backend.supportsLazy,
				configKey: blobBrokerConfigKey(config),
				instanceId: crypto.randomUUID(),
			};
			// A legacy listener may not hold our lease. Never unlink a live peer.
			const state = await probeEndpoint(endpoint);
			signal.throwIfAborted();
			if (state === "listening") throw new Error("Blob service socket already in use");
			if (state === "stale") fs.unlinkSync(endpoint);
			server = Bun.serve({ unix: endpoint, fetch: createControlHandler(backend, config, info) });
			// Windows denies stat on an active AF_UNIX socket.
			if (process.platform !== "win32") bound = fs.lstatSync(endpoint, { throwIfNoEntry: false });
			// A dead exposure disables every URL; retire so the next session starts a fresh one.
			void backend.died.then(endServiceThread);
			return close;
		} catch (error) {
			await close();
			throw error;
		} finally {
			signal.removeEventListener("abort", cancelStartup);
		}
	});
}

if (isDirectServiceThread(import.meta.path)) startBlobBrokerThread();
