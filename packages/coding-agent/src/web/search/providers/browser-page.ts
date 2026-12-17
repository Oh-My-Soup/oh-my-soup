import type { FetchImpl } from "@oh-my-soup/pi-ai";
import type { ReaderHeader, ReaderResponse } from "@oh-my-soup/pi-natives";
import { untilAborted } from "@oh-my-soup/pi-utils";
import { AbortError } from "@oh-my-soup/pi-utils/abortable";
import type { Browser, Page } from "puppeteer-core";
import {
	adoptInitialPage,
	closeLaunchedBrowser,
	launchCamoufoxBrowser,
	loadPuppeteer,
} from "../../../tools/browser/launch";
import { runInSearchBrowserSession } from "../../../tools/browser/search-session";
import type { BrowseHooks, LoadedHtmlPage } from "../../browse";
import { HttpSession } from "../../http-session";
import { buildBrowserNavigationHeaders } from "./browser-headers";
import { SEARCH_HARD_TIMEOUT_MS } from "./utils";

export type { LoadedHtmlPage } from "../../browse";

interface BrowserFallbackOptions extends BrowseHooks {
	/**
	 * `always` skips the preliminary fetch and navigates in the browser. An
	 * injected `fetch` remains a deterministic transport override for tests.
	 */
	mode?: "fallback" | "always";
	shouldFallback: (page: LoadedHtmlPage) => boolean;
	/** Reject a terminal browser page so a retained session is reset before its next use. */
	onFallbackExhausted?: (page: LoadedHtmlPage) => Error;
}

/** Controls a browser-profiled fetch and its optional headless-browser fallback. */
export interface BrowserFetchOptions {
	fetch?: FetchImpl;
	signal: AbortSignal;
	timeoutMs?: number;
	randomizeHeaders?: boolean;
	referer?: string;
	init?: Omit<RequestInit, "headers" | "signal">;
	headers?: Readonly<Record<string, string>>;
	browser?: BrowserFallbackOptions;
	/** Stable owner shared by a parent agent session and its subagents. */
	searchBrowserSessionId?: string;
}

/**
 * Upper bound on a search page's teardown. Camoufox owns its initial page;
 * the browser close below also reaps the process if the protocol is wedged.
 */
const PAGE_CLOSE_TIMEOUT_MS = 5_000;

function htmlPage(response: ReaderResponse, signal: AbortSignal): LoadedHtmlPage {
	if (response.status === 0) {
		if (signal.aborted) throw new AbortError(signal);
		throw new Error(response.error);
	}
	return {
		html: new TextDecoder().decode(response.body),
		status: response.status,
		url: response.url,
	};
}

async function navigateBrowserPage(
	page: Page,
	fresh: boolean,
	url: string,
	options: BrowserFallbackOptions,
	signal: AbortSignal,
	timeoutMs: number,
): Promise<LoadedHtmlPage> {
	const { homeUrl, ready, retryDelayMs } = options;
	const attempts = Math.max(1, options.attempts ?? 1);
	if (fresh && homeUrl) {
		await untilAborted(signal, () => page.goto(homeUrl, { waitUntil: "domcontentloaded", timeout: timeoutMs }));
	}
	for (let attempt = 0; attempt < attempts; attempt++) {
		if (attempt > 0 && retryDelayMs) await untilAborted(signal, () => Bun.sleep(retryDelayMs));

		const response = await untilAborted(signal, () =>
			page.goto(url, { waitUntil: "domcontentloaded", timeout: timeoutMs }),
		);
		if (options.afterNavigation) await options.afterNavigation(page, signal);
		if (ready) {
			await untilAborted(signal, () =>
				page.waitForSelector(ready.selector, { timeout: ready.timeoutMs }).catch(() => null),
			);
		}
		const loaded = {
			html: await untilAborted(signal, () => page.content()),
			status: response?.status() ?? 200,
			url: page.url(),
		};
		if (!options.shouldFallback(loaded)) return loaded;
		if (attempt === attempts - 1) {
			if (options.onFallbackExhausted) throw options.onFallbackExhausted(loaded);
			return loaded;
		}
	}
	throw new Error("Browser fallback exhausted without a response");
}

/**
 * Load `url` in Camoufox: the caller session's retained search browser when it has one (a
 * parent and its subagents share that page), else a one-off headless Camoufox reaped afterwards.
 */
async function browseHtmlPage(
	url: string,
	options: BrowserFallbackOptions,
	signal: AbortSignal,
	timeoutMs = SEARCH_HARD_TIMEOUT_MS,
	searchBrowserSessionId?: string,
): Promise<LoadedHtmlPage> {
	if (searchBrowserSessionId) {
		return runInSearchBrowserSession(searchBrowserSessionId, signal, ({ page, fresh, signal: sessionSignal }) =>
			navigateBrowserPage(page, fresh, url, options, sessionSignal, timeoutMs),
		);
	}

	const puppeteer = await untilAborted(signal, () => loadPuppeteer());
	let browser: Browser | undefined;
	let page: Page | undefined;
	let claimed = false;
	try {
		const launch = launchCamoufoxBrowser(puppeteer, { headless: true });
		// Cancellation cannot stop Puppeteer's launch; reap an unclaimed browser
		// that arrives after abort instead of leaking its process.
		void launch.then(
			async lateBrowser => {
				if (!claimed && signal.aborted) {
					await closeLaunchedBrowser({ browser: lateBrowser }).catch(() => undefined);
				}
			},
			() => undefined,
		);
		browser = await untilAborted(signal, () => launch);
		claimed = true;
		page = await untilAborted(signal, () => adoptInitialPage(browser!));
		return await navigateBrowserPage(page, true, url, options, signal, timeoutMs);
	} finally {
		// Teardown must complete even when the caller's signal already fired.
		// This browser is owned, not a shared CDP daemon: close its initial page,
		// then close the process with a bounded wait and a process-tree kill.
		if (page) {
			await untilAborted(AbortSignal.timeout(PAGE_CLOSE_TIMEOUT_MS), () => page!.close()).catch(() => undefined);
		}
		if (browser) {
			await closeLaunchedBrowser({ browser }).catch(() => undefined);
		}
	}
}

/** Fetch with a fresh browser profile, escalating rejected production responses to the stealth browser. */
export async function browserFetch(url: string, options: BrowserFetchOptions): Promise<LoadedHtmlPage> {
	const { signal, timeoutMs, searchBrowserSessionId } = options;
	const fallback = !options.fetch && options.browser;
	if (fallback && fallback.mode === "always") {
		return browseHtmlPage(url, fallback, signal, timeoutMs, searchBrowserSessionId);
	}

	const profile: Record<string, string> = {
		...buildBrowserNavigationHeaders({ randomized: options.randomizeHeaders }),
		...(options.referer ? { Referer: options.referer, "Sec-Fetch-Site": "same-origin" } : {}),
		...options.headers,
	};
	const headers: ReaderHeader[] = [];
	for (const name in profile) {
		const value = profile[name];
		if (value !== undefined) headers.push({ name, value });
	}
	const fetchImpl = options.fetch ?? fetch;
	const http = new HttpSession(
		options.init ? (input, init) => fetchImpl(input, { ...options.init, ...init }) : fetchImpl,
	);
	const response = await http.request({
		url,
		headers,
		signal,
		timeoutMs: timeoutMs ?? SEARCH_HARD_TIMEOUT_MS,
		method: options.init?.method,
		body: options.init?.body ?? undefined,
	});

	if (response.status === 0 && fallback && !signal.aborted) {
		return browseHtmlPage(url, fallback, signal, timeoutMs, searchBrowserSessionId);
	}
	const page = htmlPage(response, signal);
	const isSuccessful = page.status >= 200 && page.status < 300;
	if (!fallback || (isSuccessful && !fallback.shouldFallback(page))) return page;
	return browseHtmlPage(url, fallback, signal, timeoutMs, searchBrowserSessionId);
}
