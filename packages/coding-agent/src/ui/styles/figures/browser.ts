/** The transcript browser (`col` `oms.transcript.browser`): the frame its model lays out (see `TranscriptBrowserModel`). */
import { defineRolePainter, EMPTY_BLOCK } from "@oh-my-soup/pi-tui/term/paint";
import type { BrowserTerm } from "../../transcript/figures/browser";
import { termOf } from "../messages/fill";

defineRolePainter("col", "oms.transcript.browser", (node, cx) => {
	const browser = termOf<BrowserTerm>(node).browser;
	return browser ? { rows: browser.paint(cx.width, cx.theme) } : EMPTY_BLOCK;
});
