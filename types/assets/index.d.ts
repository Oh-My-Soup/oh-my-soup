declare module "*.md" {
	const content: string;
	export default content;
}

// Bun already declares *.txt. Declare the additional text assets imported by OMS.
declare module "*.py" {
	const content: string;
	export default content;
}

declare module "*.slang" {
	const content: string;
	export default content;
}

// Eval preludes are JavaScript source imported with { type: "text" }.
declare module "*/prelude.js" {
	const content: string;
	export default content;
}

declare module "*.java" {
	const content: string;
	export default content;
}

declare module "*.rb" {
	const content: string;
	export default content;
}

declare module "*.jl" {
	const content: string;
	export default content;
}

declare module "*.lark" {
	const content: string;
	export default content;
}

declare module "*.sh" {
	const content: string;
	export default content;
}

declare module "*.applescript" {
	const content: string;
	export default content;
}

// Package license files imported as text by `oms --license` (coding-agent src/cli/license.ts).
declare module "*/LICENSE" {
	const content: string;
	export default content;
}

declare module "*.bdf" {
	const content: string;
	export default content;
}

// Session-export template assets imported as text (coding-agent src/export/html).
// No `*.html` declaration: bun-types claims that pattern as HTMLBundle, so the
// text import casts at the use site instead.
declare module "*.css" {
	const content: string;
	export default content;
}

// MCP eval namespace runtime, imported as text (coding-agent src/mcp/eval-namespaces.ts).
declare module "*/eval-namespace.js" {
	const content: string;
	export default content;
}

// Touch-hook Node preload, tracker and worker sources staged to disk as text
// (coding-agent src/eval/touch-hook/stage.ts).
declare module "*/_oms_preload.cjs" {
	const content: string;
	export default content;
}

declare module "*/_oms_touch.cjs" {
	const content: string;
	export default content;
}

declare module "*/_oms_touch_worker.cjs" {
	const content: string;
	export default content;
}

declare module "*/template.js" {
	const content: string;
	export default content;
}

declare module "*.generated.js" {
	const content: string;
	export default content;
}

// axe-core's minified browser build, imported as text by the browser a11y audit
// (coding-agent src/tools/browser/a11y/audit.ts) and evaluated inside the page.
declare module "axe-core/axe.min.js" {
	const content: string;
	export default content;
}

// Camoufox data files embedded with { type: "file" } (coding-agent src/tools/browser/launch.ts);
// the default export is the on-disk path of the asset.
declare module "camoufox-js/dist/data-files/territoryInfo.xml" {
	const path: string;
	export default path;
}

declare module "camoufox-js/dist/data-files/webgl_data.db" {
	const path: string;
	export default path;
}
