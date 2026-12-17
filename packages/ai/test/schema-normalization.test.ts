import { describe, expect, it } from "bun:test";
import { buildRequest } from "@oh-my-soup/pi-ai/providers/google-gemini-cli";
import { convertTools } from "@oh-my-soup/pi-ai/providers/google-shared";
import type { Context, Model, TJsonSchema, Tool } from "@oh-my-soup/pi-ai/types";
import {
	enforceStrictSchema,
	mergeCompatibleEnumSchemas,
	normalizeSchemaForCCA,
	normalizeSchemaForFactoryDroid,
	normalizeSchemaForGoogle,
	normalizeSchemaForMCP,
	normalizeSchemaForMoonshot,
	sanitizeSchemaForOpenAIResponses,
	sanitizeSchemaForStrictMode,
	schemaNeedsDraft202012Upgrade,
	stripResidualCombiners,
	tryEnforceStrictSchema,
	upgradeJsonSchemaTo202012,
} from "@oh-my-soup/pi-ai/utils/schema";
import { testModel } from "./helpers/uai7";

type Schema = Record<string, unknown>;
type Case = [label: string, input: unknown, expected: unknown];

/** One `toEqual` row per case: `fn(input)` must equal `expected`. */
function equalCases(fn: (schema: never) => unknown, cases: Case[]): void {
	it.each(cases)("%s", (_label, input, expected) => {
		expect(fn(input as never)).toEqual(expected);
	});
}

function createGoogleCliModel(id: string): Model<"google-gemini-cli"> {
	return testModel({ id, api: "google-gemini-cli", provider: "google-antigravity", baseUrl: "https://example.com" });
}

const OPEN = { properties: {}, additionalProperties: true };
const stringList = { type: "array", items: { type: "string" } };

describe("mergeCompatibleEnumSchemas", () => {
	it("deduplicates structurally equal nested enum values and appends novel ones", () => {
		const a = { kind: "A", payload: { level: 1 } };
		const b = { kind: "B", payload: { level: 2 } };
		expect(
			mergeCompatibleEnumSchemas({ type: "object", enum: [a] }, { type: "object", enum: [{ ...a }, b] }),
		).toEqual({
			type: "object",
			enum: [a, b],
		});
	});
});

describe("sanitizeSchemaForStrictMode", () => {
	equalCases(sanitizeSchemaForStrictMode, [
		[
			"converts nullable to an explicit null union",
			{ type: "string", nullable: true },
			{ anyOf: [{ type: "string" }, { type: "null" }] },
		],
		// Same wrapper shape as enforceStrictSchema's optional-property wrap: description on the wrapper.
		[
			"hoists description to the nullable anyOf wrapper",
			{ type: "string", nullable: true, description: "label" },
			{ anyOf: [{ type: "string" }, { type: "null" }], description: "label" },
		],
		["strips not branches", { type: "object", not: { type: "object", required: ["token"] } }, { type: "object" }],
		[
			"merges const into an existing enum",
			{ type: "string", enum: ["A", "B"], const: "C" },
			{ type: "string", enum: ["A", "B", "C"] },
		],
	]);
});

describe("upgradeJsonSchemaTo202012", () => {
	it("infers draft-07 tuple and dependency keywords without a $schema URI", () => {
		const schema = {
			type: "object",
			properties: {
				definitions: { type: "string" },
				tuple: { type: "array", items: [{ type: "string" }, { type: "integer" }], additionalItems: false },
				gated: { type: "object", dependencies: { a: ["b"], c: { required: ["d"] } } },
			},
			definitions: { Ref: { type: "string" } },
		};

		expect(schemaNeedsDraft202012Upgrade(schema)).toBe(true);
		expect(upgradeJsonSchemaTo202012(schema)).toEqual({
			type: "object",
			properties: {
				definitions: { type: "string" },
				tuple: { type: "array", prefixItems: [{ type: "string" }, { type: "integer" }], items: false },
				gated: { type: "object", dependentRequired: { a: ["b"] }, dependentSchemas: { c: { required: ["d"] } } },
			},
			$defs: { Ref: { type: "string" } },
		});
	});

	it("returns unchanged schemas by identity when no draft upgrade is needed", () => {
		const schema = { type: "object", properties: { name: { type: "string" } } };
		expect(schemaNeedsDraft202012Upgrade(schema)).toBe(false);
		expect(upgradeJsonSchemaTo202012(schema)).toBe(schema);
	});
});

describe("normalizeSchemaForGoogle", () => {
	const mcpHeaderInput = {
		type: "object",
		properties: {
			owner: { type: "string", "x-mcp-header": "owner" },
			repo: { type: "string", "x-mcp-header": "repo" },
		},
		required: ["owner", "repo"],
	};

	equalCases(normalizeSchemaForGoogle, [
		[
			"preserves string enums and removes enums Google cannot represent",
			{
				type: "object",
				properties: {
					valid: { type: "string", enum: ["draft", "published"] },
					numeric: { type: "number", enum: [1, 2] },
					mixed: { enum: ["draft", 1] },
				},
			},
			{
				type: "object",
				properties: {
					valid: { type: "string", enum: ["draft", "published"] },
					numeric: { type: "number" },
					mixed: {},
				},
				propertyOrdering: ["valid", "numeric", "mixed"],
			},
		],
		[
			"preserves enum keys inside object-valued defaults",
			{ type: "object", default: { enum: [1], value: 2 } },
			{ type: "object", default: { enum: [1], value: 2 }, properties: {} },
		],
		[
			"sets object type while removing an object enum converted from const",
			{ const: { a: 1 } },
			{ type: "object", properties: {} },
		],
		[
			"removes an object enum after deduplicating a deep-equal const",
			{ type: "object", enum: [{ a: 1 }], const: { a: 1 } },
			{ type: "object", properties: {} },
		],
		// python-genai parity (handle_null_fields): bare null folds into nullable.
		["collapses inferred null type to nullable", { const: null }, { nullable: true }],
		// #5604: boolean subschemas coerce to object form, including a property literally named additionalProperties.
		[
			"coerces boolean property subschemas, even one named additionalProperties",
			{
				type: "object",
				properties: { additionalProperties: false, propertyValue: true },
				required: ["additionalProperties"],
			},
			{
				type: "object",
				properties: { additionalProperties: { not: {} }, propertyValue: {} },
				required: ["additionalProperties"],
				propertyOrdering: ["additionalProperties", "propertyValue"],
			},
		],
		["coerces a root true", true, {}],
		["coerces a root false", false, { not: {} }],
		["coerces boolean union branches", { anyOf: [true, { type: "string" }] }, { anyOf: [{}, { type: "string" }] }],
		// #9016: the MCP transport annotation is not a JSON Schema keyword and Google 400s on it.
		[
			"strips the x-mcp-header annotation",
			mcpHeaderInput,
			{
				type: "object",
				properties: { owner: { type: "string" }, repo: { type: "string" } },
				required: ["owner", "repo"],
				propertyOrdering: ["owner", "repo"],
			},
		],
		[
			"strips the x-oms-path annotation",
			{ type: "object", properties: { path: { type: "string", "x-oms-path": false } } },
			{ type: "object", properties: { path: { type: "string" } } },
		],
		[
			"keeps a property literally named x-mcp-header",
			{ type: "object", properties: { "x-mcp-header": { type: "string" } } },
			{ type: "object", properties: { "x-mcp-header": { type: "string" } } },
		],
		[
			"strips draft-2019 conditional keywords",
			{
				type: "object",
				properties: { propertyValue: true },
				dependentSchemas: { hasFoo: true },
				dependentRequired: { hasFoo: ["propertyValue"] },
			},
			{ type: "object", properties: { propertyValue: {} } },
		],
		[
			"strips uniqueItems and content keywords, lifting uniqueItems into the description",
			{
				type: "object",
				properties: {
					tags: { ...stringList, uniqueItems: true, description: "List of tags" },
					data: { type: "string", contentEncoding: "base64", contentMediaType: "image/png" },
				},
			},
			{
				type: "object",
				properties: {
					tags: { ...stringList, description: "List of tags\n\n{uniqueItems: true}" },
					data: { type: "string" },
				},
				propertyOrdering: ["tags", "data"],
			},
		],
		// python-genai/_transformers.py process_schema $defs inlining.
		[
			"inlines local $ref / $defs entries",
			{
				type: "object",
				properties: { user: { $ref: "#/$defs/User" } },
				required: ["user"],
				$defs: { User: { type: "object", properties: { id: { type: "string" } }, required: ["id"] } },
			},
			{
				type: "object",
				properties: { user: { type: "object", properties: { id: { type: "string" } }, required: ["id"] } },
				required: ["user"],
			},
		],
		[
			"lifts stripped validation keywords into description",
			{ type: "string", pattern: "^\\d+$", minLength: 1, maxLength: 8, description: "ID" },
			{ type: "string", description: 'ID\n\n{pattern: "^\\\\d+$", minLength: 1, maxLength: 8}' },
		],
	]);

	it("removes an enum when const variants span multiple primitive types", () => {
		const sanitized = normalizeSchemaForGoogle({
			anyOf: [
				{ const: "A", type: "string" },
				{ const: 1, type: "number" },
				{ const: true, type: "boolean" },
			],
		}) as Schema;
		expect(sanitized.enum).toBeUndefined();
		expect(sanitized.type).toBeUndefined();
	});

	it("terminates on a self-referential object by breaking the back-edge", () => {
		const circular: Schema = { type: "object", properties: {} };
		(circular.properties as Schema).self = circular;
		expect(normalizeSchemaForGoogle(circular)).toEqual({ type: "object", properties: { self: {} } });
	});

	it("normalizes DAG-shared and frozen subschemas at every occurrence", () => {
		const shared = { type: "string", description: "shared leaf" };
		expect(
			(normalizeSchemaForGoogle({ type: "object", properties: { a: shared, b: shared } }) as Schema).properties,
		).toEqual({
			a: shared,
			b: shared,
		});
		const frozen = Object.freeze({ type: "number" });
		const schema = Object.freeze({ type: "object", properties: Object.freeze({ x: frozen, y: frozen }) });
		expect((normalizeSchemaForGoogle(schema) as Schema).properties).toEqual({
			x: { type: "number" },
			y: { type: "number" },
		});
	});
});

describe("normalizeSchemaForMCP", () => {
	it.each([
		["validation keywords", { type: "string", pattern: "^\\d+$", minLength: 1, description: "ID" }],
		// MCP transport reads x-mcp-header from the raw schema.
		[
			"the x-mcp-header annotation",
			{ type: "object", properties: { owner: { type: "string", "x-mcp-header": "owner" } } },
		],
		// MCP accepts native JSON Schema booleans.
		["boolean dependentSchemas", { type: "object", dependentSchemas: { hasFoo: true, hasBar: false } }],
		// `def` is not a JSON Schema keyword.
		[
			"an ordinary property named def",
			{ type: "object", properties: { def: { type: "string" } }, required: ["def"] },
		],
	])("keeps %s intact", (_label, schema) => {
		expect(normalizeSchemaForMCP(schema)).toEqual(schema);
	});
});

describe("sanitizeSchemaForOpenAIResponses", () => {
	const literal = { type: "object", oneOf: [{ const: "literal" }] };
	const exclusive = {
		type: "object",
		properties: { project: { type: "string" }, paths: stringList, scopes: stringList },
		required: ["project"],
		anyOf: [{ required: ["paths"] }, { required: ["scopes"] }],
	};
	const keyedUnion = {
		type: "object",
		properties: { kind: { type: "string" } },
		anyOf: [{ properties: { kind: { const: "a" } } }, { properties: { kind: { const: "b" } } }],
	};

	equalCases(sanitizeSchemaForOpenAIResponses, [
		[
			"adds empty properties to object schemas without rewriting literal payloads",
			{
				type: "object",
				properties: { nested: { type: "object" }, union: { oneOf: [{ type: "object" }] } },
				oneOf: [{ type: "object" }],
				enum: [literal],
				const: literal,
				default: literal,
				examples: [literal],
			},
			{
				type: "object",
				properties: { nested: { type: "object", ...OPEN }, union: { anyOf: [{ type: "object", ...OPEN }] } },
				enum: [literal],
				const: literal,
				default: literal,
				examples: [literal],
				anyOf: [{ type: "object", ...OPEN }],
			},
		],
		[
			"adds empty properties under draft-07 dependencies and 2019-09 contentSchema",
			{
				type: "object",
				properties: { body: { type: "string", contentSchema: { type: "object" } } },
				dependencies: { body: { type: "object" }, other: ["body"] },
			},
			{
				type: "object",
				properties: { body: { type: "string", contentSchema: { type: "object", ...OPEN } } },
				dependencies: { body: { type: "object", ...OPEN }, other: ["body"] },
			},
		],
		[
			"adds empty properties for a type array including object",
			{ type: ["object", "null"] },
			{ type: ["object", "null"], ...OPEN },
		],
		[
			"strips regex lookaround patterns",
			{
				type: "object",
				properties: {
					fileKey: { type: "string", pattern: "^(?!undefined$|null$)" },
					ending: { type: "string", pattern: "(?<=/)node$" },
					slug: { type: "string", pattern: "^[a-z0-9_-]+$" },
					literal: { type: "string", pattern: "\\(?!literal" },
					patternOnly: { pattern: "^(?!bad$)" },
					"^(?!property-name)": { type: "string" },
				},
				patternProperties: {
					"^(?!secret_)": { type: "string" },
					"(?<=/)node$": { type: "string" },
					"^x-": { type: "object" },
					"\\(?!literal": { type: "string" },
				},
				propertyNames: { pattern: "^(?!invalid$)" },
			},
			{
				type: "object",
				properties: {
					fileKey: { type: "string" },
					ending: { type: "string" },
					slug: { type: "string", pattern: "^[a-z0-9_-]+$" },
					literal: { type: "string", pattern: "\\(?!literal" },
					patternOnly: true,
					"^(?!property-name)": { type: "string" },
				},
				patternProperties: {
					".*": { anyOf: [{ type: "string" }, { type: "string" }] },
					"^x-": { type: "object", ...OPEN },
					"\\(?!literal": { type: "string" },
				},
				propertyNames: true,
			},
		],
		[
			"strips regex patterns with an unescaped [ inside a character class",
			{
				type: "object",
				properties: {
					nested: { type: "string", pattern: "^[^[\\]]*$" },
					escaped: { type: "string", pattern: "^[^\\[\\]]*$" },
					outside: { type: "string", pattern: "^\\[[a-z]+\\]$" },
					lookaheadLiteral: { type: "string", pattern: "^[(?=]+$" },
				},
				patternProperties: { "^[[]": { type: "string" }, "^\\[x\\]": { type: "number" } },
			},
			{
				type: "object",
				properties: {
					nested: { type: "string" },
					escaped: { type: "string", pattern: "^[^\\[\\]]*$" },
					outside: { type: "string", pattern: "^\\[[a-z]+\\]$" },
					lookaheadLiteral: { type: "string", pattern: "^[(?=]+$" },
				},
				patternProperties: { ".*": { type: "string" }, "^\\[x\\]": { type: "number" } },
			},
		],
		[
			"preserves a non-array oneOf verbatim",
			{ type: "object", oneOf: { type: "object" } },
			{ type: "object", oneOf: { type: "object" }, ...OPEN },
		],
		// Exclusive-required and property-constraining root unions are left to provider-specific handling.
		["preserves an exclusive-required root anyOf", exclusive, exclusive],
		[
			"does not flatten a nested exclusive-required anyOf",
			{ type: "object", properties: { out: exclusive } },
			{ type: "object", properties: { out: exclusive } },
		],
		["does not flatten a root union constraining existing properties", keyedUnion, keyedUnion],
		// #1179: z.unknown() emits {} — normalize to `true` in every schema position.
		[
			"normalizes {} additionalProperties to true",
			{ type: "object", additionalProperties: {} },
			{ type: "object", ...OPEN },
		],
		["normalizes {} items to true", { type: "array", items: {} }, { type: "array", items: true }],
		[
			"normalizes {} property schemas to true",
			{ type: "object", properties: { meta: {} }, required: ["meta"] },
			{ type: "object", properties: { meta: true }, required: ["meta"] },
		],
		[
			"normalizes {} anyOf branches to true",
			{ anyOf: [{}, { type: "string" }] },
			{ anyOf: [true, { type: "string" }] },
		],
		[
			"leaves non-empty and boolean schemas alone",
			{ type: "object", additionalProperties: { type: "string" }, unevaluatedProperties: false },
			{ type: "object", properties: {}, additionalProperties: { type: "string" }, unevaluatedProperties: false },
		],
	]);

	it("does not recurse infinitely on self-referential object schemas", () => {
		const circular: Schema = { type: "object", properties: {} };
		(circular.properties as Schema).self = circular;
		const sanitized = sanitizeSchemaForOpenAIResponses(circular);
		expect((sanitized.properties as Schema).self).toBe(sanitized);
		expect(sanitized.type).toBe("object");
	});
});

describe("enforceStrictSchema and tryEnforceStrictSchema", () => {
	it.each([
		["an enum-only root", { enum: ["draft", "published"] }, { type: "string", enum: ["draft", "published"] }],
		["a const-only root", { const: 7 }, { type: "number", enum: [7] }],
		["items without a type", { items: { type: "string" } }, { type: "array", items: { type: "string" } }],
	])("keeps strict mode for %s by inferring a concrete type", (_label, input, expected) => {
		expect(tryEnforceStrictSchema(input)).toMatchObject({ strict: true, schema: expected });
	});

	it("recurses into $defs and definitions when enforcing strict rules", () => {
		const strict = enforceStrictSchema({
			type: "object",
			properties: { payload: { $ref: "#/$defs/Payload" }, legacy: { $ref: "#/definitions/Legacy" } },
			required: ["payload", "legacy"],
			$defs: { Payload: { type: "object", properties: { value: { type: "string" } }, required: [] } },
			definitions: { Legacy: { type: "object", properties: { count: { type: "number" } }, required: [] } },
		});
		expect((strict.$defs as Schema).Payload).toMatchObject({ additionalProperties: false, required: ["value"] });
		expect((strict.definitions as Schema).Legacy).toMatchObject({ additionalProperties: false, required: ["count"] });
	});

	it("enforces strict object constraints inside tuple items", () => {
		const result = tryEnforceStrictSchema({
			type: "array",
			prefixItems: [
				{ type: "string" },
				{ type: "object", properties: { id: { type: "string" }, nickname: { type: "string" } }, required: ["id"] },
			],
		});
		expect(result.strict).toBe(true);
		expect((result.schema.prefixItems as Schema[])[1]).toMatchObject({
			additionalProperties: false,
			required: ["id", "nickname"],
			properties: { nickname: { anyOf: [{ type: "string" }, { type: "null" }] } },
		});
	});

	it("rebuilds a self-referential cycle on the strict-mode sanitized copy", () => {
		const circular: Schema = { type: "object", properties: {} };
		(circular.properties as Schema).self = circular;
		const strict = sanitizeSchemaForStrictMode(circular) as { properties: { self: unknown } };
		expect(strict).not.toBe(circular);
		expect(strict.properties.self).toBe(strict);
	});
});

const MFJS_FORBIDDEN_KEYWORDS = new Set([
	"const",
	"oneOf",
	"allOf",
	"nullable",
	"prefixItems",
	"minItems",
	"maxItems",
	"minLength",
	"maxLength",
	"pattern",
	"format",
	"minimum",
	"maximum",
	"exclusiveMinimum",
	"exclusiveMaximum",
	"multipleOf",
	"uniqueItems",
	"title",
	"$schema",
	"$comment",
]);

/** Walk schema-keyword positions only and fail on any keyword MFJS rejects. */
function assertMfjsValid(node: unknown, path = "$"): void {
	if (Array.isArray(node)) {
		node.forEach((entry, i) => assertMfjsValid(entry, `${path}[${i}]`));
		return;
	}
	if (typeof node === "boolean") throw new Error(`MFJS requires an object schema at ${path}`);
	if (typeof node !== "object" || node === null) return;
	const obj = node as Schema;
	for (const key in obj) {
		if (MFJS_FORBIDDEN_KEYWORDS.has(key)) throw new Error(`MFJS-forbidden keyword '${key}' at ${path}`);
	}
	if ("type" in obj && typeof obj.type !== "string")
		throw new Error(`MFJS requires a scalar string 'type' at ${path}`);
	if (Array.isArray(obj.enum) && obj.enum.some(value => typeof value !== "string" && typeof value !== "number")) {
		throw new Error(`MFJS enum admits only string/number at ${path}`);
	}
	const props = obj.properties as Schema | undefined;
	if (props && typeof props === "object")
		for (const key in props) assertMfjsValid(props[key], `${path}.properties.${key}`);
	if (Array.isArray(obj.anyOf)) assertMfjsValid(obj.anyOf, `${path}.anyOf`);
	if (obj.items !== undefined) assertMfjsValid(obj.items, `${path}.items`);
	if (obj.additionalProperties && typeof obj.additionalProperties === "object") {
		assertMfjsValid(obj.additionalProperties, `${path}.additionalProperties`);
	}
}

describe("normalizeSchemaForMoonshot", () => {
	const githubOp = {
		anyOf: [
			{ const: "pr_checkout", description: "github operation" },
			{ const: "pr_create", description: "github operation" },
		],
		description: "github operation",
	};
	const literal = { oneOf: [{ const: "literal-a" }, { const: "literal-b" }] };

	equalCases(normalizeSchemaForMoonshot, [
		[
			"collapses an anyOf of bare consts into a typed enum",
			githubOp,
			{ type: "string", enum: ["pr_checkout", "pr_create"], description: "github operation" },
		],
		[
			"infers a scalar type for a bare enum",
			{ enum: ["capabilities", "definition"] },
			{ type: "string", enum: ["capabilities", "definition"] },
		],
		[
			"keeps additionalProperties, type:null branches and default",
			{
				type: "object",
				properties: {
					env: { type: "object", additionalProperties: { type: "string" } },
					extra: { type: "object", additionalProperties: true },
					skip: { anyOf: [{ type: "number" }, { type: "null" }] },
					limit: { type: "integer", default: 10 },
				},
			},
			{
				type: "object",
				properties: {
					env: { type: "object", additionalProperties: { type: "string" } },
					extra: { type: "object", additionalProperties: true },
					skip: { anyOf: [{ type: "number" }, { type: "null" }] },
					limit: { type: "integer", default: 10 },
				},
			},
		],
		[
			"normalizes schema-valued additionalProperties without walking literal payloads",
			{ type: "object", additionalProperties: { oneOf: [{ const: 1 }, { const: 2 }] }, default: literal },
			{ type: "object", additionalProperties: { type: "number", enum: [1, 2] }, default: literal },
		],
		[
			"coerces boolean subschemas without changing boolean keywords",
			{ type: "object", properties: { allowed: true, forbidden: false }, additionalProperties: false },
			{ type: "object", properties: { allowed: {}, forbidden: {} }, additionalProperties: false },
		],
		["coerces a root true", true, {}],
		["coerces a root false", false, {}],
		// anyOf is the only MFJS combinator.
		[
			"folds oneOf into anyOf",
			{ oneOf: [{ type: "string" }, stringList], description: "query" },
			{ anyOf: [{ type: "string" }, stringList], description: "query" },
		],
		[
			"merges oneOf onto an existing anyOf",
			{ anyOf: [{ type: "boolean" }], oneOf: [{ type: "string" }] },
			{ anyOf: [{ type: "boolean" }, { type: "string" }] },
		],
		["reduces a type array to a scalar", { type: ["string", "null"] }, { type: "string" }],
		["strips the nullable keyword", { type: "string", nullable: true }, { type: "string" }],
		[
			"drops an enum that const-collapses to non-scalars, keeping the type",
			{ anyOf: [{ const: true }, { const: false }] },
			{ type: "boolean" },
		],
	]);

	it("strips array/string validators, spilling the human-meaningful ones into description", () => {
		const normalized = normalizeSchemaForMoonshot({
			type: "array",
			description: "globs",
			minItems: 1,
			maxItems: 10,
			items: { type: "string", maxLength: 256, pattern: "^x" },
		}) as Schema;
		expect(normalized.minItems).toBeUndefined();
		expect(normalized.maxItems).toBeUndefined();
		expect(String(normalized.description)).toContain("minItems");
		const items = normalized.items as Schema;
		expect(items.type).toBe("string");
		expect(items.maxLength).toBeUndefined();
		expect(items.pattern).toBeUndefined();
	});

	it("produces an MFJS-valid schema for the union of built-in tool shapes", () => {
		const normalized = normalizeSchemaForMoonshot({
			type: "object",
			properties: {
				op: githubOp,
				action: { enum: ["capabilities", "definition", "references"] },
				paths: { ...stringList, description: "globs", minItems: 1 },
				role: { type: "string", maxLength: 256 },
				skip: { anyOf: [{ type: "number" }, { type: "null" }] },
				env: { type: "object", additionalProperties: { type: "string" } },
				extra: { type: "object", additionalProperties: true },
			},
			required: ["op"],
			additionalProperties: false,
		});
		assertMfjsValid(normalized);
		const props = (normalized as { properties: Record<string, Schema> }).properties;
		expect(props.op).toEqual({ type: "string", enum: ["pr_checkout", "pr_create"], description: "github operation" });
		expect(props.action.type).toBe("string");
	});
});

describe("normalizeSchemaForFactoryDroid", () => {
	const stringOrList = [{ type: "string" }, stringList];
	const stringOrNumber = [{ type: "string" }, { type: "number" }];

	equalCases(normalizeSchemaForFactoryDroid, [
		[
			"keeps a union of different types as anyOf instead of a string with items",
			{ type: "object", properties: { model: { anyOf: [...stringOrList, { type: "null" }] } } },
			{ type: "object", properties: { model: { anyOf: stringOrList, nullable: true } } },
		],
		// anyOf never rides beside the node's own type or properties, and branches of different types never merge.
		[
			"drops anyOf beside own properties",
			{ type: "object", properties: { a: { type: "string" } }, anyOf: [{ type: "string" }, { type: "integer" }] },
			{ type: "object", properties: { a: { type: "string" } } },
		],
		["drops anyOf beside own type", { type: "string", anyOf: stringOrList }, { type: "string", nullable: false }],
		[
			"narrows to one branch type beside a keyword",
			{ format: "x", anyOf: stringOrList },
			{ format: "x", type: "string", nullable: false },
		],
		[
			"drops required names that narrowing a mixed union leaves undefined",
			{
				type: "object",
				properties: { x: { type: "string" } },
				anyOf: [{ type: "string" }, { type: "object", required: ["a"] }],
			},
			{ type: "object", properties: { x: { type: "string" } }, nullable: false },
		],
		[
			"keeps the stricter bound when allOf and a union both set it",
			{
				anyOf: [
					{ type: "number", minimum: 5 },
					{ type: "number", minimum: 10 },
				],
				allOf: [{ type: "number", minimum: 0 }],
			},
			{ type: "number", minimum: 5, nullable: false },
		],
		// allOf fields count when deciding whether anyOf can stay.
		[
			"narrows anyOf by a sibling allOf type",
			{ anyOf: stringOrNumber, allOf: [{ type: "string" }] },
			{ type: "string", nullable: false },
		],
		[
			"narrows a nested allOf union",
			{ allOf: [{ anyOf: stringOrNumber }, { type: "string" }] },
			{ type: "string", nullable: false },
		],
		[
			"narrows a union property merged across allOf",
			{
				allOf: [
					{ type: "object", properties: { x: { anyOf: stringOrNumber } } },
					{ type: "object", properties: { x: { type: "string" } } },
				],
			},
			{ type: "object", properties: { x: { type: "string", nullable: false } } },
		],
		[
			"intersects two mixed unions joined by allOf",
			{ allOf: [{ anyOf: stringOrNumber }, { anyOf: [{ type: "string", pattern: "^x$" }, { type: "boolean" }] }] },
			{ type: "string", pattern: "^x$", nullable: false },
		],
		[
			"keeps both surviving pairings of intersected unions",
			{ allOf: [{ anyOf: stringOrNumber }, { anyOf: [{ type: "string" }, { type: "number", minimum: 3 }] }] },
			{ anyOf: [{ type: "string" }, { type: "number", minimum: 3 }] },
		],
		// Enum conjunction admits only values both sides allow.
		[
			"intersects enums",
			{
				allOf: [
					{ anyOf: [{ type: "string", enum: ["a", "b"] }, { type: "number" }] },
					{ anyOf: [{ type: "string", enum: ["b", "c"] }, { type: "boolean" }] },
				],
			},
			{ type: "string", enum: ["b"], nullable: false },
		],
		// A typed branch of another type lends no `items` to a string through an untyped sibling.
		[
			"narrows untyped branches",
			{ anyOf: [{}, stringList], allOf: [{ type: "string" }] },
			{ type: "string", nullable: false },
		],
		// The union's pattern is narrower than a match-all an allOf merged in first.
		[
			"keeps the union pattern",
			{ anyOf: [{ type: "string", pattern: "^a$" }], allOf: [{ type: "string", pattern: ".*" }] },
			{ type: "string", pattern: "^a$", nullable: false },
		],
		[
			"drops required names a mixed-union branch does not define",
			{ anyOf: [{ type: "object", required: ["a"] }, { type: "string" }] },
			{ anyOf: [{ type: "object" }, { type: "string" }] },
		],
		[
			"drops inherited-name required entries",
			{
				anyOf: [
					{ type: "object", properties: { a: { type: "string" } }, required: ["constructor"] },
					{ type: "string" },
				],
			},
			{ anyOf: [{ type: "object", properties: { a: { type: "string" } } }, { type: "string" }] },
		],
		[
			"merges an untyped branch into its typed sibling",
			{ type: "object", properties: { value: { anyOf: [{ type: "string" }, {}] } } },
			{ type: "object", properties: { value: { type: "string", nullable: false } } },
		],
	]);

	it("narrows collapsed object branches inside allOf", () => {
		const normalized = normalizeSchemaForFactoryDroid({
			allOf: [
				{
					anyOf: [
						{ type: "object", properties: { y: { anyOf: stringOrNumber } } },
						{ type: "object", properties: { y: { type: "string" } } },
						{ type: "string" },
					],
				},
				{ type: "object" },
			],
		}) as { properties: Schema };
		expect(normalized.properties.y).toEqual({ type: "string", nullable: false });
	});

	it.each([
		// Parent required survives an anyOf collapse; union-only fields are not required.
		[
			"anyOf",
			[
				{ properties: { x: { type: "string" } }, required: ["x"] },
				{ properties: { y: { type: "number" } }, required: ["y"] },
			],
			["mode", "x", "y"],
			["mode"],
		],
		// A union field is required only when every branch requires it.
		[
			"oneOf",
			[
				{ properties: { id: { type: "string" }, x: { type: "string" } }, required: ["id", "x"] },
				{ properties: { id: { type: "string" }, y: { type: "number" } }, required: ["y", "id"] },
			],
			["id", "mode", "x", "y"],
			["mode", "id"],
		],
		// allOf still unions required.
		[
			"allOf",
			[
				{ properties: { x: { type: "string" } }, required: ["x"] },
				{ properties: { y: { type: "number" } }, required: ["y"] },
			],
			["mode", "x", "y"],
			["mode", "x", "y"],
		],
	])("merges %s object branches into parent properties and required", (combinator, branches, keys, required) => {
		const normalized = normalizeSchemaForFactoryDroid({
			type: "object",
			properties: { mode: { type: "string" } },
			required: ["mode"],
			[combinator]: branches,
		}) as { properties: Schema; required: string[] };
		expect(Object.keys(normalized.properties).sort()).toEqual(keys);
		expect(normalized.required).toEqual(required);
	});
});

// ---------------------------------------------------------------------------
// stripResidualCombiners
// ---------------------------------------------------------------------------

describe("stripResidualCombiners", () => {
	it("collapses identical anyOf variants to the underlying type", () => {
		const stripped = stripResidualCombiners({
			anyOf: [
				{ type: "string", minLength: 1 },
				{ type: "string", minLength: 1 },
			],
			oneOf: [
				{ type: "string", pattern: "^a" },
				{ type: "string", pattern: "^a" },
			],
		}) as Record<string, unknown>;

		expect(stripped.type).toBe("string");
		expect(stripped.anyOf).toBeUndefined();
		expect(stripped.oneOf).toBeUndefined();
		expect(stripped.minLength).toBe(1);
		expect(stripped.pattern).toBe("^a");
	});

	it("strips residual combiners to a fixpoint at the same node", () => {
		const normalized = stripResidualCombiners({
			anyOf: [
				{ type: "string", description: "A" },
				{ type: "string", description: "B" },
			],
			oneOf: [{ type: "number" }, { type: "number" }],
		}) as Record<string, unknown>;

		expect(normalized.anyOf).toBeUndefined();
		expect(normalized.oneOf).toBeUndefined();
	});

	it("drops array-only keys when mixed-type collapse picks string from anyOf fixpoint", () => {
		const stripped = stripResidualCombiners({
			anyOf: [{ type: "string" }, { type: "array", items: { type: "string" } }],
			description: "pr number, url, or branch",
		}) as Record<string, unknown>;

		expect(stripped.type).toBe("string");
		expect(stripped.items).toBeUndefined();
		expect(stripped.anyOf).toBeUndefined();
		expect(stripped.description).toBe("pr number, url, or branch");
	});
});

// ---------------------------------------------------------------------------
// normalizeSchemaForCCA
// ---------------------------------------------------------------------------

describe("normalizeSchemaForCCA", () => {
	it("collapses same-type anyOf variants when mixed-type collapse bails out", () => {
		const prepared = normalizeSchemaForCCA({
			type: "object",
			properties: {
				value: {
					anyOf: [
						{ type: "string", description: "first" },
						{ type: "string", minLength: 2 },
					],
				},
			},
			required: ["value"],
		}) as {
			properties?: Record<string, Record<string, unknown>>;
		};

		const valueSchema = prepared.properties?.value;
		expect(valueSchema?.type).toBe("string");
		expect(valueSchema?.anyOf).toBeUndefined();
	});

	it("applies Google unsupported-key stripping before CCA-specific normalization", () => {
		const sanitized = normalizeSchemaForCCA({
			type: "object",
			additionalProperties: false,
			properties: {
				config: {
					type: "object",
					additionalProperties: false,
				},
				name: {
					type: "string",
					minLength: 2,
					pattern: "^[a-z]+$",
				},
			},
			required: ["config", "name"],
		});

		expect(sanitized).toEqual({
			type: "object",
			properties: {
				config: {
					type: "object",
					properties: {},
				},
				name: {
					type: "string",
					description: '{minLength: 2, pattern: "^[a-z]+$"}',
				},
			},
			required: ["config", "name"],
		});
	});

	it("strips annotation keywords (deprecated, readOnly, writeOnly, $comment) that Cloud Code Assist rejects", () => {
		// MCP servers (e.g. Stitch's screen tools) annotate parameters with
		// `deprecated: true`; CCA's protojson has no such Schema field and
		// rejects the whole request with 400 "Cannot find field".
		const sanitized = normalizeSchemaForCCA({
			type: "object",
			properties: {
				projectId: { type: "string", deprecated: true, readOnly: true },
				screenId: { type: "string", writeOnly: true, $comment: "internal id" },
				name: { type: "string" },
			},
			required: ["name"],
		});

		expect(sanitized).toEqual({
			type: "object",
			properties: {
				projectId: { type: "string" },
				screenId: { type: "string" },
				name: { type: "string" },
			},
			required: ["name"],
		});
	});

	it("lifts stripped validation keywords into description", () => {
		const normalized = normalizeSchemaForCCA({
			type: "string",
			pattern: "^\\d+$",
			minLength: 1,
			maxLength: 8,
			description: "ID",
		}) as Record<string, unknown>;

		expect(normalized.pattern).toBeUndefined();
		expect(normalized.minLength).toBeUndefined();
		expect(normalized.maxLength).toBeUndefined();
		expect(normalized.description).toBe('ID\n\n{pattern: "^\\\\d+$", minLength: 1, maxLength: 8}');
	});

	it("merges object unions the same way in shared and gemini-cli Antigravity paths", () => {
		const parameters = {
			anyOf: [
				{
					type: "object",
					properties: {
						shared: { type: "string" },
						a: { type: "string" },
					},
					required: ["shared"],
				},
				{
					type: "object",
					properties: {
						shared: { type: "string" },
						b: { type: "number" },
					},
					required: ["shared"],
				},
			],
		} as TJsonSchema;
		const tools: Tool[] = [{ name: "merge_test", description: "Merge test", parameters }];

		const sharedTools = convertTools(tools, createGoogleCliModel("claude-sonnet-4-5"));
		const sharedDeclaration = sharedTools?.[0]?.functionDeclarations[0] as Record<string, unknown>;

		const context: Context = {
			messages: [{ role: "user", content: "hello", timestamp: 0 }],
			tools,
		};
		const antigravityRequest = buildRequest(createGoogleCliModel("gemini-2.5-pro"), context, "project", {}, true);
		const antigravityDeclaration = antigravityRequest.request.tools?.[0]?.functionDeclarations[0] as Record<
			string,
			unknown
		>;

		const expected = {
			type: "object",
			properties: {
				shared: { type: "string" },
				a: { type: "string" },
				b: { type: "number" },
			},
			required: ["shared"],
		};
		expect(sharedDeclaration.parameters).toEqual(expected);
		// Antigravity sends protobuf-encoded schemas: same merged shape, upper-case type enums.
		expect(antigravityDeclaration.parameters).toEqual({
			type: "OBJECT",
			properties: {
				shared: { type: "STRING" },
				a: { type: "STRING" },
				b: { type: "NUMBER" },
			},
			required: ["shared"],
		});
		expect(antigravityDeclaration.parametersJsonSchema).toBeUndefined();
	});

	it("does not retain stale required keys after an object-union anyOf merge", () => {
		const prepared = normalizeSchemaForCCA({
			required: ["a"],
			anyOf: [
				{
					type: "object",
					properties: { a: { type: "string" } },
					required: ["a"],
				},
				{
					type: "object",
					properties: { b: { type: "number" } },
					required: ["b"],
				},
			],
		}) as Record<string, unknown>;

		expect(prepared).toEqual({
			type: "object",
			properties: {
				a: { type: "string" },
				b: { type: "number" },
			},
		});
	});

	it("preserves required intersection when merging object anyOf variants with overlapping keys", () => {
		const schema = {
			type: "object",
			properties: {
				profile: {
					anyOf: [
						{
							type: "object",
							properties: {
								id: { type: "string" },
								name: { type: "string" },
							},
							required: ["id", "name"],
						},
						{
							type: "object",
							properties: {
								id: { type: "string" },
								age: { type: "number" },
							},
							required: ["id", "age"],
						},
					],
				},
			},
			required: ["profile"],
		} as const;

		const normalized = normalizeSchemaForCCA(schema) as {
			properties?: {
				profile?: {
					type?: string;
					properties?: Record<string, unknown>;
					required?: string[];
				};
			};
		};
		const profile = normalized.properties?.profile;

		expect(profile?.type).toBe("object");
		expect(Object.keys(profile?.properties ?? {}).sort()).toEqual(["age", "id", "name"]);
		expect(profile?.required).toEqual(["id"]);
	});

	it("does not recurse infinitely when preparing a schema with a circular object graph", () => {
		const circular: Record<string, unknown> = {
			type: "object",
			properties: {},
		};
		(circular.properties as Record<string, unknown>).self = circular;

		expect(normalizeSchemaForCCA(circular)).toEqual({
			type: "object",
			properties: {
				self: {},
			},
		});
	});

	it("falls back to an empty object schema when the normalized schema is AJV-invalid", () => {
		const ajvInvalid = {
			type: "invalid-type-token",
		} as Record<string, unknown>;

		expect(normalizeSchemaForCCA(ajvInvalid)).toEqual({
			type: "object",
			properties: {},
		});
	});

	it("strips array-only keys when mixed-type collapse picks a non-array type", () => {
		// Regression: anyOf [{type:"string"}, {type:"array", items:{type:"string"}}]
		// collapsed to {type:"string", items:{type:"string"}} which is invalid.
		// The fix filters mergedVariantFields against the chosen type's allowed keys.
		const normalized = normalizeSchemaForCCA({
			anyOf: [{ type: "string" }, { type: "array", items: { type: "string" } }],
			description: "pr number, url, or branch",
		});

		expect(normalized).toEqual({
			type: "string",
			description: "pr number, url, or branch",
		});
	});

	it("keeps mixed unions when branch validation spill differs from the parent description", () => {
		const normalized = normalizeSchemaForCCA({
			anyOf: [{ type: "string" }, { type: "array", minItems: 1, items: { type: "string" } }],
			description: "Optional result type",
		}) as Record<string, unknown>;

		expect(normalized.type).toBe("string");
		expect(normalized.anyOf).toBeUndefined();
		expect(normalized.description).toBe("Optional result type\n\n{minItems: 1}");
	});

	it("strips sibling type-specific keys copied from parent when mixed-type collapse picks opposing type", () => {
		// Edge case: parent has a sibling `items` outside the anyOf,
		// and the chosen type is string. The sibling must be stripped.
		const normalized = normalizeSchemaForCCA({
			anyOf: [{ type: "string" }, { type: "array", items: { type: "number" } }],
			items: { type: "string" },
			description: "pr number, url, or branch",
		});

		expect(normalized).toEqual({
			type: "string",
			description: "pr number, url, or branch",
		});
	});

	it("keeps CCA incompatibility passes out of literal defaults", () => {
		const literal = {
			nullable: true,
			allOf: [{ type: "object" }],
			oneOf: [{ type: "string" }, { type: "number" }],
		};
		expect(
			normalizeSchemaForCCA({
				type: "object",
				properties: { value: { oneOf: [{ type: "string" }, { type: "string" }] } },
				default: literal,
			}),
		).toEqual({ type: "object", properties: { value: { type: "string" } }, default: literal });
	});

	equalCases(normalizeSchemaForCCA, [
		[
			"strips the MCP x-mcp-header transport annotation",
			{
				type: "object",
				properties: { owner: { type: "string", "x-mcp-header": "owner" } },
				required: ["owner"],
			},
			{ type: "object", properties: { owner: { type: "string" } }, required: ["owner"] },
		],
		[
			"strips draft-2019 conditional keywords",
			{
				type: "object",
				properties: { propertyValue: true },
				dependentSchemas: { hasFoo: true },
				dependentRequired: { hasFoo: ["propertyValue"] },
			},
			{ type: "object", properties: { propertyValue: {} } },
		],
		[
			"spills uniqueItems and drops content validation keywords",
			{
				type: "object",
				properties: {
					tags: { type: "array", items: { type: "string" }, uniqueItems: true, description: "List of tags" },
					data: { type: "string", contentEncoding: "base64", contentMediaType: "image/png" },
				},
			},
			{
				type: "object",
				properties: {
					tags: { type: "array", items: { type: "string" }, description: "List of tags\n\n{uniqueItems: true}" },
					data: { type: "string" },
				},
			},
		],
		["falls back when a false root produces unsupported `not`", false, { type: "object", properties: {} }],
		[
			"falls back when a false property produces unsupported `not`",
			{ type: "object", properties: { attributeValue: false } },
			{ type: "object", properties: {} },
		],
		[
			"keeps a property literally named `not`",
			{ type: "object", properties: { not: { type: "string" } } },
			{ type: "object", properties: { not: { type: "string" } } },
		],
	]);
});
