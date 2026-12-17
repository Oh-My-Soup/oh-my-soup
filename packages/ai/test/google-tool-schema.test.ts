import { describe, expect, it } from "bun:test";
import { convertTools } from "@oh-my-soup/pi-ai/providers/google-shared";
import type { Model, TJsonSchema, Tool } from "@oh-my-soup/pi-ai/types";
import {
	normalizeSchemaForCCA,
	normalizeSchemaForCCAProtobuf,
	normalizeSchemaForGoogle,
} from "@oh-my-soup/pi-ai/utils/schema";
import { buildModel } from "@oh-my-soup/pi-catalog/build";

function createModel(id: string): Model<"google-gemini-cli"> {
	return buildModel({
		id,
		name: id,
		api: "google-gemini-cli",
		provider: "google-antigravity",
		baseUrl: "https://example.com",
		reasoning: false,
		input: ["text"],
		cost: {
			input: 0,
			output: 0,
			cacheRead: 0,
			cacheWrite: 0,
		},
		contextWindow: 200000,
		maxTokens: 8192,
	});
}

describe("Google tool schema conversion", () => {
	it.each([
		[{ type: ["string", "null"] }, { type: "string", nullable: true }],
		[{ type: "null" }, { nullable: true }],
		[
			{ anyOf: [{ type: "string", title: "Name" }, { type: "null" }] },
			{ type: "string", title: "Name", nullable: true },
		],
		[
			{ type: "string", const: "FOO" },
			{ type: "string", enum: ["FOO"] },
		],
		[{ type: "integer", const: 123 }, { type: "integer" }],
	])("normalizes %j", (schema, expected) => {
		expect(normalizeSchemaForGoogle(schema)).toEqual(expected);
	});

	it("splits a multi-type array into typed anyOf branches instead of leaving `items` on a string", () => {
		// Stencil Carly's canvas_edit `from`/`to`: a shape ref or an [x, y] point. Collapsing to
		// `{ type: "string", items }` made Gemini reject the request (`items: field predicate
		// failed: $type == Type.ARRAY`).
		const end = { type: ["string", "array", "null"], items: { type: "number" }, description: "Ref or point." };

		expect(normalizeSchemaForGoogle(end)).toEqual({
			description: "Ref or point.",
			nullable: true,
			anyOf: [{ type: "string" }, { type: "array", items: { type: "number" } }],
		});
		// CCA cannot carry anyOf: the first type wins without the array branch's keywords.
		expect(normalizeSchemaForCCA(end)).toEqual({ type: "string", description: "Ref or point." });
	});

	it("strips unsupported fields and infers enum type in parametersJsonSchema", () => {
		const values = ["definition", "references", "code_actions"];
		const parameters: TJsonSchema = {
			type: "object",
			properties: { action: { enum: values } },
			required: ["action"],
			additionalProperties: false,
		};
		const tools: Tool[] = [{ name: "lsp", description: "LSP tool", parameters }];
		const declaration = convertTools(tools, createModel("gemini-2.5-pro"))?.[0]?.functionDeclarations[0] as Record<
			string,
			unknown
		>;
		expect(declaration.parametersJsonSchema).toEqual({
			type: "object",
			properties: { action: { type: "string", enum: values } },
			required: ["action"],
		});
	});

	it.each([{ enum: [1] }, { type: "object", properties: { value: { enum: [1] } } }, { any_of: [{ const: 1 }] }])(
		"drops a negation containing an unrepresentable enum: %j",
		schema => {
			expect(normalizeSchemaForGoogle({ not: schema })).toEqual({});
		},
	);

	it("propagates property order through refs, array items, properties and unions", () => {
		const object = { type: "object", properties: { foo: { type: "string" }, bar: { type: "string" } } };
		const ordered = { ...object, propertyOrdering: ["foo", "bar"] };
		const scalar = { type: "string" };
		const array = { type: "array", items: object };
		const schema = {
			type: "object",
			$defs: { Foo: object },
			properties: { ref: { $ref: "#/$defs/Foo" }, list: array, union: { anyOf: [object, scalar] }, direct: object },
		};
		expect(normalizeSchemaForGoogle(schema)).toEqual({
			type: "object",
			propertyOrdering: ["ref", "list", "union", "direct"],
			properties: {
				ref: ordered,
				list: { ...array, items: ordered },
				union: { anyOf: [ordered, scalar] },
				direct: ordered,
			},
		});
	});

	it("breaks $ref cycles by emitting an empty schema at the recursion point", () => {
		const schema = {
			type: "object",
			properties: {
				recursive: { $ref: "#/$defs/RecursiveObject" },
			},
			$defs: {
				RecursiveObject: {
					type: "object",
					properties: {
						self: { $ref: "#/$defs/RecursiveObject" },
					},
				},
			},
		} as const;

		expect(normalizeSchemaForGoogle(schema)).toEqual({
			type: "object",
			properties: {
				recursive: {
					type: "object",
					properties: { self: {} },
				},
			},
		});
	});

	it("does not overwrite an existing propertyOrdering", () => {
		const custom = ["code", "symbol", "name"];
		const schema = {
			type: "object",
			properties: {
				name: { type: "string" },
				code: { type: "string" },
				symbol: { type: "string" },
			},
			propertyOrdering: [...custom],
		} as const;

		const sanitized = normalizeSchemaForGoogle(schema) as Record<string, unknown>;
		expect(sanitized.propertyOrdering).toEqual(custom);
	});

	it("normalizes snake_case schema field names to camelCase", () => {
		const schema = {
			type: "object",
			properties: {
				foo: { type: "string" },
				bar: { type: "string" },
			},
			property_ordering: ["bar", "foo"],
		} as const;

		const sanitized = normalizeSchemaForGoogle(schema) as Record<string, unknown>;
		expect(sanitized.propertyOrdering).toEqual(["bar", "foo"]);
		expect(sanitized.property_ordering).toBeUndefined();
	});

	it("lets snake_case overwrite an existing camelCase entry on collision", () => {
		const schema = {
			anyOf: [{ type: "string" }],
			any_of: [{ type: "integer" }, { type: "number" }],
		} as const;

		const sanitized = normalizeSchemaForGoogle(schema) as Record<string, unknown>;
		expect(sanitized.anyOf).toEqual([{ type: "integer" }, { type: "number" }]);
		expect(sanitized.any_of).toBeUndefined();
	});
});

describe("CCA protobuf tool schemas", () => {
	it("encodes nested schema types without changing property names, enum literals, or caller schemas", () => {
		const input = {
			type: "object",
			properties: {
				type: { type: "string", enum: ["object", "array"] },
				properties: { type: "array", items: { type: "object", properties: { count: { type: "integer" } } } },
			},
		};
		const original = structuredClone(input);
		expect(normalizeSchemaForCCAProtobuf(input)).toEqual({
			type: "OBJECT",
			properties: {
				type: { type: "STRING", enum: ["object", "array"] },
				properties: { type: "ARRAY", items: { type: "OBJECT", properties: { count: { type: "INTEGER" } } } },
			},
		});
		expect(input).toEqual(original);
	});

	it("keeps the shared JSON-schema fallback usable after protobuf conversion", () => {
		const invalid = { type: "invalid-schema-type" };
		expect(normalizeSchemaForCCAProtobuf(invalid)).toEqual({ type: "OBJECT", properties: {} });
		expect(normalizeSchemaForCCA(invalid)).toEqual({ type: "object", properties: {} });
	});
});

describe("Cloud Code Assist Claude tool schema conversion", () => {
	it("strips nullable keyword and collapses type arrays for CCA Claude", () => {
		const schema = {
			type: "object",
			properties: {
				value: {
					type: ["string", "null"],
					nullable: true,
				},
			},
		} as unknown;

		// scalarizeTypeArrays converts type array to scalar + nullable,
		// then stripNullableKeyword removes the nullable marker.
		expect(normalizeSchemaForCCA(schema)).toEqual({
			type: "object",
			properties: {
				value: {
					type: "string",
				},
			},
		});
	});

	it("strips propertyNames before sending legacy CCA parameters", () => {
		const schema = {
			type: "object",
			properties: {
				env: {
					type: "object",
					propertyNames: { type: "string", pattern: "^[A-Z_]+$" },
					additionalProperties: { type: "string" },
				},
			},
		} as unknown;

		expect(normalizeSchemaForCCA(schema)).toEqual({
			type: "object",
			properties: {
				env: {
					type: "object",
					properties: {},
				},
			},
		});
	});

	it("strips schema keywords inside a property literally named properties", () => {
		// Regression: the Resend MCP `create_contact` tool exposes a property
		// literally named `properties`. The walker must not treat that property's
		// value schema as a properties map — otherwise nested `propertyNames` /
		// `additionalProperties` keywords leak to the CCA wire and get rejected
		// with `Unknown name "propertyNames"` (HTTP 400).
		const schema = {
			type: "object",
			properties: {
				properties: {
					description: "Custom property key-value pairs",
					type: "object",
					propertyNames: { type: "string" },
					additionalProperties: { type: "string" },
					properties: {},
				},
			},
		} as unknown;

		expect(normalizeSchemaForCCA(schema)).toEqual({
			type: "object",
			properties: {
				properties: {
					description: "Custom property key-value pairs",
					type: "object",
					properties: {},
				},
			},
		});
	});

	it("uses sanitized parameters for claude models with deterministic output", () => {
		const parameters = {
			type: "object",
			properties: {
				value: {
					type: ["string", "null"],
					nullable: true,
				},
			},
			required: ["value"],
		} as TJsonSchema;
		const tools: Tool[] = [{ name: "test_tool", description: "Test tool", parameters }];
		const model = createModel("claude-sonnet-4-5");

		const first = convertTools(tools, model);
		const second = convertTools(tools, model);
		const declaration = first?.[0]?.functionDeclarations[0] as Record<string, unknown>;

		expect(first).toEqual(second);
		expect(declaration.parameters).toEqual({
			type: "object",
			properties: {
				value: {
					type: "string",
				},
			},
			required: ["value"],
		});
		expect(declaration.parametersJsonSchema).toBeUndefined();
	});

	it("collapses mixed-type anyOf to first non-null type for claude parameters", () => {
		const parameters = {
			type: "object",
			properties: {
				lines: {
					anyOf: [{ type: "array", items: { type: "string" } }, { type: "string" }, { type: "null" }],
				},
			},
			required: ["lines"],
		} as TJsonSchema;
		const tools: Tool[] = [{ name: "test_tool", description: "Test tool", parameters }];
		const claudeModel = createModel("claude-sonnet-4-5");
		const geminiModel = createModel("gemini-2.5-pro");

		const claudeFirst = convertTools(tools, claudeModel);
		const claudeSecond = convertTools(tools, claudeModel);
		const claudeDeclaration = claudeFirst?.[0]?.functionDeclarations[0] as Record<string, unknown>;
		const geminiDeclaration = convertTools(tools, geminiModel)?.[0]?.functionDeclarations[0] as Record<
			string,
			unknown
		>;

		expect(claudeFirst).toEqual(claudeSecond);
		// Lossy collapse: array|string|null narrows to array (first non-null type)
		expect(claudeDeclaration.parameters).toEqual({
			type: "object",
			properties: {
				lines: {
					type: "array",
					items: { type: "string" },
				},
			},
			required: ["lines"],
		});
		expect(JSON.stringify(claudeDeclaration.parameters)).not.toContain('"anyOf"');
		expect(JSON.stringify(claudeDeclaration.parameters)).not.toContain('"oneOf"');
		expect(claudeDeclaration.parametersJsonSchema).toBeUndefined();
		expect(
			(geminiDeclaration.parametersJsonSchema as { properties?: Record<string, unknown> })?.properties?.lines,
		).toEqual(normalizeSchemaForGoogle((parameters as { properties: { lines: unknown } }).properties.lines));
	});

	it("collapses mixed anyOf with shared metadata for edit-style lines fields", () => {
		const parameters = {
			type: "object",
			properties: {
				edits: {
					type: "array",
					items: {
						type: "object",
						properties: {
							lines: {
								anyOf: [
									{
										type: "array",
										description: "content (preferred format)",
										items: { type: "string" },
									},
									{ type: "string" },
									{ type: "null" },
								],
							},
						},
					},
				},
			},
		} as TJsonSchema;
		const tools: Tool[] = [{ name: "edit", description: "Edit tool", parameters }];
		const model = createModel("claude-sonnet-4-5");

		const declaration = convertTools(tools, model)?.[0]?.functionDeclarations[0] as Record<string, unknown>;
		const linesSchema = ((
			(declaration.parameters as { properties?: Record<string, unknown> })?.properties?.edits as {
				items?: { properties?: Record<string, unknown> };
			}
		)?.items?.properties?.lines ?? null) as Record<string, unknown> | null;

		// Lossy collapse: array|string|null narrows to array (first non-null type)
		expect(linesSchema).toEqual({
			type: "array",
			description: "content (preferred format)",
			items: { type: "string" },
		});
		expect(JSON.stringify(declaration.parameters)).not.toContain('"anyOf"');
	});
	it("collapses mixed unions for todo-style nullable content fields", () => {
		const parameters = {
			type: "object",
			properties: {
				ops: {
					type: "array",
					items: {
						type: "object",
						properties: {
							content: {
								anyOf: [{ type: "string", description: "Updated task description" }, { type: "null" }],
							},
						},
					},
				},
			},
		} as TJsonSchema;
		const tools: Tool[] = [{ name: "todo", description: "Todo tool", parameters }];
		const model = createModel("claude-sonnet-4-5");

		const declaration = convertTools(tools, model)?.[0]?.functionDeclarations[0] as Record<string, unknown>;
		const contentSchema = ((
			(declaration.parameters as { properties?: Record<string, unknown> })?.properties?.ops as {
				items?: { properties?: Record<string, unknown> };
			}
		)?.items?.properties?.content ?? null) as Record<string, unknown> | null;

		// string|null collapses cleanly to string (single non-null type)
		expect(contentSchema).toEqual({
			type: "string",
			description: "Updated task description",
		});
		expect(JSON.stringify(declaration.parameters)).not.toContain('"anyOf"');
	});
	it("preserves nullable unions as optional properties instead of full fallback", () => {
		const parameters = {
			type: "object",
			properties: {
				value: {
					anyOf: [{ enum: ["A", "B"] }, { type: "null" }],
				},
			},
			required: ["value"],
		} as TJsonSchema;
		const tools: Tool[] = [{ name: "test_tool", description: "Test tool", parameters }];
		const claudeModel = createModel("claude-sonnet-4-5");
		const geminiModel = createModel("gemini-2.5-pro");

		const claudeDeclaration = convertTools(tools, claudeModel)?.[0]?.functionDeclarations[0] as Record<
			string,
			unknown
		>;
		const geminiDeclaration = convertTools(tools, geminiModel)?.[0]?.functionDeclarations[0] as Record<
			string,
			unknown
		>;

		expect(claudeDeclaration.parameters).toEqual({
			type: "object",
			properties: {
				value: { enum: ["A", "B"], type: "string" },
			},
			required: [],
		});
		expect(JSON.stringify(claudeDeclaration.parameters)).not.toContain('"anyOf"');
		expect(
			(geminiDeclaration.parametersJsonSchema as { properties?: Record<string, unknown> })?.properties?.value,
		).toEqual(normalizeSchemaForGoogle((parameters as { properties: { value: unknown } }).properties.value));
	});

	it("unions same-type enum branches losslessly for CCA Claude instead of falling back", () => {
		// With a `type` now inferred onto each bare-enum branch, an anyOf of two
		// same-type enums is no longer an "unresolved union": the branches collapse
		// by unioning their members (A,B,C,D) rather than falling back to the
		// minimal object schema, so no allowed value is silently dropped.
		const parameters = {
			type: "object",
			properties: {
				value: {
					anyOf: [{ enum: ["A", "B"] }, { enum: ["C", "D"] }],
				},
			},
			required: ["value"],
		} as TJsonSchema;
		const tools: Tool[] = [{ name: "test_tool", description: "Test tool", parameters }];
		const claudeModel = createModel("claude-sonnet-4-5");

		const claudeDeclaration = convertTools(tools, claudeModel)?.[0]?.functionDeclarations[0] as Record<
			string,
			unknown
		>;

		expect(claudeDeclaration.parameters).toEqual({
			type: "object",
			properties: {
				value: { type: "string", enum: ["A", "B", "C", "D"] },
			},
			required: ["value"],
		});
	});

	it("broadens a mixed enum/unconstrained same-type union without narrowing for CCA Claude", () => {
		// Regression: once each branch carries an inferred `type`, an `enum` branch
		// and an unconstrained branch of the same type look collapsible. The
		// unconstrained branch is broader, so the collapse must keep it (any string)
		// and never narrow to the enum branch's members.
		const parameters = {
			type: "object",
			properties: {
				value: {
					anyOf: [{ enum: ["A"] }, { type: "string" }],
				},
			},
			required: ["value"],
		} as TJsonSchema;
		const tools: Tool[] = [{ name: "test_tool", description: "Test tool", parameters }];
		const claudeModel = createModel("claude-sonnet-4-5");

		const claudeDeclaration = convertTools(tools, claudeModel)?.[0]?.functionDeclarations[0] as Record<
			string,
			unknown
		>;

		const value = (claudeDeclaration.parameters as { properties: { value: Record<string, unknown> } }).properties
			.value;
		expect(value).toEqual({ type: "string" });
		expect(value).not.toHaveProperty("enum");
	});

	it("falls back when CCA schema meta-validation catches malformed keywords", () => {
		const parameters = {
			type: "object",
			properties: {
				mode: { type: "string", enum: ["read", "read"] },
			},
			required: ["mode"],
		} as unknown;

		expect(normalizeSchemaForCCA(parameters)).toEqual({
			type: "object",
			properties: {},
		});
	});

	it("infers enum type through convertTools for both claude (parameters) and gemini (parametersJsonSchema)", () => {
		const parameters = {
			type: "object",
			properties: {
				action: { enum: ["definition", "references", "code_actions"] },
			},
			required: ["action"],
		} as unknown as TJsonSchema;
		const tools: Tool[] = [{ name: "lsp", description: "LSP tool", parameters }];

		const claudeDeclaration = convertTools(tools, createModel("claude-sonnet-4-5"))?.[0]
			?.functionDeclarations[0] as Record<string, unknown>;
		expect((claudeDeclaration.parameters as { properties: { action: unknown } }).properties.action).toEqual({
			type: "string",
			enum: ["definition", "references", "code_actions"],
		});

		const geminiDeclaration = convertTools(tools, createModel("gemini-2.5-pro"))?.[0]
			?.functionDeclarations[0] as Record<string, unknown>;
		expect((geminiDeclaration.parametersJsonSchema as { properties: { action: unknown } }).properties.action).toEqual(
			{
				type: "string",
				enum: ["definition", "references", "code_actions"],
			},
		);
	});
});
