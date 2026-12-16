import { MAX_VALUES } from "./protocol";

const MAX_LENGTH = 1024;
const MAX_DEPTH = 32;
const MAX_OPERATIONS = 128;

type Sample<T> = (x: number, y: number, i: number, n: number) => T;
interface Scalar {
	slang: string;
	depth: number;
	predicate?: false;
	evaluate: Sample<number>;
}
interface Predicate {
	slang: string;
	depth: number;
	predicate: true;
	evaluate: Sample<boolean>;
}
type Node = Scalar | Predicate;
type Binary<T> = (a: number, b: number) => T;
type Operator = { precedence: 1; apply: Binary<boolean> } | { precedence: 2 | 3; apply: Binary<number> };

const variables: Record<string, Sample<number>> = {
	x: x => x,
	y: (_x, y) => y,
	i: (_x, _y, i) => i,
	n: (_x, _y, _i, n) => n,
};
const operators: Record<string, Operator> = {
	"<": { precedence: 1, apply: (a, b) => a < b },
	"<=": { precedence: 1, apply: (a, b) => a <= b },
	">": { precedence: 1, apply: (a, b) => a > b },
	">=": { precedence: 1, apply: (a, b) => a >= b },
	"==": { precedence: 1, apply: (a, b) => a === b },
	"!=": { precedence: 1, apply: (a, b) => a !== b },
	"+": { precedence: 2, apply: (a, b) => a + b },
	"-": { precedence: 2, apply: (a, b) => a - b },
	"*": { precedence: 3, apply: (a, b) => a * b },
	"/": { precedence: 3, apply: (a, b) => a / b },
};
const unaryFunctions: Record<string, (x: number) => number> = {
	abs: Math.abs,
	sqrt: Math.sqrt,
	sin: Math.sin,
	cos: Math.cos,
	tanh: Math.tanh,
	exp: Math.exp,
	log: Math.log,
	floor: Math.floor,
	ceil: Math.ceil,
};
const binaryFunctions: Record<string, Binary<number>> = {
	min: Math.min,
	max: Math.max,
	pow: Math.pow,
};

// Names such as "constructor" and "__proto__" are not part of the language.
function lookup<T>(table: Record<string, T>, name: string): T | undefined {
	return Object.hasOwn(table, name) ? table[name] : undefined;
}

function f32(value: number): number {
	const result = Math.fround(value);
	if (!Number.isFinite(result)) throw new RangeError("Kernel expression requires finite f32 values");
	return result;
}

function scalar(node: Node): Scalar {
	if (node.predicate) throw new SyntaxError("A comparison must be used as the condition of ?:");
	return node;
}

// Left-associative chains also increase the generated shader and interpreter depth.
function depth(a: Node, b?: Node, c?: Node): number {
	const result = 1 + Math.max(a.depth, b?.depth ?? 0, c?.depth ?? 0);
	if (result > MAX_DEPTH) throw new RangeError("Kernel expression depth exceeded");
	return result;
}

function binary(slang: string, a: Scalar, b: Scalar, apply: Binary<number>): Scalar {
	return {
		slang,
		depth: depth(a, b),
		evaluate: (x, y, i, n) => Math.fround(apply(a.evaluate(x, y, i, n), b.evaluate(x, y, i, n))),
	};
}

interface CompiledExpression {
	slang: string;
	run(a: Float32Array, b?: Float32Array): Float32Array;
}

/** Build Slang and a scalar interpreter together, only from recognized tokens and normalized f32s. */
export function compileExpression(source: string): CompiledExpression {
	if (typeof source !== "string" || source.length > MAX_LENGTH) {
		throw new RangeError(`Expected a kernel expression of at most ${MAX_LENGTH} characters`);
	}
	// The final alternative retains every unknown non-whitespace character for rejection.
	const tokens = source.match(/(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[A-Za-z_]\w*|==|!=|<=|>=|\+\+|--|\S/g) ?? [];
	let pos = 0;
	let operations = 0;

	function operation(): void {
		if (++operations > MAX_OPERATIONS) throw new RangeError(`Kernel expressions allow ${MAX_OPERATIONS} operations`);
	}

	function expect(token: string): void {
		if (tokens[pos++] !== token) throw new SyntaxError(`Expected '${token}' at kernel token ${pos}`);
	}

	function primary(level: number): Node {
		const name = tokens[pos++];
		if (!name) throw new SyntaxError("Expected a kernel expression");
		if (name === "(") {
			const inner = parse(level + 1);
			expect(")");
			return inner;
		}
		if (name === "+" || name === "-") {
			operation();
			const arg = scalar(parse(level + 1, 4));
			if (name === "+") return arg;
			return { slang: `(-${arg.slang})`, depth: depth(arg), evaluate: (x, y, i, n) => -arg.evaluate(x, y, i, n) };
		}
		if (/^[\d.]/.test(name)) {
			const value = f32(Number(name));
			return { slang: `${value.toExponential(9)}f`, depth: 0, evaluate: () => value };
		}
		const variable = lookup(variables, name);
		if (variable) return { slang: name, depth: 0, evaluate: variable };

		const unary = lookup(unaryFunctions, name);
		const pair = lookup(binaryFunctions, name);
		if (!unary && !pair && name !== "clamp") throw new SyntaxError(`Unexpected kernel token ${pos}`);
		operation();
		expect("(");
		const a = scalar(parse(level + 1));
		if (unary) {
			expect(")");
			return {
				slang: `${name}(${a.slang})`,
				depth: depth(a),
				evaluate: (x, y, i, n) => Math.fround(unary(a.evaluate(x, y, i, n))),
			};
		}
		expect(",");
		const b = scalar(parse(level + 1));
		if (pair) {
			expect(")");
			return binary(`${name}(${a.slang}, ${b.slang})`, a, b, pair);
		}
		expect(",");
		const c = scalar(parse(level + 1));
		expect(")");
		return {
			slang: `clamp(${a.slang}, ${b.slang}, ${c.slang})`,
			depth: depth(a, b, c),
			evaluate: (x, y, i, n) =>
				Math.min(Math.max(a.evaluate(x, y, i, n), b.evaluate(x, y, i, n)), c.evaluate(x, y, i, n)),
		};
	}

	function parse(level: number, precedence = 0): Node {
		if (level > MAX_DEPTH) throw new RangeError("Kernel expression nesting depth exceeded");
		let left = primary(level);
		for (;;) {
			const token = tokens[pos];
			const op = lookup(operators, token);
			if (!op || op.precedence < precedence) break;
			operation();
			pos++;
			const a = scalar(left);
			const b = scalar(parse(level + 1, op.precedence + 1));
			const slang = `(${a.slang} ${token} ${b.slang})`;
			if (op.precedence === 1) {
				left = {
					slang,
					depth: depth(a, b),
					predicate: true,
					evaluate: (x, y, i, n) => op.apply(a.evaluate(x, y, i, n), b.evaluate(x, y, i, n)),
				};
			} else {
				left = binary(slang, a, b, op.apply);
			}
		}
		if (precedence !== 0 || tokens[pos] !== "?") return left;
		if (!left.predicate) throw new SyntaxError("Expected a comparison before '?'");
		const condition = left;
		operation();
		pos++;
		const yes = scalar(parse(level + 1));
		expect(":");
		const no = scalar(parse(level + 1));
		return {
			slang: `(${condition.slang} ? ${yes.slang} : ${no.slang})`,
			depth: depth(condition, yes, no),
			evaluate: (x, y, i, n) => (condition.evaluate(x, y, i, n) ? yes : no).evaluate(x, y, i, n),
		};
	}

	const root = scalar(parse(0));
	if (pos !== tokens.length) throw new SyntaxError(`Unexpected kernel token ${pos + 1}`);
	return {
		slang: root.slang,
		run(a, b) {
			const n = a.length;
			if (!n || n > MAX_VALUES || (b && b.length !== n)) throw new RangeError("Invalid kernel input lengths");
			const values = new Float32Array(n);
			for (let i = 0; i < n; i++) {
				const x = a[i];
				const y = b?.[i] ?? 0;
				if (!Number.isFinite(x) || !Number.isFinite(y)) throw new RangeError("Expected finite kernel inputs");
				// Match the shader: a comparison may mask a nonfinite intermediate.
				values[i] = f32(root.evaluate(x, y, i, n));
			}
			return values;
		},
	};
}
