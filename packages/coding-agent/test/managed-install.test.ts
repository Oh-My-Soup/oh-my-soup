import { expect, it } from "bun:test";
import * as fs from "node:fs/promises";
import { managedInstallName } from "@oh-my-soup/pi-coding-agent/cli/managed-install";
import { TempDir } from "@oh-my-soup/pi-utils";

async function managed(dir: TempDir): Promise<string> {
	const launcher = dir.join("managed", "bin", "oms.exe");
	await Bun.write(launcher, "oms");
	await Bun.write(dir.join("managed", "manager.json"), JSON.stringify({ manager: "tern", name: "Tern" }));
	return launcher;
}

it("recognizes a copied launcher only with a readable manager manifest", async () => {
	using dir = TempDir.createSync("oms-managed-install-");
	const copy = await managed(dir);
	expect(await managedInstallName(copy)).toBe("Tern");
	await Bun.write(dir.join("managed", "manager.json"), "{not json");
	expect(await managedInstallName(copy)).toBeUndefined();
	await fs.unlink(dir.join("managed", "manager.json"));
	expect(await managedInstallName(copy)).toBeUndefined();
	expect(await managedInstallName(dir.join("missing"))).toBeUndefined();
});

it.skipIf(process.platform === "win32")("follows launcher and engine links from outside the managed root", async () => {
	using dir = TempDir.createSync("oms-managed-links-");
	await managed(dir);
	const launcher = dir.join("managed", "bin", "oms");
	await Bun.write(dir.join("managed", "versions", "1.0.0"), "oms");
	await fs.symlink("../versions/1.0.0", launcher);
	const outside = dir.join("oms");
	await fs.symlink(launcher, outside);
	expect(await managedInstallName(launcher)).toBe("Tern");
	expect(await managedInstallName(outside)).toBe("Tern");

	const engine = dir.join("abkit");
	const version = dir.join("managed", "versions", "engine-1.0.0");
	await Bun.write(dir.join("managed", "versions", "engine-1.0.0", "ABHost"), "host");
	await fs.symlink(version, engine);
	expect(await managedInstallName(engine)).toBe("Tern");
	expect(await managedInstallName(dir.join("abkit", "ABHost"))).toBeUndefined();
});
