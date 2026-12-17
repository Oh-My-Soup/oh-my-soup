import { runNativeHost } from "@oh-my-soup/pi-coding-agent/tools/browser/relay/native-host";

await runNativeHost(Number(process.argv[2]));
