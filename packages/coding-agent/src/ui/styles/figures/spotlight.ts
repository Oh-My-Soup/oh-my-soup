/** The Spotlight notice (`text` role `oms.tool.spotlight`) is native-only: the terminal draws nothing. */
import { defineRolePainter, EMPTY_BLOCK } from "@oh-my-soup/pi-tui/term/paint";

defineRolePainter("text", "oms.tool.spotlight", () => EMPTY_BLOCK);
