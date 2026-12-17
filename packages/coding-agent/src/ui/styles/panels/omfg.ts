/** The `/omfg` sheet's terminal look: the shared titled sheet (see `./btw`). */
import { defineRolePainter } from "@oh-my-soup/pi-tui/term/paint";
import { paintSheet } from "./btw";

defineRolePainter("col", "oms.overlay.omfg", paintSheet);
