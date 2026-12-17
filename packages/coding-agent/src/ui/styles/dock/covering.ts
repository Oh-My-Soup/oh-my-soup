/** Covering dock slot (`col` `oms.dock.covering`): children drawn over the live transcript instead of taking room from it. */
import { defineRolePainter } from "@oh-my-soup/pi-tui/term/paint";
import { stack } from "@oh-my-soup/pi-tui/term/painters/layout";

defineRolePainter("col", "oms.dock.covering", (node, cx) => {
	const block = stack(
		node.children().map(child => cx.paint(child, cx.width, cx.height)),
		0,
	);
	return block.rows.length > 0 ? { ...block, covering: block.rows.length } : block;
});
