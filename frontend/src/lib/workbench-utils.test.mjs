import assert from "node:assert/strict";
import test from "node:test";

import {
  describeQueryEvent,
  getNodeLabel,
  isTerminalEvent,
  isTerminalStatus,
} from "./workbench-utils.mjs";

test("maps public graph node names to readable labels", () => {
  assert.equal(getNodeLabel("schema_link"), "读取数据库结构");
  assert.equal(getNodeLabel("execute"), "执行 SQL");
  assert.equal(getNodeLabel("unknown_node"), "unknown node");
});

test("recognizes terminal query events but not approval wait", () => {
  assert.equal(isTerminalEvent("query.completed"), true);
  assert.equal(isTerminalEvent("query.rejected"), true);
  assert.equal(isTerminalEvent("query.failed"), true);
  assert.equal(isTerminalEvent("query.interrupted"), true);
  assert.equal(isTerminalEvent("approval.required"), false);
});

test("recognizes terminal query statuses but keeps approval pending", () => {
  assert.equal(isTerminalStatus("completed"), true);
  assert.equal(isTerminalStatus("awaiting_approval"), false);
  assert.equal(isTerminalStatus("running"), false);
});

test("describes approval and execution events without leaking internal state", () => {
  assert.equal(
    describeQueryEvent("approval.required"),
    "写操作已进入人工审批，请核对 SQL。",
  );
  assert.equal(
    describeQueryEvent("query.snapshot"),
    "已从服务端恢复当前查询状态。",
  );
  assert.equal(
    describeQueryEvent("graph.node.completed", {
      node: "execute",
      result: { row_count: 4 },
    }),
    "SQL 执行完成，返回 4 行。",
  );
});
