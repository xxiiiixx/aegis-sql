const NODE_LABELS = Object.freeze({
  init: "初始化",
  schema_link: "读取数据库结构",
  sql_worker: "生成 SQL 候选",
  selector: "选择 SQL",
  guard: "SQL 安全检查",
  hitl: "人工审批",
  execute: "执行 SQL",
  reflect: "修正 SQL",
  fallback: "生成备用结果",
  insight: "整理查询结果",
});

const TERMINAL_EVENTS = new Set([
  "query.completed",
  "query.rejected",
  "query.failed",
  "query.interrupted",
]);

const TERMINAL_STATUSES = new Set(["completed", "rejected", "failed", "interrupted"]);

export function getNodeLabel(node) {
  return NODE_LABELS[node] ?? String(node || "未知步骤").replaceAll("_", " ");
}

export function isTerminalEvent(eventName) {
  return TERMINAL_EVENTS.has(eventName);
}

export function isTerminalStatus(status) {
  return TERMINAL_STATUSES.has(status);
}

export function describeQueryEvent(eventName, data = {}) {
  const node = getNodeLabel(data.node);

  switch (eventName) {
    case "query.started":
      return "查询已提交，正在启动 Agent。";
    case "graph.node.started":
      return `开始：${node}`;
    case "graph.node.completed":
      if (data.node === "schema_link" && typeof data.table_count === "number") {
        return `数据库结构读取完成，共识别 ${data.table_count} 张表。`;
      }
      if (data.node === "execute" && data.result && typeof data.result === "object") {
        const result = data.result;
        if (typeof result.row_count === "number") {
          return `SQL 执行完成，返回 ${result.row_count} 行。`;
        }
        if (typeof result.affected_rows === "number") {
          return `SQL 执行完成，影响 ${result.affected_rows} 行。`;
        }
      }
      if (data.node === "guard" && data.approval_required === true) {
        return "安全检查完成，写操作等待人工审批。";
      }
      return `${node}完成。`;
    case "graph.node.failed":
      return `${node}执行失败。`;
    case "approval.required":
      return "写操作已进入人工审批，请核对 SQL。";
    case "approval.decision_submitted":
      return data.decision === "approve" ? "已提交批准决定，正在恢复执行。" : "已提交拒绝决定。";
    case "query.resync":
    case "query.snapshot":
      return "已从服务端恢复当前查询状态。";
    case "query.completed":
      return "查询完成。";
    case "query.rejected":
      return "写操作已拒绝，未执行该 SQL。";
    case "query.failed":
      return "查询失败，请检查错误信息。";
    case "query.interrupted":
      return "查询已中断。";
    default:
      return eventName;
  }
}
