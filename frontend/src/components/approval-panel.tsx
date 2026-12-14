import type { ApprovalInfo } from "@/lib/types";

interface ApprovalPanelProps {
  approval: ApprovalInfo | null | undefined;
  disabled: boolean;
  onDecision: (decision: "approve" | "reject") => void;
}

export function ApprovalPanel({ approval, disabled, onDecision }: ApprovalPanelProps) {
  if (!approval) {
    return (
      <section className="panel approval-panel approval-idle">
        <div className="panel-heading">
          <div>
            <p className="eyebrow">HUMAN IN THE LOOP</p>
            <h2>人工审批</h2>
          </div>
          <span className="status-pill status-neutral">无需审批</span>
        </div>
        <p className="muted-copy">
          只读查询会直接执行。只有后端策略允许进入审批的写操作，才会在这里显示待审 SQL。
        </p>
      </section>
    );
  }

  return (
    <section className="panel approval-panel approval-pending">
      <div className="panel-heading">
        <div>
          <p className="eyebrow">ACTION REQUIRED</p>
          <h2>写操作待审批</h2>
        </div>
        <span className="status-pill status-warning">等待决定</span>
      </div>
      <div className="approval-meta">
        <span>{approval.operation}</span>
        <span>{approval.db_id}</span>
      </div>
      <pre className="code-block approval-sql"><code>{approval.sql}</code></pre>
      {approval.reason ? <p className="approval-reason">{approval.reason}</p> : null}
      <p className="approval-warning">
        批准会允许后端按现有 Guard 和 Authorizer 规则继续执行。请先确认数据库、操作类型和 SQL。
      </p>
      <div className="approval-actions">
        <button
          className="button button-danger"
          type="button"
          disabled={disabled}
          onClick={() => onDecision("reject")}
        >
          拒绝
        </button>
        <button
          className="button button-primary"
          type="button"
          disabled={disabled}
          onClick={() => onDecision("approve")}
        >
          {disabled ? "提交中…" : "批准执行"}
        </button>
      </div>
    </section>
  );
}
