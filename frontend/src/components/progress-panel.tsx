import type { ActivityItem } from "@/lib/types";

interface ProgressPanelProps {
  activities: ActivityItem[];
  connectionState: "idle" | "connecting" | "connected" | "reconnecting" | "closed";
}

const CONNECTION_LABELS = {
  idle: "未连接",
  connecting: "正在连接",
  connected: "实时连接",
  reconnecting: "正在重连",
  closed: "已结束",
} as const;

export function ProgressPanel({ activities, connectionState }: ProgressPanelProps) {
  return (
    <section className="panel progress-panel">
      <div className="panel-heading">
        <div>
          <p className="eyebrow">LIVE TRACE</p>
          <h2>执行进度</h2>
        </div>
        <span className={`connection-state connection-${connectionState}`}>
          <span className="connection-dot" />
          {CONNECTION_LABELS[connectionState]}
        </span>
      </div>

      {activities.length === 0 ? (
        <div className="empty-state compact-empty">
          <span className="empty-icon">↗</span>
          <p>提交问题后，这里会显示 Agent 的实时执行步骤。</p>
        </div>
      ) : (
        <ol className="activity-list" aria-live="polite">
          {activities.map((item) => (
            <li className="activity-item" key={item.id}>
              <span className="activity-marker" />
              <div className="activity-copy">
                <p>{item.message}</p>
                <time>{item.time}</time>
              </div>
            </li>
          ))}
        </ol>
      )}
      <p className="panel-footnote">节点级进度；模型 Token 不会逐字推送。</p>
    </section>
  );
}
