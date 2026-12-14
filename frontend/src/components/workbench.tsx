"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";

import { ApprovalPanel } from "@/components/approval-panel";
import { ProgressPanel } from "@/components/progress-panel";
import { ResultPanel } from "@/components/result-panel";
import { getDatabases, getQuery, submitApproval, submitQuery } from "@/lib/api";
import type {
  ActivityItem,
  ApprovalDecision,
  QueryResponse,
  QuerySession,
} from "@/lib/types";
import {
  describeQueryEvent,
  isTerminalEvent,
  isTerminalStatus,
} from "@/lib/workbench-utils.mjs";

const SESSION_STORAGE_KEY = "aegis-sql:recent-queries";
const MAX_RECENT_SESSIONS = 8;

type ConnectionState = "idle" | "connecting" | "connected" | "reconnecting" | "closed";

function readRecentSessions(): QuerySession[] {
  try {
    const raw = window.localStorage.getItem(SESSION_STORAGE_KEY);
    const value: unknown = raw ? JSON.parse(raw) : [];
    if (!Array.isArray(value)) return [];
    return value.filter(
      (item): item is QuerySession =>
        typeof item === "object" &&
        item !== null &&
        typeof item.thread_id === "string" &&
        typeof item.db_id === "string" &&
        typeof item.question === "string" &&
        typeof item.status === "string",
    );
  } catch {
    return [];
  }
}

function updateThreadUrl(threadId: string | null) {
  const url = new URL(window.location.href);
  if (threadId) url.searchParams.set("thread", threadId);
  else url.searchParams.delete("thread");
  window.history.replaceState(null, "", url);
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "发生未知错误，请稍后重试。";
}

export function Workbench() {
  const [dbId, setDbId] = useState("");
  const [databases, setDatabases] = useState<string[]>([]);
  const [databasesLoading, setDatabasesLoading] = useState(true);
  const [databasesError, setDatabasesError] = useState<string | null>(null);
  const [question, setQuestion] = useState("");
  const [query, setQuery] = useState<QueryResponse | null>(null);
  const [threadId, setThreadId] = useState<string | null>(null);
  const [sessions, setSessions] = useState<QuerySession[]>([]);
  const [activities, setActivities] = useState<ActivityItem[]>([]);
  const [connectionState, setConnectionState] = useState<ConnectionState>("idle");
  const [submitting, setSubmitting] = useState(false);
  const [approvalBusy, setApprovalBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const streamRef = useRef<EventSource | null>(null);
  const activeThreadRef = useRef<string | null>(null);
  const connectionAttemptRef = useRef(0);

  const loadDatabases = useCallback(async () => {
    setDatabasesLoading(true);
    setDatabasesError(null);
    try {
      const response = await getDatabases();
      setDatabases(response.databases);
    } catch (databaseError) {
      setDatabasesError(errorMessage(databaseError));
    } finally {
      setDatabasesLoading(false);
    }
  }, []);

  const closeStream = useCallback(() => {
    connectionAttemptRef.current += 1;
    streamRef.current?.close();
    streamRef.current = null;
  }, []);

  const saveSession = useCallback((snapshot: QueryResponse) => {
    const item: QuerySession = {
      thread_id: snapshot.thread_id,
      db_id: snapshot.db_id,
      question: snapshot.question,
      status: snapshot.status,
      updated_at: new Date().toISOString(),
    };

    setSessions((current) => {
      const next = [item, ...current.filter((session) => session.thread_id !== item.thread_id)]
        .slice(0, MAX_RECENT_SESSIONS);
      try {
        window.localStorage.setItem(SESSION_STORAGE_KEY, JSON.stringify(next));
      } catch {
        // Storage may be unavailable in private browsing; the active query still works.
      }
      return next;
    });
  }, []);

  const openThread = useCallback(
    async (id: string) => {
      closeStream();
      const connectionAttempt = connectionAttemptRef.current;
      activeThreadRef.current = id;
      setThreadId(id);
      setQuery(null);
      setActivities([]);
      setError(null);
      setConnectionState("connecting");

      let snapshot: QueryResponse;
      try {
        snapshot = await getQuery(id);
      } catch (loadError) {
        if (
          activeThreadRef.current === id &&
          connectionAttemptRef.current === connectionAttempt
        ) {
          setConnectionState("closed");
          setError(errorMessage(loadError));
        }
        return;
      }

      if (
        activeThreadRef.current !== id ||
        connectionAttemptRef.current !== connectionAttempt
      ) return;
      setQuery(snapshot);
      setDbId(snapshot.db_id);
      setQuestion(snapshot.question);
      saveSession(snapshot);

      const source = new EventSource(
        `/api/v1/query/${encodeURIComponent(id)}/events`,
      );
      streamRef.current = source;

      source.onopen = () => {
        if (
          activeThreadRef.current === id &&
          connectionAttemptRef.current === connectionAttempt
        ) setConnectionState("connected");
      };
      source.onerror = () => {
        if (
          activeThreadRef.current !== id ||
          connectionAttemptRef.current !== connectionAttempt
        ) return;
        setConnectionState(source.readyState === EventSource.CLOSED ? "closed" : "reconnecting");
      };

      const eventNames = [
        "query.started",
        "graph.node.started",
        "graph.node.completed",
        "graph.node.failed",
        "approval.required",
        "approval.decision_submitted",
        "query.resync",
        "query.snapshot",
        "query.completed",
        "query.rejected",
        "query.failed",
        "query.interrupted",
      ];

      for (const eventName of eventNames) {
        source.addEventListener(eventName, (rawEvent) => {
          if (
            activeThreadRef.current !== id ||
            connectionAttemptRef.current !== connectionAttempt
          ) return;
          const messageEvent = rawEvent as MessageEvent<string>;
          let data: Record<string, unknown>;
          try {
            data = JSON.parse(messageEvent.data) as Record<string, unknown>;
          } catch {
            data = {};
          }

          const activity: ActivityItem = {
            id: `${id}:${messageEvent.lastEventId || Date.now()}:${eventName}`,
            event: eventName,
            message: describeQueryEvent(eventName, data),
            time: new Date().toLocaleTimeString(),
          };
          setActivities((current) => [...current, activity].slice(-32));

          if (eventName === "approval.required") {
            const approval = (data.approval ?? null) as QueryResponse["approval"];
            setQuery((current) =>
              current ? { ...current, status: "awaiting_approval", approval } : current,
            );
          }

          if (eventName === "graph.node.completed") {
            setQuery((current) => {
              if (!current) return current;
              if (data.node === "selector" && typeof data.sql === "string") {
                return { ...current, sql: data.sql };
              }
              if (data.node === "insight") {
                return {
                  ...current,
                  summary:
                    typeof data.insight_summary === "string"
                      ? data.insight_summary
                      : current.summary,
                  chart:
                    typeof data.echarts_option === "object" && data.echarts_option !== null
                      ? (data.echarts_option as Record<string, unknown>)
                      : current.chart,
                };
              }
              return current;
            });
          }

          if (
            eventName === "query.resync" ||
            eventName === "query.snapshot" ||
            isTerminalEvent(eventName)
          ) {
            const restored = data as unknown as QueryResponse;
            if (restored.thread_id === id && typeof restored.status === "string") {
              setQuery(restored);
              saveSession(restored);
              if (isTerminalEvent(eventName) || isTerminalStatus(restored.status)) {
                source.close();
                if (streamRef.current === source) streamRef.current = null;
                setConnectionState("closed");
              }
            }
          }
        });
      }
    },
    [closeStream, saveSession],
  );

  useEffect(() => {
    void loadDatabases();
  }, [loadDatabases]);

  useEffect(() => {
    const recent = readRecentSessions();
    setSessions(recent);
    const requestedThread = new URLSearchParams(window.location.search).get("thread");
    const threadToRestore = requestedThread || recent[0]?.thread_id;
    if (threadToRestore) void openThread(threadToRestore);

    return () => {
      activeThreadRef.current = null;
      closeStream();
    };
  }, [closeStream, openThread]);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!databases.includes(dbId) || !question.trim()) return;

    setSubmitting(true);
    setError(null);
    setActivities([]);
    closeStream();
    activeThreadRef.current = null;
    setQuery(null);
    try {
      const accepted = await submitQuery({
        db_id: dbId.trim(),
        question: question.trim(),
      });
      updateThreadUrl(accepted.thread_id);
      await openThread(accepted.thread_id);
    } catch (submitError) {
      setError(errorMessage(submitError));
      setConnectionState("idle");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleApproval(decision: ApprovalDecision) {
    if (!threadId || !query?.approval) return;
    setApprovalBusy(true);
    setError(null);
    try {
      const updated = await submitApproval(
        threadId,
        query.approval.approval_id,
        decision,
      );
      setQuery(updated);
      saveSession(updated);
    } catch (approvalError) {
      setError(errorMessage(approvalError));
    } finally {
      setApprovalBusy(false);
    }
  }

  function startNewQuery() {
    closeStream();
    activeThreadRef.current = null;
    setThreadId(null);
    setQuery(null);
    setQuestion("");
    setActivities([]);
    setError(null);
    setConnectionState("idle");
    updateThreadUrl(null);
  }

  function selectSession(id: string) {
    updateThreadUrl(id);
    void openThread(id);
  }

  return (
    <main className="app-shell">
      <aside className="sidebar">
        <div className="brand-lockup">
          <div className="brand-mark">A</div>
          <div>
            <p className="brand-name">AegisSQL</p>
            <p className="brand-caption">QUERY WORKSPACE</p>
          </div>
        </div>

        <button className="button button-new" type="button" onClick={startNewQuery}>
          <span aria-hidden="true">＋</span>
          新建查询
        </button>

        <div className="sidebar-section">
          <div className="sidebar-section-heading">
            <span>最近查询</span>
            <span className="session-count">{sessions.length}</span>
          </div>
          {sessions.length === 0 ? (
            <p className="sidebar-empty">查询记录会保存在当前浏览器。</p>
          ) : (
            <nav className="session-list" aria-label="最近查询">
              {sessions.map((session) => (
                <button
                  className={`session-item ${threadId === session.thread_id ? "session-active" : ""}`}
                  key={session.thread_id}
                  type="button"
                  onClick={() => selectSession(session.thread_id)}
                >
                  <span className="session-db">{session.db_id}</span>
                  <span className="session-question">{session.question}</span>
                  <span className="session-status">{session.status}</span>
                </button>
              ))}
            </nav>
          )}
        </div>

        <div className="sidebar-footer">
          <span className="footer-shield">◆</span>
          <span>SQL 安全策略由后端执行</span>
        </div>
      </aside>

      <section className="main-column">
        <header className="page-heading">
          <div>
            <p className="eyebrow">NATURAL LANGUAGE TO SQL</p>
            <h1>SQL 工作台</h1>
            <p className="page-subtitle">用自然语言提问，实时观察 Agent 如何生成并验证 SQL。</p>
          </div>
          {threadId ? <span className="thread-chip">THREAD · {threadId.slice(0, 8)}</span> : null}
        </header>

        <form className="panel query-composer" onSubmit={handleSubmit}>
          <div className="panel-heading composer-heading">
            <div>
              <p className="eyebrow">ASK YOUR DATABASE</p>
              <h2>描述你想查询的内容</h2>
            </div>
            <span className="composer-shortcut">TEXT → SQL</span>
          </div>

          <label className="field-label" htmlFor="db-id">数据库</label>
          <select
            id="db-id"
            className="text-input"
            value={databases.includes(dbId) ? dbId : ""}
            onChange={(event) => setDbId(event.target.value)}
            disabled={databasesLoading || databasesError !== null || databases.length === 0}
            required
          >
            <option value="" disabled>
              {databasesLoading
                ? "正在加载数据库…"
                : databasesError
                  ? "数据库列表加载失败"
                  : databases.length === 0
                    ? "未发现可用数据库"
                    : "请选择数据库"}
            </option>
            {databases.map((databaseId) => (
              <option key={databaseId} value={databaseId}>
                {databaseId}
              </option>
            ))}
          </select>
          {databasesError ? (
            <div className="database-load-error" role="alert">
              <p>数据库列表加载失败：{databasesError}</p>
              <button
                type="button"
                onClick={() => void loadDatabases()}
                disabled={databasesLoading}
              >
                重试
              </button>
            </div>
          ) : null}
          {!databasesLoading && !databasesError && databases.length === 0 ? (
            <p className="database-empty">
              未发现可用数据库，请检查 AEGIS_DATA_DIR 下的 dev_databases 目录。
            </p>
          ) : null}

          <label className="field-label question-label" htmlFor="query-question">自然语言问题</label>
          <textarea
            id="query-question"
            className="question-input"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            placeholder="例如：How many schools are there in each county?"
            maxLength={4000}
            rows={5}
            required
          />

          <div className="composer-footer">
            <p>只读查询直接执行；符合后端策略的写操作会进入人工审批。</p>
            <button
              className="button button-primary submit-button"
              type="submit"
              disabled={submitting || !databases.includes(dbId) || !question.trim()}
            >
              {submitting ? "提交中…" : "运行查询"}
              <span aria-hidden="true">↗</span>
            </button>
          </div>
        </form>

        {error ? (
          <div className="error-banner" role="alert">
            <span>!</span>
            <p>{error}</p>
            <button type="button" onClick={() => setError(null)} aria-label="关闭错误提示">×</button>
          </div>
        ) : null}

        <section className="panel sql-panel">
          <div className="panel-heading">
            <div>
              <p className="eyebrow">GENERATED STATEMENT</p>
              <h2>生成的 SQL</h2>
            </div>
            {query?.operation ? <span className="operation-chip">{query.operation}</span> : null}
          </div>
          {query?.sql ? (
            <pre className="code-block sql-code"><code>{query.sql}</code></pre>
          ) : (
            <div className="empty-state sql-empty">
              <span className="empty-icon">⌘</span>
              <p>提交问题后，生成的 SQL 会显示在这里。</p>
            </div>
          )}
          {query?.error ? <p className="error-copy sql-error">{query.error}</p> : null}
        </section>

        <footer className="workspace-footer">
          <span>AEGISSQL · LANGGRAPH POWERED</span>
          <span>前端不直接连接数据库，也不执行 SQL。</span>
        </footer>
      </section>

      <aside className="right-column">
        <section className="panel status-panel">
          <div className="panel-heading">
            <div>
              <p className="eyebrow">QUERY STATUS</p>
              <h2>任务状态</h2>
            </div>
            <span className={`status-pill status-${query?.status ?? "neutral"}`}>
              {query?.status ?? "idle"}
            </span>
          </div>
          <div className="status-detail">
            <span>数据库</span>
            <strong>{query?.db_id || dbId || "尚未选择"}</strong>
          </div>
          <div className="status-detail">
            <span>操作类型</span>
            <strong>{query?.operation || "—"}</strong>
          </div>
          {threadId ? (
            <button
              className="copy-thread"
              type="button"
              onClick={() => void navigator.clipboard?.writeText(threadId)}
            >
              复制 Thread ID
              <span>⧉</span>
            </button>
          ) : null}
        </section>

        <ApprovalPanel
          approval={query?.status === "awaiting_approval" ? query.approval : null}
          disabled={approvalBusy}
          onDecision={handleApproval}
        />

        <ProgressPanel activities={activities} connectionState={connectionState} />

        <ResultPanel query={query} />
      </aside>
    </main>
  );
}
