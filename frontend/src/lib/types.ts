export type QueryStatus =
  | "running"
  | "completed"
  | "failed"
  | "awaiting_approval"
  | "interrupted"
  | "rejected";

export interface ApprovalInfo {
  thread_id?: string | null;
  approval_id: string;
  db_id: string;
  sql: string;
  operation: string;
  reason?: string | null;
}

export interface QueryResult {
  ok?: boolean;
  columns?: string[];
  rows?: unknown[][];
  row_count?: number;
  affected_rows?: number;
  truncated?: boolean;
  elapsed_ms?: number;
  error?: string;
  [key: string]: unknown;
}

export interface QueryResponse {
  thread_id: string;
  status: QueryStatus;
  db_id: string;
  question: string;
  sql?: string | null;
  operation?: string | null;
  result?: QueryResult | null;
  summary?: string | null;
  chart?: Record<string, unknown> | null;
  error?: string | null;
  approval?: ApprovalInfo | null;
}

export interface DatabaseListResponse {
  databases: string[];
}

export interface SubmitQueryRequest {
  db_id: string;
  question: string;
  evidence?: string;
}

export type ApprovalDecision = "approve" | "reject";

export interface QuerySession {
  thread_id: string;
  db_id: string;
  question: string;
  status: QueryStatus;
  updated_at: string;
}

export interface ActivityItem {
  id: string;
  event: string;
  message: string;
  time: string;
}
