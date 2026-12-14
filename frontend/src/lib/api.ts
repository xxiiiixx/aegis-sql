import type {
  ApprovalDecision,
  DatabaseListResponse,
  QueryResponse,
  SubmitQueryRequest,
} from "@/lib/types";

async function readResponse<T>(response: Response): Promise<T> {
  const body: unknown = await response.json().catch(() => null);

  if (!response.ok) {
    const detail =
      typeof body === "object" && body !== null && "detail" in body
        ? (body as { detail?: unknown }).detail
        : null;
    const message =
      typeof detail === "string" ? detail : `Request failed (${response.status})`;
    throw new Error(message);
  }

  return body as T;
}

export async function getDatabases(): Promise<DatabaseListResponse> {
  const response = await fetch("/api/v1/databases", { cache: "no-store" });
  return readResponse<DatabaseListResponse>(response);
}

export async function submitQuery(payload: SubmitQueryRequest): Promise<QueryResponse> {
  const response = await fetch("/api/v1/query", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return readResponse<QueryResponse>(response);
}

export async function getQuery(threadId: string): Promise<QueryResponse> {
  const response = await fetch(`/api/v1/query/${encodeURIComponent(threadId)}`, {
    cache: "no-store",
  });
  return readResponse<QueryResponse>(response);
}

export async function submitApproval(
  threadId: string,
  approvalId: string,
  decision: ApprovalDecision,
): Promise<QueryResponse> {
  const response = await fetch(
    `/api/v1/query/${encodeURIComponent(threadId)}/approval`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ approval_id: approvalId, decision }),
    },
  );
  return readResponse<QueryResponse>(response);
}
