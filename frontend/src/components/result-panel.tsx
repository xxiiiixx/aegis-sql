import { ChartView } from "@/components/chart-view";
import type { QueryResponse } from "@/lib/types";

interface ResultPanelProps {
  query: QueryResponse | null;
}

function formatCell(value: unknown): string {
  if (value === null || value === undefined) return "NULL";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

export function ResultPanel({ query }: ResultPanelProps) {
  const result = query?.result;
  const columns = Array.isArray(result?.columns) ? result.columns : [];
  const rows = Array.isArray(result?.rows) ? result.rows : [];

  return (
    <section className="panel result-panel">
      <div className="panel-heading">
        <div>
          <p className="eyebrow">QUERY OUTPUT</p>
          <h2>查询结果</h2>
        </div>
        {result ? (
          <span className="result-count">
            {typeof result.row_count === "number"
              ? `${result.row_count} 行`
              : typeof result.affected_rows === "number"
                ? `影响 ${result.affected_rows} 行`
                : "已返回"}
          </span>
        ) : null}
      </div>

      {!query ? (
        <div className="empty-state">
          <span className="empty-icon">▦</span>
          <p>查询完成后，结果会显示在这里。</p>
        </div>
      ) : query.status === "running" ? (
        <div className="empty-state">
          <span className="loading-orbit" />
          <p>正在等待查询结果…</p>
        </div>
      ) : query.status === "awaiting_approval" ? (
        <div className="empty-state">
          <span className="empty-icon">⌛</span>
          <p>写操作等待审批，批准后才会继续执行。</p>
        </div>
      ) : result && columns.length > 0 ? (
        <>
          <div className="table-scroll">
            <table className="result-table">
              <thead>
                <tr>
                  {columns.map((column, index) => (
                    <th key={`${column}-${index}`}>{column}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((row, rowIndex) => (
                  <tr key={rowIndex}>
                    {columns.map((_, columnIndex) => (
                      <td key={columnIndex}>{formatCell(row[columnIndex])}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {rows.length === 0 ? <p className="table-empty">查询成功，但没有匹配记录。</p> : null}
        </>
      ) : result ? (
        <div className="result-summary">
          {result.ok === false ? (
            <p className="error-copy">{result.error ?? query.error ?? "SQL 执行失败。"}</p>
          ) : (
            <p>SQL 已执行完成，没有返回表格型结果。</p>
          )}
          {typeof result.affected_rows === "number" ? (
            <strong>影响行数：{result.affected_rows}</strong>
          ) : null}
        </div>
      ) : query.status === "rejected" ? (
        <div className="empty-state">
          <span className="empty-icon">↩</span>
          <p>写操作已拒绝，SQL 未执行，数据库内容未因本次审批而改变。</p>
        </div>
      ) : query.status === "interrupted" ? (
        <div className="empty-state">
          <span className="empty-icon">Ⅱ</span>
          <p>{query.error || "查询已中断；可通过 Thread ID 重新读取当前状态。"}</p>
        </div>
      ) : query.error ? (
        <p className="error-copy">{query.error}</p>
      ) : (
        <div className="empty-state">
          <span className="empty-icon">▦</span>
          <p>当前查询没有可展示的结果。</p>
        </div>
      )}

      {query?.chart && Object.keys(query.chart).length > 0 ? (
        <div className="chart-section">
          <div className="chart-section-heading">
            <p className="eyebrow">VISUALIZATION</p>
            <h3>数据图表</h3>
          </div>
          <ChartView option={query.chart} />
          <details className="chart-details">
            <summary>查看图表配置</summary>
            <pre className="code-block"><code>{JSON.stringify(query.chart, null, 2)}</code></pre>
          </details>
        </div>
      ) : null}
      {query?.summary ? <div className="insight-summary">{query.summary}</div> : null}
      {result?.truncated ? (
        <p className="panel-footnote">结果已截断；表格仅展示服务端返回的数据。</p>
      ) : null}
      {query?.chart ? (
        <details className="chart-details">
          <summary>查看图表配置</summary>
          <pre className="code-block"><code>{JSON.stringify(query.chart, null, 2)}</code></pre>
        </details>
      ) : null}
    </section>
  );
}
