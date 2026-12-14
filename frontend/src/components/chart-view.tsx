"use client";

import { useEffect, useRef, useState } from "react";
import type { EChartsOption } from "echarts";
import type { ECharts } from "echarts/core";

interface ChartViewProps {
  option: Record<string, unknown>;
}

export function ChartView({ option }: ChartViewProps) {
  const chartElementRef = useRef<HTMLDivElement>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const element = chartElementRef.current;
    if (!element) return;

    let chart: ECharts | null = null;
    let resizeObserver: ResizeObserver | null = null;
    let resizeHandler: (() => void) | null = null;
    let cancelled = false;

    setLoading(true);
    setError(null);

    async function initializeChart(container: HTMLDivElement) {
      try {
        const [
          { init, use },
          { BarChart },
          { GridComponent, TooltipComponent },
          { CanvasRenderer },
        ] = await Promise.all([
          import("echarts/core"),
          import("echarts/charts"),
          import("echarts/components"),
          import("echarts/renderers"),
        ]);

        if (cancelled) return;

        use([BarChart, GridComponent, TooltipComponent, CanvasRenderer]);
        chart = init(container, undefined, { renderer: "canvas" });
        chart.setOption(option as EChartsOption, { notMerge: true });

        const resize = () => chart?.resize();
        if (typeof ResizeObserver !== "undefined") {
          resizeObserver = new ResizeObserver(resize);
          resizeObserver.observe(container);
        } else {
          resizeHandler = resize;
          window.addEventListener("resize", resizeHandler);
        }

        setLoading(false);
      } catch {
        if (!cancelled) {
          setLoading(false);
          setError("图表暂时无法加载；查询结果表格仍可正常查看。");
        }
        chart?.dispose();
        chart = null;
      }
    }

    void initializeChart(element);

    return () => {
      cancelled = true;
      resizeObserver?.disconnect();
      if (resizeHandler) window.removeEventListener("resize", resizeHandler);
      chart?.dispose();
    };
  }, [option]);

  return (
    <div className="chart-frame">
      <div
        ref={chartElementRef}
        className="chart-canvas"
        role="img"
        aria-label="查询结果图表"
        aria-busy={loading}
      />
      {loading ? <p className="chart-message">正在加载图表…</p> : null}
      {error ? <p className="chart-message chart-error" role="status">{error}</p> : null}
    </div>
  );
}
