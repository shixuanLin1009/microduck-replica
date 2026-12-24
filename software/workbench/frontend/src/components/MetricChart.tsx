import { useComputedColorScheme } from '@mantine/core';
import { LineChart } from 'echarts/charts';
import { GridComponent, TooltipComponent } from 'echarts/components';
import * as echarts from 'echarts/core';
import { CanvasRenderer } from 'echarts/renderers';
import { useEffect, useRef } from 'react';

import { formatNumber } from '../lib/metrics';

echarts.use([LineChart, GridComponent, TooltipComponent, CanvasRenderer]);

/** Fixed order, checked for colour-blind readers in both modes. A run keeps its slot. */
export const SERIES_COLORS = {
  light: ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17'],
  dark: ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23'],
};
export const MAX_SERIES = SERIES_COLORS.light.length;

export interface Line {
  name: string;
  slot: number;
  steps: number[];
  values: (number | null)[];
}

const escape = echarts.format.encodeHTML;

export function MetricChart(props: { title: string; lines: Line[]; height?: number }) {
  const { title, lines, height = 220 } = props;
  const scheme = useComputedColorScheme('light');
  const element = useRef<HTMLDivElement>(null);
  const chart = useRef<echarts.ECharts>(null);

  useEffect(() => {
    const instance = echarts.init(element.current!);
    chart.current = instance;
    const observer = new ResizeObserver(() => instance.resize());
    observer.observe(element.current!);
    return () => {
      observer.disconnect();
      instance.dispose();
    };
  }, []);

  useEffect(() => {
    const dark = scheme === 'dark';
    const text = dark ? '#9c9c9c' : '#666666';
    const grid = dark ? '#444444' : '#ececec';
    chart.current?.setOption(
      {
        animation: false,
        grid: { left: 8, right: 16, top: 12, bottom: 8, outerBoundsMode: 'same' },
        xAxis: {
          type: 'value',
          min: 'dataMin',
          max: 'dataMax',
          axisLabel: { color: text, hideOverlap: true, showMinLabel: false, showMaxLabel: false },
          axisLine: { lineStyle: { color: grid } },
          axisTick: { show: false },
          splitLine: { show: false },
        },
        yAxis: {
          type: 'value',
          scale: true,
          axisLine: { show: false },
          axisTick: { show: false },
          splitNumber: 4,
          axisLabel: { color: text, formatter: (v: number) => formatNumber(v) },
          splitLine: { lineStyle: { color: grid } },
        },
        tooltip: {
          trigger: 'axis',
          confine: true,
          backgroundColor: dark ? '#242424' : '#ffffff',
          borderColor: grid,
          textStyle: { color: dark ? '#efefef' : '#191919', fontSize: 12 },
          formatter: (items: { axisValue: number; marker: string; seriesName: string; data: [number, number | null] }[]) =>
            [
              `第 ${Math.round(items[0]!.axisValue).toLocaleString('en-US')} 輪`,
              ...items.map((i) => `${i.marker}${escape(i.seriesName)}　<b>${formatNumber(i.data[1])}</b>`),
            ].join('<br>'),
        },
        series: lines.map((line) => ({
          name: line.name,
          type: 'line',
          showSymbol: line.steps.length < 3,
          lineStyle: { width: 2 },
          color: SERIES_COLORS[scheme][line.slot % MAX_SERIES],
          data: line.steps.map((step, index) => [step, line.values[index]]),
        })),
      },
      { replaceMerge: ['series'] },
    );
  }, [lines, scheme]);

  return <div ref={element} role="img" aria-label={`${title} 曲線`} style={{ height }} />;
}
