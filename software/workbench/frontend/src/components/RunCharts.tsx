import {
  Card,
  Group,
  SimpleGrid,
  Slider,
  Stack,
  Table,
  Tabs,
  Text,
  useComputedColorScheme,
} from '@mantine/core';
import { useQueries } from '@tanstack/react-query';
import { useMemo, useState } from 'react';

import { fetchMetrics } from '../api/client';
import { canonicalTag, formatNumber, groupTags, metricTitle, smooth } from '../lib/metrics';
import { engineOf } from '../lib/runs';
import { FrameworkBadge, Loaded } from './common';
import { type Line, MetricChart, SERIES_COLORS } from './MetricChart';

export interface ChartRun {
  id: string;
  name: string;
  tags: string[];
}

const lastValue = (line: Line) => line.values.findLast((value) => value !== null);

/** All curves of one run, or the same curves of several runs on top of each other. */
export function RunCharts(props: {
  runs: ChartRun[];
  live?: boolean;
  /** Iteration to mark in every chart, and what to do when another one is clicked. */
  marker?: number;
  onPick?: (iteration: number) => void;
}) {
  const { runs, live = false, marker, onPick } = props;
  const scheme = useComputedColorScheme('light');
  const groups = useMemo(() => groupTags(runs.flatMap((run) => run.tags)), [runs]);
  const [chosen, setChosen] = useState('key');
  const [smoothing, setSmoothing] = useState(0.6);
  const group = groups.find((g) => g.id === chosen) ?? groups[0];

  const metrics = useQueries({
    queries: runs.map((run) => {
      const tags = run.tags.filter((tag) => group?.tags.includes(canonicalTag(tag)));
      return {
        queryKey: ['metrics', run.id, tags],
        queryFn: () => fetchMetrics(run.id, tags),
        enabled: tags.length > 0,
        refetchInterval: live ? 4000 : (false as const),
      };
    }),
    combine: (results) => ({
      data: results.some((r) => r.isLoading) ? undefined : results.map((r) => r.data ?? []),
      error: results.find((r) => r.error)?.error,
    }),
  });

  const lines = useMemo(() => {
    const byTag = new Map<string, Line[]>();
    metrics.data?.forEach((series, slot) => {
      for (const { tag, steps, values } of series) {
        const line = { name: runs[slot]!.name, slot, steps, values: smooth(values, smoothing) };
        const key = canonicalTag(tag);
        byTag.set(key, [...(byTag.get(key) ?? []), line]);
      }
    });
    return byTag;
  }, [metrics.data, runs, smoothing]);

  const mixed = new Set(runs.map((run) => engineOf(run.id))).size > 1;

  if (!group) return <Text c="dimmed">還沒有曲線資料，第一輪訓練結束後就會出現。</Text>;

  return (
    <Stack>
      <Group justify="space-between" align="flex-end">
        <Tabs value={group.id} onChange={(value) => setChosen(value!)}>
          <Tabs.List>
            {groups.map((g) => (
              <Tabs.Tab key={g.id} value={g.id}>
                {g.label}
              </Tabs.Tab>
            ))}
          </Tabs.List>
        </Tabs>
        <Group gap="xs">
          <Text size="sm">平滑</Text>
          <Slider
            w={140}
            min={0}
            max={0.98}
            step={0.02}
            value={smoothing}
            onChange={setSmoothing}
            label={(value) => value.toFixed(2)}
            thumbLabel="曲線平滑程度"
          />
        </Group>
      </Group>
      {runs.length > 1 && (
        <Group gap="md">
          {runs.map((run, slot) => (
            <Group key={run.id} gap={6} wrap="nowrap">
              <span
                style={{ width: 16, height: 3, background: SERIES_COLORS[scheme][slot] }}
                aria-hidden
              />
              <Text size="sm">{run.name}</Text>
              {mixed && <FrameworkBadge engine={engineOf(run.id)} name={run.name} />}
            </Group>
          ))}
        </Group>
      )}
      <Loaded query={metrics}>
        {() => (
          <SimpleGrid type="container" cols={{ base: 1, '900px': 2 }}>
            {group.tags.map((tag) => {
              const own = lines.get(tag) ?? [];
              const single = runs.length === 1 ? own[0] : undefined;
              return (
                <Card key={tag} withBorder p="sm">
                  <Group justify="space-between" gap="xs">
                    <Text size="sm" fw={600} title={tag}>
                      {metricTitle(tag)}
                    </Text>
                    {single && <Text size="sm">{formatNumber(lastValue(single))}</Text>}
                  </Group>
                  <MetricChart
                    title={metricTitle(tag)}
                    lines={own}
                    marker={marker}
                    onPick={onPick}
                  />
                </Card>
              );
            })}
          </SimpleGrid>
        )}
      </Loaded>
      {/* The chart of a single run already shows its last value. */}
      {runs.length > 1 && (
        <Table.ScrollContainer minWidth={300}>
          <Table>
            <Table.Caption>最後的數值（套用目前的平滑程度）</Table.Caption>
            <Table.Thead>
              <Table.Tr>
                <Table.Th>項目</Table.Th>
                {runs.map((run) => (
                  <Table.Th key={run.id} className="numeric">
                    {run.name}
                  </Table.Th>
                ))}
              </Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              {group.tags.map((tag) => (
                <Table.Tr key={tag}>
                  <Table.Td>{metricTitle(tag)}</Table.Td>
                  {runs.map((run, slot) => {
                    const line = lines.get(tag)?.find((l) => l.slot === slot);
                    return (
                      <Table.Td key={run.id} className="numeric">
                        {formatNumber(line && lastValue(line))}
                      </Table.Td>
                    );
                  })}
                </Table.Tr>
              ))}
            </Table.Tbody>
          </Table>
        </Table.ScrollContainer>
      )}
    </Stack>
  );
}
