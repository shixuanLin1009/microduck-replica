import { Button, Group, Stack, Text, TextInput, Title } from '@mantine/core';
import { useState } from 'react';
import { Link } from 'react-router';

import { useRuns } from '../api/client';
import { Loaded } from '../components/common';
import { MAX_SERIES } from '../components/MetricChart';
import { RunTable } from '../components/RunTable';

export function RunsPage() {
  const runs = useRuns();
  const [filter, setFilter] = useState('');
  const [selected, setSelected] = useState<string[]>([]);
  const toggle = (id: string) =>
    setSelected((old) => (old.includes(id) ? old.filter((x) => x !== id) : [...old, id]));
  const usable = selected.length >= 2 && selected.length <= MAX_SERIES;
  const words = filter.toLowerCase();

  return (
    <Stack>
      <Title order={3}>訓練紀錄</Title>
      <Text size="sm" c="dimmed">
        包含在終端機啟動的訓練。勾選 2 到 {MAX_SERIES} 筆可以比較曲線。
      </Text>
      <Group>
        <TextInput
          aria-label="篩選"
          placeholder="用名稱、引擎或任務篩選"
          value={filter}
          onChange={(event) => setFilter(event.currentTarget.value)}
          style={{ flex: 1, maxWidth: 360 }}
        />
        {usable ? (
          <Button
            component={Link}
            to={`/compare?${new URLSearchParams(selected.map((id) => ['run', id]))}`}
          >
            比較 {selected.length} 筆
          </Button>
        ) : (
          <Button disabled>比較</Button>
        )}
      </Group>
      <Loaded query={runs}>
        {(all) => (
          <RunTable
            runs={all.filter((run) =>
              `${run.name} ${run.engine_label} ${run.task} ${run.experiment}`.toLowerCase().includes(words),
            )}
            selected={selected}
            onToggle={toggle}
          />
        )}
      </Loaded>
    </Stack>
  );
}
