import { Alert, Group, Select, Stack, Tabs, Title } from '@mantine/core';
import { useQueries } from '@tanstack/react-query';
import { useMemo, useState } from 'react';
import { useSearchParams } from 'react-router';

import { fetchRun } from '../api/client';
import { ChangesView } from '../components/ChangesView';
import { Loaded } from '../components/common';
import { MAX_SERIES } from '../components/MetricChart';
import { type ChartRun, RunCharts } from '../components/RunCharts';
import { engineOf, frameworkLabel } from '../lib/runs';

export function ComparePage() {
  const [search] = useSearchParams();
  const ids = useMemo(() => [...new Set(search.getAll('run'))].slice(0, MAX_SERIES), [search]);
  const query = useQueries({
    queries: ids.map((id) => ({ queryKey: ['runs', id], queryFn: () => fetchRun(id) })),
    combine: (results) => ({
      data: results.every((r) => r.data) ? results.map((r) => r.data!) : undefined,
      error: results.find((r) => r.error)?.error,
    }),
  });
  const runs = useMemo(
    () => query.data?.map((d) => ({ id: d.summary.id, name: d.summary.name, tags: d.tags })),
    [query.data],
  );

  if (ids.length < 2) return <Alert>請先在訓練紀錄勾選至少兩筆。</Alert>;
  return (
    <Stack>
      <Title order={3}>比較訓練</Title>
      <Loaded query={{ data: runs, error: query.error }}>
        {(all) => (
          <Tabs defaultValue="charts" keepMounted={false}>
            <Tabs.List mb="md">
              <Tabs.Tab value="charts">曲線</Tabs.Tab>
              <Tabs.Tab value="changes">設定與程式碼差異</Tabs.Tab>
            </Tabs.List>
            <Tabs.Panel value="charts">
              <Stack>
                <Alert color="gray" variant="light">
                  總獎勵只有在獎勵權重相同時才能直接比較。權重不同時，請看速度誤差、跌倒比例和回合長度。
                </Alert>
                <RunCharts runs={all} />
              </Stack>
            </Tabs.Panel>
            <Tabs.Panel value="changes">
              <Changes runs={all} />
            </Tabs.Panel>
          </Tabs>
        )}
      </Loaded>
    </Stack>
  );
}

/** Two of the chosen runs at a time, the older one first. */
function Changes({ runs }: { runs: ChartRun[] }) {
  // Folder names start with the time the run began.
  const sorted = [...runs].sort((a, b) =>
    a.id.split('~').at(-1)!.localeCompare(b.id.split('~').at(-1)!),
  );
  const [before, setBefore] = useState(sorted[0]!.id);
  const [after, setAfter] = useState(sorted[1]!.id);
  const data = sorted.map((run) => ({
    value: run.id,
    label: `${run.name}（${frameworkLabel(engineOf(run.id))}）`,
  }));
  const sameEngine = engineOf(before) === engineOf(after);
  return (
    <Stack>
      <Group>
        <Select label="之前" data={data} value={before} onChange={(v) => v && setBefore(v)} allowDeselect={false} />
        <Select label="之後" data={data} value={after} onChange={(v) => v && setAfter(v)} allowDeselect={false} />
      </Group>
      {before === after ? (
        <Alert>請選兩筆不同的訓練。</Alert>
      ) : sameEngine ? (
        <ChangesView before={before} after={after} />
      ) : (
        <Alert>這兩筆用不同的訓練框架，設定的寫法不同，沒辦法逐項比較。</Alert>
      )}
    </Stack>
  );
}
