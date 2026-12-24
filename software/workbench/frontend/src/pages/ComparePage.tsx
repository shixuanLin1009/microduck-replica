import { Alert, Stack, Title } from '@mantine/core';
import { useQueries } from '@tanstack/react-query';
import { useMemo } from 'react';
import { useSearchParams } from 'react-router';

import { fetchRun } from '../api/client';
import { Loaded } from '../components/common';
import { MAX_SERIES } from '../components/MetricChart';
import { RunCharts } from '../components/RunCharts';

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
      <Alert color="gray" variant="light">
        總獎勵只有在獎勵權重相同時才能直接比較。權重不同時，請看速度誤差、跌倒比例和回合長度。
      </Alert>
      <Loaded query={{ data: runs, error: query.error }}>{(all) => <RunCharts runs={all} />}</Loaded>
    </Stack>
  );
}
