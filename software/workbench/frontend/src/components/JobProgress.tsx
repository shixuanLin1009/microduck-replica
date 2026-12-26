import { Group, Progress, Stack, Text } from '@mantine/core';

import { type Job, useRun } from '../api/client';
import { formatNumber } from '../lib/metrics';
import { formatDuration } from '../lib/time';

/** Iterations done, latest reward and an estimate of the time left. */
export function JobProgress({ job }: { job: Job }) {
  const live = job.status === 'running' || job.status === 'stopping';
  const { data } = useRun(job.run_id, live);
  const run = data?.summary;
  const continued = job.settings.checkpoint != null;
  // A run that continues a checkpoint keeps counting from the old number.
  const done = continued || !run?.iteration ? null : run.iteration;
  const total = job.settings.max_iterations;
  const elapsed = job.started_at ? Date.now() - new Date(job.started_at).getTime() : 0;
  const left = done && done > 20 ? (elapsed / done) * (total - done) : null;

  return (
    <Stack gap={6}>
      <Group justify="space-between">
        <Text size="sm">
          {run?.iteration == null
            ? live
              ? '正在啟動，第一輪結束後會顯示進度'
              : '沒有產生訓練紀錄'
            : `第 ${run.iteration.toLocaleString('en-US')} 輪${
                continued ? '（接續檢查點）' : ` / ${total.toLocaleString('en-US')}`
              }`}
        </Text>
        <Text size="sm" c="dimmed">
          經過時間：{formatDuration(job.started_at, job.ended_at)}
          {live &&
            left !== null &&
            `，約剩 ${formatDuration(new Date(0).toISOString(), new Date(left).toISOString())}`}
        </Text>
      </Group>
      {done !== null && <Progress value={(done / total) * 100} aria-label="訓練進度" />}
      {run?.iteration != null && (
        <Text size="sm" c="dimmed">
          平均獎勵 {formatNumber(run.reward)}・回合長度 {formatNumber(run.episode_length)}
        </Text>
      )}
    </Stack>
  );
}
