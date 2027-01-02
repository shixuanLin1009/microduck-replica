import { Anchor, Group, Stack, Text } from '@mantine/core';
import { Link } from 'react-router';

import { isActive, type Job, useJobs, useRuns } from '../api/client';
import { FrameworkBadge, Loaded, Section, StatusBadge, StopButton } from '../components/common';
import { JobProgress } from '../components/JobProgress';
import { RunTable, useRunColumns } from '../components/RunTable';
import { SystemPanel } from '../components/SystemPanel';
import { formatTime } from '../lib/time';

function JobRow({ job }: { job: Job }) {
  return (
    <Group justify="space-between" wrap="nowrap">
      <Stack gap={0} style={{ minWidth: 0 }}>
        <Anchor component={Link} to={`/jobs/${job.id}`} size="sm" fw={500} c="bright" truncate>
          {job.name}
        </Anchor>
        <Group gap={6} wrap="nowrap">
          <FrameworkBadge engine={job.settings.engine} />
          <Text size="xs" c="dimmed" truncate>
            {job.settings.task}
          </Text>
        </Group>
      </Stack>
      <Group gap="xs" wrap="nowrap" style={{ flexShrink: 0 }}>
        <Text size="xs" c="dimmed" visibleFrom="xs">
          {formatTime(job.ended_at ?? job.created_at)}
        </Text>
        <StatusBadge status={job.status} />
        <StopButton job={job} />
      </Group>
    </Group>
  );
}

export function HomePage() {
  const jobs = useJobs();
  const runs = useRuns();
  const shown = useRunColumns();
  const training = jobs.data?.find(isActive)?.run_id;
  return (
    <Stack>
      <Loaded query={jobs}>
        {(all) => {
          const active = all.find(isActive);
          const queued = all.filter((job) => job.status === 'queued').reverse();
          // The others are in the list of runs below.
          const broken = all
            .filter((job) => !isActive(job) && job.status !== 'queued')
            .slice(0, 5)
            .filter((job) => job.status === 'failed' || !job.run_id);
          return (
            <>
              <Section title="目前的訓練" right={active && <StopButton job={active} />}>
                {active ? (
                  <Stack gap="xs">
                    <Group gap="xs">
                      <Anchor component={Link} to={`/jobs/${active.id}`} fw={600} c="bright">
                        {active.name}
                      </Anchor>
                      <FrameworkBadge engine={active.settings.engine} />
                      <StatusBadge status={active.status} />
                    </Group>
                    <JobProgress job={active} />
                  </Stack>
                ) : (
                  <Text c="dimmed">沒有從這裡啟動的訓練正在執行。</Text>
                )}
              </Section>
              {queued.length > 0 && (
                <Section title={`排隊中（${queued.length}）`}>
                  <Stack gap="sm">
                    {queued.map((job) => (
                      <JobRow key={job.id} job={job} />
                    ))}
                  </Stack>
                </Section>
              )}
              {broken.length > 0 && (
                <Section title="失敗或沒有產生紀錄的工作">
                  <Stack gap="sm">
                    {broken.map((job) => (
                      <JobRow key={job.id} job={job} />
                    ))}
                  </Stack>
                </Section>
              )}
            </>
          );
        }}
      </Loaded>
      <SystemPanel />
      <Section
        title="最近的訓練紀錄"
        right={
          <Anchor component={Link} to="/runs" size="sm">
            全部紀錄
          </Anchor>
        }
      >
        <Loaded query={runs}>
          {(all) => (
            <RunTable runs={all.filter((run) => !run.hidden && run.id !== training).slice(0, 5)} shown={shown} />
          )}
        </Loaded>
      </Section>
    </Stack>
  );
}
