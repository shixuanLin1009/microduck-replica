import { Anchor, Button, Group, Stack, Text } from '@mantine/core';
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
        <Anchor component={Link} to={`/jobs/${job.id}`} size="sm" fw={600} truncate>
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
  return (
    <Stack>
      <SystemPanel />
      <Loaded query={jobs}>
        {(all) => {
          const active = all.find(isActive);
          const queued = all.filter((job) => job.status === 'queued').reverse();
          const finished = all.filter((job) => !isActive(job) && job.status !== 'queued');
          return (
            <>
              <Section title="目前的訓練" right={active && <StopButton job={active} />}>
                {active ? (
                  <Stack gap="xs">
                    <Group gap="xs">
                      <Anchor component={Link} to={`/jobs/${active.id}`} fw={600}>
                        {active.name}
                      </Anchor>
                      <FrameworkBadge engine={active.settings.engine} />
                      <StatusBadge status={active.status} />
                    </Group>
                    <JobProgress job={active} />
                  </Stack>
                ) : (
                  <Group justify="space-between">
                    <Text c="dimmed">沒有從這裡啟動的訓練正在執行。</Text>
                    <Button component={Link} to="/new" variant="light">
                      新增訓練
                    </Button>
                  </Group>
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
              {finished.length > 0 && (
                <Section title="最近結束的工作">
                  <Stack gap="sm">
                    {finished.slice(0, 5).map((job) => (
                      <JobRow key={job.id} job={job} />
                    ))}
                  </Stack>
                </Section>
              )}
            </>
          );
        }}
      </Loaded>
      <Section
        title="最近的訓練紀錄"
        right={
          <Anchor component={Link} to="/runs" size="sm">
            全部紀錄
          </Anchor>
        }
      >
        <Loaded query={runs}>{(all) => <RunTable runs={all.filter((run) => !run.hidden).slice(0, 5)} shown={shown} />}</Loaded>
      </Section>
    </Stack>
  );
}
