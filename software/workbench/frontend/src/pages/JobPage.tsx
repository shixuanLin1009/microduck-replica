import { Alert, Button, Group, Stack, Table, Tabs, Text, Title } from '@mantine/core';
import { Link, useParams } from 'react-router';

import {
  isActive,
  type Job,
  type TrainSettings,
  useJob,
  useOpenViewer,
  useRun,
  useViewer,
} from '../api/client';
import { FrameworkBadge, Loaded, Section, showError, StatusBadge, StopButton } from '../components/common';
import { JobProgress } from '../components/JobProgress';
import { LogView } from '../components/LogView';
import { Player } from '../components/Player';

function describe(s: TrainSettings): [string, string][] {
  const rows: [string, string][] = [
    ['任務', s.task],
    ['環境數', s.num_envs.toLocaleString('en-US')],
    ['訓練輪數', s.max_iterations.toLocaleString('en-US')],
    ['亂數種子', String(s.seed)],
    ['每幾輪存檔', String(s.save_interval)],
    ['學習率', s.learning_rate == null ? '任務預設' : String(s.learning_rate)],
    ['整機重量', s.mass_kg == null ? '任務預設' : `${s.mass_kg} kg`],
  ];
  if (s.symmetry) rows.push(['左右對稱', '開']);
  if (s.backlash) rows.push(['齒隙模型', '開']);
  if (s.checkpoint) rows.push(['接續', `${s.checkpoint.run_id.split('~').at(-1)} ${s.checkpoint.file}`]);
  for (const [name, weight] of Object.entries(s.reward_weights ?? {})) {
    rows.push([`獎勵 ${name}`, String(weight)]);
  }
  if (s.engine === 'isaaclab') {
    rows.push(['訓練時播放走路畫面', s.watch === false ? '關' : '開']);
  }
  rows.push(['訓練後自動評估', s.score === false ? '關' : '開']);
  return rows;
}

/** The robot walking with the newest checkpoint of a training that is still going. */
function TrainingView({ job }: { job: Job }) {
  const { data: view } = useViewer();
  const { data: run } = useRun(job.run_id, true);
  const open = useOpenViewer();
  if (view && view.settings.checkpoint.run_id === job.run_id) return <Player view={view} />;
  const newest = run?.checkpoints[0];
  return (
    <Section
      title="走路畫面"
      right={
        <Button
          size="xs"
          disabled={!newest}
          loading={open.isPending}
          onClick={() =>
            open.mutate(
              {
                checkpoint: { run_id: job.run_id!, file: newest!.file },
                task: job.settings.task,
                follow: true,
              },
              { onError: showError('3D 播放') },
            )
          }
        >
          播放最新檢查點
        </Button>
      }
    >
      <Text size="sm" c="dimmed">
        {newest ? '畫面會自動換成最新的檢查點。' : '第一個檢查點存好後就可以播放。'}
        {view && '開啟後會關掉目前正在播放的另一個 3D 畫面。'}
      </Text>
    </Section>
  );
}

export function JobPage() {
  const id = Number(useParams().jobId);
  const query = useJob(id);
  return (
    <Loaded query={query}>
      {(job) => (
        <Stack>
          <Group justify="space-between">
            <Group gap="sm">
              <Title order={3}>{job.name}</Title>
              <FrameworkBadge engine={job.settings.engine} />
              <StatusBadge status={job.status} />
            </Group>
            <Group gap="xs">
              {job.run_id && (
                <Button component={Link} to={`/runs/${job.run_id}`} size="xs">
                  看動作與曲線
                </Button>
              )}
              <Button component={Link} to={`/new?job=${job.id}`} size="xs" variant="default">
                用相同設定再訓練
              </Button>
              <StopButton job={job} />
            </Group>
          </Group>
          {job.error && (
            <Alert color="red" title="訓練失敗">
              {job.error}
            </Alert>
          )}
          {job.started_at && <JobProgress job={job} />}
          {isActive(job) && job.settings.engine === 'isaaclab' && <TrainingView job={job} />}
          <Tabs defaultValue="log" keepMounted={false}>
            <Tabs.List mb="md">
              <Tabs.Tab value="log">輸出紀錄</Tabs.Tab>
              <Tabs.Tab value="settings">設定</Tabs.Tab>
            </Tabs.List>
            <Tabs.Panel value="log">
              {job.status === 'queued' ? (
                <Text c="dimmed">前面的訓練結束後就會開始。</Text>
              ) : (
                <LogView jobId={job.id} live={isActive(job)} />
              )}
            </Tabs.Panel>
            <Tabs.Panel value="settings">
              <Table maw={640}>
                <Table.Tbody>
                  {describe(job.settings).map(([label, value]) => (
                    <Table.Tr key={label}>
                      <Table.Td c="dimmed">{label}</Table.Td>
                      <Table.Td>{value}</Table.Td>
                    </Table.Tr>
                  ))}
                </Table.Tbody>
              </Table>
            </Tabs.Panel>
          </Tabs>
        </Stack>
      )}
    </Loaded>
  );
}
