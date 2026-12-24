import {
  Alert,
  Button,
  Center,
  Code,
  Group,
  Loader,
  SegmentedControl,
  Select,
  Stack,
  Text,
  Title,
} from '@mantine/core';
import { notifications } from '@mantine/notifications';
import { useState } from 'react';
import { useSearchParams } from 'react-router';

import {
  errorMessage,
  type Schemas,
  useCloseViewer,
  useEngines,
  useOpenViewer,
  useRun,
  useRuns,
  useViewer,
} from '../api/client';
import { Loaded, Section } from '../components/common';

type View = Schemas['ViewerView'];

const showError = (error: unknown) =>
  notifications.show({ color: 'red', title: '3D 播放', message: errorMessage(error) });

export function ViewerPage() {
  const viewer = useViewer();
  const [search] = useSearchParams();
  return (
    <Stack>
      <Title order={3}>3D 播放</Title>
      <Loaded query={viewer}>
        {(view) => (
          <>
            <OpenForm key={search.toString()} open={view !== null} />
            {view && <Player view={view} />}
          </>
        )}
      </Loaded>
    </Stack>
  );
}

function OpenForm({ open }: { open: boolean }) {
  const [search] = useSearchParams();
  const runs = useRuns();
  const engines = useEngines();
  const start = useOpenViewer();
  const [runId, setRunId] = useState(search.get('run'));
  const [file, setFile] = useState(search.get('checkpoint'));
  const [chosenTask, setTask] = useState<string | null>(null);
  const [count, setCount] = useState('1');

  const usable = (runs.data ?? []).filter((run) => run.checkpoints > 0);
  const run = usable.find((r) => r.id === runId);
  const detail = useRun(runId);
  const checkpoints = detail.data?.checkpoints ?? [];
  const checkpoint = file ?? checkpoints[0]?.file ?? null;
  const tasks = engines.data?.find((e) => e.id === run?.engine)?.tasks ?? [];
  // mjlab does not record the task of a run that was started in a terminal.
  const known = run?.task && tasks.includes(run.task) ? run.task : null;
  const task = known ?? chosenTask;

  const submit = () => {
    if (!runId || !checkpoint || !task) return;
    start.mutate(
      { checkpoint: { run_id: runId, file: checkpoint }, task, num_envs: Number(count) },
      { onError: showError },
    );
  };

  return (
    <Section title="選擇要播放的檢查點">
      <Group align="flex-end">
        <Select
          label="訓練紀錄"
          placeholder="選一筆有檢查點的紀錄"
          searchable
          w={300}
          data={usable.map((r) => ({ value: r.id, label: r.name }))}
          value={runId}
          onChange={(id) => {
            setRunId(id);
            setFile(null);
            setTask(null);
          }}
        />
        <Select
          label="檢查點"
          w={160}
          data={checkpoints.map((c) => ({
            value: c.file,
            label: `第 ${c.iteration.toLocaleString('en-US')} 輪`,
          }))}
          value={checkpoint}
          onChange={setFile}
          allowDeselect={false}
          disabled={!detail.data}
        />
        {run && !known && (
          <Select label="任務" w={330} data={tasks} value={chosenTask} onChange={setTask} />
        )}
        <Stack gap={4}>
          <Text size="sm" fw={500}>
            機器人數量
          </Text>
          <SegmentedControl
            aria-label="機器人數量"
            data={['1', '4', '16']}
            value={count}
            onChange={setCount}
          />
        </Stack>
        <Button onClick={submit} loading={start.isPending} disabled={!checkpoint || !task}>
          {open ? '改播這個' : '開啟 3D'}
        </Button>
      </Group>
      <Text size="xs" c="dimmed" mt="xs">
        播放會用到 GPU，和訓練同時進行時兩邊都可能變慢。看完請按「關閉」。
        畫面裡用滾輪拉近，拖曳旋轉；mjlab 可以在 Commands 勾選 Enable，自己指定行走速度。
      </Text>
    </Section>
  );
}

function Player({ view }: { view: View }) {
  const close = useCloseViewer();
  const { settings, status } = view;
  const url = `http://${window.location.hostname}:${view.port}/`;
  const local = ['127.0.0.1', 'localhost'].includes(window.location.hostname);

  return (
    <Section
      title={`${settings.checkpoint.run_id.split('~').at(-1)}・${settings.checkpoint.file}`}
      right={
        <Group gap="xs">
          {status === 'ready' && local && (
            <Button component="a" href={url} target="_blank" size="xs" variant="default">
              在新分頁開啟
            </Button>
          )}
          <Button
            size="xs"
            color="red"
            variant="light"
            loading={close.isPending}
            onClick={() => close.mutate(undefined, { onError: showError })}
          >
            關閉
          </Button>
        </Group>
      }
    >
      {status === 'starting' && (
        <Center h={300}>
          <Stack align="center">
            <Loader />
            <Text size="sm" c="dimmed">
              正在載入模擬。第一次要編譯，可能需要一分鐘以上。
            </Text>
          </Stack>
        </Center>
      )}
      {status === 'failed' && (
        <Alert color="red" title="3D 播放已結束或啟動失敗">
          <Code block>{view.log || '沒有輸出'}</Code>
        </Alert>
      )}
      {status === 'ready' && !local && (
        <Alert>3D 畫面目前只能在執行工作台的電腦上看。</Alert>
      )}
      {status === 'ready' && local && (
        <iframe
          key={view.started_at}
          title="機器人 3D 畫面"
          src={url}
          style={{ width: '100%', height: '70vh', border: 0, borderRadius: 8 }}
        />
      )}
    </Section>
  );
}
