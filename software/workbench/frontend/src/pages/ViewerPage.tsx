import { Button, Group, Select, Stack, Text, Title } from '@mantine/core';
import { useState } from 'react';
import { useSearchParams } from 'react-router';

import { useEngines, useOpenViewer, useRun, useRuns, useViewer, type View } from '../api/client';
import { Loaded, Section, showError } from '../components/common';
import { Player } from '../components/Player';

export function ViewerPage() {
  const viewer = useViewer();
  const [search] = useSearchParams();
  return (
    <Stack>
      <Title order={3}>3D 播放</Title>
      <Loaded query={viewer}>
        {(view) => (
          <>
            <OpenForm key={search.toString()} view={view} />
            {view && <Player view={view} />}
          </>
        )}
      </Loaded>
    </Stack>
  );
}

function OpenForm({ view }: { view: View | null }) {
  const [search] = useSearchParams();
  const runs = useRuns();
  const engines = useEngines();
  const start = useOpenViewer();
  const [runId, setRunId] = useState(search.get('run') ?? view?.settings.checkpoint.run_id ?? null);
  const [file, setFile] = useState(search.get('checkpoint'));
  const [chosenTask, setTask] = useState<string | null>(null);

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
      { checkpoint: { run_id: runId, file: checkpoint }, task, follow: false },
      { onError: showError('3D 播放') },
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
        <Button onClick={submit} loading={start.isPending} disabled={!checkpoint || !task}>
          {view ? '改播這個' : '開啟 3D'}
        </Button>
      </Group>
      <Text size="xs" c="dimmed" mt="xs">
        一次只能開一個 3D 畫面，所有打開這個網頁的人看到並操控同一隻機器人。看完請按「關閉」。
        在畫面裡用滾輪拉近，拖曳旋轉。
        推力和丟球只有 Isaac Lab 的紀錄可以用；mjlab 要在畫面裡的 Commands 勾選 Enable 來指定速度。
      </Text>
    </Section>
  );
}
