import { Badge, Group, Loader, Select, Stack, Text, Title } from '@mantine/core';
import { Link, useSearchParams } from 'react-router';

import { type EngineId, isActive, useCurrentRecipe, useEngines, useJobs, useRunRecipe, useRuns } from '../api/client';
import { Loaded } from '../components/common';
import { RecipeView } from '../components/RecipeView';
import { formatTime } from '../lib/time';

const RECENT_RUNS = 30;

/** How the policy is trained: by the running training, the code on disk, or an earlier run. */
export function LogicPage() {
  const [search, setSearch] = useSearchParams();
  const engines = useEngines();
  const jobs = useJobs();
  const runs = useRuns();
  const training = jobs.data?.find((job) => isActive(job) && job.run_id);
  const ready = engines.data && jobs.data;
  const usable = engines.data?.filter((engine) => !engine.problem) ?? [];
  const firstTask = usable[0] && `code:${usable[0].id}:${usable[0].tasks[0]}`;
  const chosen =
    search.get('from') ?? (ready ? ((training && `run:${training.run_id}`) ?? firstTask ?? null) : null);

  const options = [
    ...(training
      ? [{ group: '正在訓練', items: [{ value: `run:${training.run_id}`, label: training.name }] }]
      : []),
    ...usable.map((engine) => ({
      group: `目前的程式碼：${engine.label}`,
      items: engine.tasks.map((task) => ({ value: `code:${engine.id}:${task}`, label: task })),
    })),
    {
      group: '訓練紀錄',
      items: (runs.data ?? [])
        .filter((run) => run.id !== training?.run_id)
        .filter((run, i) => i < RECENT_RUNS || `run:${run.id}` === chosen)
        .map((run) => ({
          value: `run:${run.id}`,
          label: `${run.name}（${formatTime(run.started_at)}）`,
        })),
    },
  ];
  const [kind, first = '', task = ''] = chosen?.split(':') ?? [];
  return (
    <Stack>
      <Title order={3}>訓練邏輯</Title>
      <Text size="sm" c="dimmed">
        策略的訓練方式：獎勵函數、觀測、動作等設定，以及每一項在哪個檔案修改。
      </Text>
      <Select
        label="查看哪一個"
        data={options}
        value={chosen}
        onChange={(value) => value && setSearch({ from: value })}
        allowDeselect={false}
        searchable
        maw={560}
      />
      {kind === 'run' && <OfRun key={first} runId={first} live={first === training?.run_id} />}
      {kind === 'code' && <OfCode key={chosen} engine={first as EngineId} task={task} />}
      {ready && !chosen && <Text>兩套訓練引擎目前都不能用，請看「新增訓練」頁的說明。</Text>}
    </Stack>
  );
}

function OfRun({ runId, live }: { runId: string; live: boolean }) {
  const query = useRunRecipe(runId, live);
  return (
    <>
      <Group gap="xs">
        {live && <Badge>訓練中</Badge>}
        <Text size="sm" component={Link} to={`/runs/${runId}`} c="blue">
          看這筆訓練的曲線和保存的程式碼
        </Text>
      </Group>
      <Loaded query={query}>{(recipe) => <RecipeView recipe={recipe} />}</Loaded>
    </>
  );
}

function OfCode({ engine, task }: { engine: EngineId; task: string }) {
  const query = useCurrentRecipe(engine, task);
  return (
    <>
      {query.isLoading && (
        <Group gap="xs">
          <Loader size="xs" />
          <Text size="sm">正在讀取目前的程式碼。改過程式後第一次讀取約需 10 到 30 秒。</Text>
        </Group>
      )}
      {!query.isLoading && (
        <Loaded query={query}>{(recipe) => <RecipeView recipe={recipe} />}</Loaded>
      )}
    </>
  );
}
