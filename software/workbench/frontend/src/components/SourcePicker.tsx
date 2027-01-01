import { Select } from '@mantine/core';
import type { ReactNode } from 'react';
import { useSearchParams } from 'react-router';

import { type EngineId, isActive, useEngines, useJobs, useRuns } from '../api/client';
import { taskLabel, taskTitle } from '../lib/runs';
import { formatTime } from '../lib/time';

export type Source =
  | { kind: 'run'; runId: string; live: boolean }
  | { kind: 'code'; engine: EngineId; task: string };

/** Chooses whose settings a page shows: the running training, the code on disk, or an earlier run.
 * The choice is in the address, so that a page can be linked to. Without `runs`, only the code is offered. */
export function SourcePicker(props: { runs?: boolean; children: (source: Source) => ReactNode }) {
  const { runs: withRuns = true, children } = props;
  const [search, setSearch] = useSearchParams();
  const engines = useEngines();
  const jobs = useJobs();
  const runs = useRuns();
  const training = withRuns ? jobs.data?.find((job) => isActive(job) && job.run_id) : undefined;
  const ready = engines.data && jobs.data;
  const usable = engines.data?.filter((engine) => !engine.problem) ?? [];
  const firstTask = usable[0] && `code:${usable[0].id}:${usable[0].tasks[0]?.name}`;
  const chosen =
    search.get('from') ?? (ready ? ((training && `run:${training.run_id}`) ?? firstTask ?? null) : null);

  const options = [
    ...(training
      ? [{ group: '正在訓練', items: [{ value: `run:${training.run_id}`, label: training.name }] }]
      : []),
    ...usable.map((engine) => ({
      group: `目前的程式碼：${engine.label}`,
      items: engine.tasks.map((task) => ({ value: `code:${engine.id}:${task.name}`, label: taskLabel(task) })),
    })),
    {
      group: '訓練紀錄',
      items: (withRuns ? (runs.data ?? []) : [])
        .filter((run) => run.id !== training?.run_id)
        .filter((run) => !run.hidden || `run:${run.id}` === chosen)
        .map((run) => ({
          value: `run:${run.id}`,
          label: `${run.name}（${taskTitle(run)}，${run.engine_label}，${formatTime(run.started_at)}）`,
        })),
    },
  ];
  const [kind, first = '', task = ''] = chosen?.split(':') ?? [];
  return (
    <>
      <Select
        label="查看哪一個"
        data={options}
        value={chosen}
        onChange={(value) => value && setSearch({ from: value })}
        allowDeselect={false}
        searchable
        maw={560}
      />
      {kind === 'run' && children({ kind, runId: first, live: first === training?.run_id })}
      {kind === 'code' && children({ kind, engine: first as EngineId, task })}
      {ready && !chosen && '兩套訓練框架目前都不能用，請看「新增訓練」頁的說明。'}
    </>
  );
}
