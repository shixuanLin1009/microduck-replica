import { Anchor, Text } from '@mantine/core';
import { useLocalStorage } from '@mantine/hooks';
import { DataTable, type DataTableColumn, type DataTableSortStatus } from 'mantine-datatable';
import { useMemo } from 'react';
import { Link } from 'react-router';

import { type Run, type Schemas, useScores } from '../api/client';
import { formatNumber, formatPercent } from '../lib/metrics';
import { DEFAULT_SORT, firstSort, sortRuns, taskCode, taskTitle, worldParts, worldText } from '../lib/runs';
import { formatTime } from '../lib/time';
import { FrameworkBadge, PhysicsBadge, SimulatorBadge } from './common';

type Summary = Schemas['ScoreSummary'];
type Column = DataTableColumn<Run> & { accessor: string; title: string };

/** The page of a run tells these too. */
const OFF_AT_FIRST = ['world', 'framework', 'simulator', 'physics', 'episode_length'];

const scoreText = (summary: Summary | null | undefined) =>
  summary && summary.success_rate !== null
    ? `成功 ${formatPercent(summary.success_rate)}`
    : summary
    ? `速度誤差 ${formatNumber(summary.speed_error && Number(summary.speed_error.toFixed(2)))} m/s，跌倒 ${formatPercent(summary.walk_fall_rate!)}`
    : '–';

function runColumns(result: (id: string) => Summary | null | undefined): Column[] {
  return [
    {
      accessor: 'name',
      title: '名稱',
      render: (run) => (
        <Anchor component={Link} to={`/runs/${run.id}`} size="sm" fw={500} c="bright">
          {run.name}
        </Anchor>
      ),
    },
    { accessor: 'experiment', title: '實驗', render: (run) => <Text size="sm">{run.experiment}</Text> },
    {
      accessor: 'task',
      title: '任務',
      render: (run) => (
        <Text size="sm" title={taskCode(run)}>
          {taskTitle(run)}
        </Text>
      ),
    },
    {
      accessor: 'world',
      title: '模擬環境',
      render: (run) =>
        worldText(run.world) ? (
          <Anchor component={Link} to={`/runs/${run.id}?tab=settings`} size="sm">
            {worldParts(run.world).map((part) => (
              <Text key={part} size="sm">
                {part}
              </Text>
            ))}
          </Anchor>
        ) : (
          '–'
        ),
    },
    {
      accessor: 'framework',
      title: '訓練框架',
      render: (run) => <FrameworkBadge engine={run.engine} name={run.name} />,
    },
    { accessor: 'simulator', title: '模擬軟體', render: (run) => <SimulatorBadge world={run.world} /> },
    { accessor: 'physics', title: '物理引擎', render: (run) => <PhysicsBadge world={run.world} /> },
    {
      accessor: 'iteration',
      title: '輪數',
      textAlign: 'right',
      render: (run) =>
        `${run.iteration?.toLocaleString('en-US') ?? '–'}${
          run.iterations_planned === null ? '' : ` / ${run.iterations_planned.toLocaleString('en-US')}`
        }`,
    },
    {
      accessor: 'reward',
      title: '最後獎勵',
      textAlign: 'right',
      render: (run) => formatNumber(run.reward),
    },
    {
      accessor: 'episode_length',
      title: '回合長度',
      textAlign: 'right',
      render: (run) => formatNumber(run.episode_length),
    },
    {
      accessor: 'speed_error',
      title: '評估結果',
      textAlign: 'right',
      render: (run) => scoreText(result(run.id)),
    },
    {
      accessor: 'updated_at',
      title: '最後更新',
      textAlign: 'right',
      render: (run) => formatTime(run.updated_at),
    },
  ];
}

/** Which columns the full table shows. Kept in this browser. */
export function useRunColumns() {
  const { data: scores } = useScores();
  // Newest first, so this is the last test of each run.
  const results = useMemo(() => {
    const found = new Map<string, Summary>();
    for (const { settings, summary } of scores ?? []) {
      const id = settings.checkpoint.run_id;
      if (summary && !found.has(id)) found.set(id, summary);
    }
    return found;
  }, [scores]);
  const [off, setOff] = useLocalStorage({
    key: 'workbench-run-columns-off',
    defaultValue: OFF_AT_FIRST,
    getInitialValueInEffect: false,
  });
  const all = useMemo(() => runColumns((id) => results.get(id)), [results]);
  return {
    columns: all.filter((column) => !off.includes(column.accessor)),
    // A row without its name could not be opened.
    choices: all
      .filter((column) => column.accessor !== 'name')
      .map(({ accessor, title }) => ({ accessor, title, on: !off.includes(accessor) })),
    toggle: (accessor: string) =>
      setOff(off.includes(accessor) ? off.filter((name) => name !== accessor) : [...off, accessor]),
    results,
  };
}

export type RunColumns = ReturnType<typeof useRunColumns>;

/** With `selected`, the runs can be ticked and the table can be sorted. */
export function RunTable(props: {
  runs: Run[];
  shown: RunColumns;
  selected?: string[];
  onSelect?: (ids: string[]) => void;
  empty?: string;
}) {
  const { shown, selected, onSelect } = props;
  const [sort, setSort] = useLocalStorage<DataTableSortStatus<Run>>({
    key: 'workbench-run-order',
    defaultValue: DEFAULT_SORT,
    getInitialValueInEffect: false,
  });
  const runs = useMemo(
    () => (onSelect ? sortRuns(props.runs, sort, (id) => shown.results.get(id)?.speed_error) : props.runs),
    [props.runs, sort, shown.results, onSelect],
  );
  if (props.runs.length === 0) return <Text c="dimmed">{props.empty ?? '還沒有訓練紀錄。'}</Text>;
  const common = {
    records: runs,
    highlightOnHover: true,
    verticalSpacing: 'xs',
    horizontalSpacing: 'sm',
    className: 'run-table',
  } as const;
  if (!selected || !onSelect) {
    return <DataTable {...common} columns={shown.columns} />;
  }
  return (
    <DataTable
      {...common}
      withTableBorder
      borderRadius="md"
      columns={shown.columns.map((column) => ({ ...column, sortable: true }))}
      sortStatus={sort}
      onSortStatusChange={(next) =>
        setSort(next.columnAccessor === sort.columnAccessor ? next : firstSort(String(next.columnAccessor)))
      }
      selectedRecords={runs.filter((run) => selected.includes(run.id))}
      onSelectedRecordsChange={(records) => onSelect(records.map((run) => run.id))}
      getRecordSelectionCheckboxProps={(run) => ({ 'aria-label': `選取 ${run.name}` })}
      allRecordsSelectionCheckboxProps={{ 'aria-label': '選取全部' }}
    />
  );
}
