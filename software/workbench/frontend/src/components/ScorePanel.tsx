import { Alert, Badge, Button, Code, Group, Loader, Select, SimpleGrid, Stack, Table, Text } from '@mantine/core';
import { useState } from 'react';

import { type Schemas, type Score, useAddScore, useEngines, useScores } from '../api/client';
import { formatPercent } from '../lib/metrics';
import { formatTime } from '../lib/time';
import { Loaded, Section, showError } from './common';

type Result = NonNullable<Score['result']>;

const WALKS: Record<string, string> = {
  stand: '站著不動',
  forward_slow: '慢速前進',
  forward_fast: '快速前進',
  backward: '後退',
  left: '向左走',
  right: '向右走',
  turn_left: '原地左轉',
  turn_right: '原地右轉',
};
const SIDES = [
  ['front', '從前面推'],
  ['back', '從後面推'],
  ['left', '從左邊推'],
  ['right', '從右邊推'],
] as const;

const iteration = (score: Score) => Number(/\d+/.exec(score.settings.checkpoint.file)![0]);

/** Test results of a run, one checkpoint at a time. */
export function ScorePanel({ detail }: { detail: Schemas['RunDetail'] }) {
  const { summary, checkpoints } = detail;
  const scores = useScores();
  const engines = useEngines();
  const add = useAddScore();
  const [chosen, setChosen] = useState<string | null>(null);
  const [chosenTask, setTask] = useState<string | null>(null);
  if (summary.engine !== 'isaaclab') {
    return <Text c="dimmed">目前只有 Isaac Lab 的訓練可以評估。</Text>;
  }
  if (checkpoints.length === 0) return <Text c="dimmed">還沒有檢查點，所以還不能評估。</Text>;

  const tasks = engines.data?.find((e) => e.id === 'isaaclab')?.tasks ?? [];
  const known = summary.task && tasks.includes(summary.task) ? summary.task : null;
  const task = known ?? chosenTask;
  const own = (scores.data ?? [])
    .filter((s) => s.settings.checkpoint.run_id === summary.id)
    .sort((a, b) => iteration(b) - iteration(a));
  const file = chosen ?? own[0]?.settings.checkpoint.file ?? checkpoints[0]!.file;
  const score = own.find((s) => s.settings.checkpoint.file === file);
  const busy = score?.status === 'queued' || score?.status === 'running';

  return (
    <Stack>
      <Group align="flex-end">
        <Select
          label="檢查點"
          w={220}
          allowDeselect={false}
          value={file}
          onChange={setChosen}
          data={checkpoints.map((c) => ({
            value: c.file,
            label: `第 ${c.iteration.toLocaleString('en-US')} 輪${
              own.some((s) => s.settings.checkpoint.file === c.file && s.result) ? '（已評估）' : ''
            }`,
          }))}
        />
        {!known && <Select label="任務" w={330} data={tasks} value={chosenTask} onChange={setTask} />}
        <Button
          variant={score ? 'default' : 'filled'}
          disabled={!task || busy}
          loading={add.isPending}
          onClick={() =>
            add.mutate(
              { checkpoint: { run_id: summary.id, file }, task: task! },
              { onError: showError('評估') },
            )
          }
        >
          {score ? '重新評估' : '評估這個檢查點'}
        </Button>
      </Group>
      <Loaded query={scores}>{() => <ScoreBody score={score} />}</Loaded>
    </Stack>
  );
}

function ScoreBody({ score }: { score: Score | undefined }) {
  if (!score) {
    return (
      <Text c="dimmed">
        這個檢查點還沒有評估。評估會在 Isaac Lab 裡測試走路和被推的反應，大約一分鐘。
      </Text>
    );
  }
  if (score.status === 'failed') {
    return (
      <Alert color="red" title="評估失敗">
        <Code block>{score.log || '沒有輸出'}</Code>
      </Alert>
    );
  }
  if (!score.result || !score.summary) {
    return (
      <Group>
        <Loader size="sm" />
        <Text>{score.status === 'queued' ? '等待評估中' : '正在 Isaac Lab 裡評估'}</Text>
      </Group>
    );
  }
  return <Results result={score.result} summary={score.summary} at={score.created_at} />;
}

function Results({ result, summary, at }: { result: Result; summary: Schemas['ScoreSummary']; at: string }) {
  const forces = [...new Set(result.pushes.map((push) => push.force))];
  return (
    <Stack>
      <SimpleGrid cols={{ base: 2, md: 4 }}>
        <Tile label="平均速度誤差" value={`${number(summary.speed_error)} m/s`} />
        <Tile label="平均轉向誤差" value={`${number(summary.turn_error)} rad/s`} />
        <Tile label="走路時跌倒" value={formatPercent(summary.walk_fall_rate)} />
        <Tile label="被推後沒有跌倒" value={formatPercent(1 - summary.push_fall_rate)} />
      </SimpleGrid>
      <Section title="有沒有照指令走">
        <Table.ScrollContainer minWidth={560}>
          <Table verticalSpacing="xs">
            <Table.Thead>
              <Table.Tr>
                <Table.Th>測試</Table.Th>
                <Table.Th className="numeric">指令</Table.Th>
                <Table.Th className="numeric">實際</Table.Th>
                <Table.Th className="numeric">速度誤差</Table.Th>
                <Table.Th className="numeric">轉向誤差</Table.Th>
                <Table.Th className="numeric">跌倒</Table.Th>
              </Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              {result.walks.map((walk) => (
                <Table.Tr key={walk.name}>
                  <Table.Td>{WALKS[walk.name] ?? walk.name}</Table.Td>
                  <Table.Td className="numeric nowrap">{mainSpeed(walk.command, walk.command)}</Table.Td>
                  <Table.Td className="numeric nowrap">
                    {walk.velocity ? mainSpeed(walk.command, walk.velocity) : '–'}
                  </Table.Td>
                  <Table.Td className="numeric">{number(walk.speed_error)}</Table.Td>
                  <Table.Td className="numeric">{number(walk.turn_error)}</Table.Td>
                  <Table.Td className="numeric">
                    <FallRate value={walk.fall_rate} />
                  </Table.Td>
                </Table.Tr>
              ))}
            </Table.Tbody>
          </Table>
        </Table.ScrollContainer>
      </Section>
      <Section title={`走路時被推 ${result.push_seconds} 秒，跌倒的比例`}>
        <Table maw={520} verticalSpacing="xs">
          <Table.Thead>
            <Table.Tr>
              <Table.Th />
              {forces.map((force) => (
                <Table.Th key={force} className="numeric">
                  {force} N
                </Table.Th>
              ))}
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {SIDES.map(([side, label]) => (
              <Table.Tr key={side}>
                <Table.Td>{label}</Table.Td>
                {forces.map((force) => (
                  <Table.Td key={force} className="numeric">
                    <FallRate
                      value={result.pushes.find((p) => p.side === side && p.force === force)!.fall_rate}
                    />
                  </Table.Td>
                ))}
              </Table.Tr>
            ))}
          </Table.Tbody>
        </Table>
      </Section>
      <Text size="xs" c="dimmed">
        {formatTime(at)} 在 Isaac Lab 評估，每項 {result.robots_per_test} 隻、{result.seconds}{' '}
        秒。這是模擬結果，不代表真機。
      </Text>
    </Stack>
  );
}

const number = (value: number | null) => (value === null ? '–' : value.toFixed(2));

/** The part of the velocity that the test asked for. */
function mainSpeed(command: number[], velocity: number[]): string {
  const axis = command.findIndex((value) => value !== 0);
  if (axis === 2) return `${velocity[2]!.toFixed(2)} rad/s`;
  if (axis === -1) return `${Math.hypot(velocity[0]!, velocity[1]!).toFixed(2)} m/s`;
  return `${velocity[axis]!.toFixed(2)} m/s`;
}

function FallRate({ value }: { value: number }) {
  const color = value === 0 ? 'green' : value < 0.5 ? 'yellow' : 'red';
  return (
    <Badge color={color} variant="light">
      {formatPercent(value)}
    </Badge>
  );
}

function Tile({ label, value }: { label: string; value: string }) {
  return (
    <Stack gap={0}>
      <Text size="sm" c="dimmed">
        {label}
      </Text>
      <Text size="xl" fw={600}>
        {value}
      </Text>
    </Stack>
  );
}
