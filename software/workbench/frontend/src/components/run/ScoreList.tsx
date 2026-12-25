import { Alert, Button, Code, Group, Loader, Select, SimpleGrid, Stack, Table, Text } from '@mantine/core';
import { IconPlayerPlayFilled } from '@tabler/icons-react';

import type { Schemas } from '../../api/client';
import { formatPercent } from '../../lib/metrics';
import { pushName, type ScoreResult, SIDES, WALKS } from '../../lib/tests';
import { formatTime } from '../../lib/time';
import type { Recording } from './RunWorkspace';

/** Test results. Each one plays the recorded motion of that test. */
export function ScoreList(props: {
  recording: Recording;
  test: string | null;
  onTest: (name: string) => void;
}) {
  const { recording } = props;
  const { score, busy, start, starting } = recording;
  return (
    <Stack>
      {recording.setTask && (
        <Select
          label="任務"
          description="這筆訓練沒有記錄是哪個任務，請選一個"
          data={recording.tasks}
          value={recording.task}
          onChange={recording.setTask}
        />
      )}
      {score?.status === 'failed' && (
        <Alert color="red" title="評估失敗">
          <Code block>{score.log || '沒有輸出'}</Code>
        </Alert>
      )}
      {busy && (
        <Group>
          <Loader size="sm" />
          <Text>{score?.status === 'queued' ? '等待評估中' : '正在評估並錄下動作'}</Text>
        </Group>
      )}
      {!score && (
        <Text c="dimmed" size="sm">
          這個檢查點還沒有評估。評估會測試走路和被推的反應，並錄下動作，通常不到一分鐘。
        </Text>
      )}
      {score?.result && score.summary && (
        <Results {...props} result={score.result} summary={score.summary} motions={score.motions} />
      )}
      {!busy && (
        <Button
          variant={score ? 'default' : 'filled'}
          disabled={!start}
          loading={starting}
          onClick={start}
        >
          {score ? '重新評估' : '評估這個檢查點'}
        </Button>
      )}
      {score?.result && (
        <Text size="xs" c="dimmed">
          {formatTime(score.created_at)} 評估，每項 {score.result.robots_per_test} 隻、
          {score.result.seconds} 秒。播放的是其中表現最差的一隻。同一個檢查點重測，
          被推的結果也會有些不同。這是模擬，不代表真機。
        </Text>
      )}
    </Stack>
  );
}

function Results(props: {
  result: ScoreResult;
  summary: Schemas['ScoreSummary'];
  motions: string[];
  test: string | null;
  onTest: (name: string) => void;
}) {
  const { result, summary, motions, test, onTest } = props;
  const forces = [...new Set(result.pushes.map((push) => push.force))];
  return (
    <>
      <SimpleGrid cols={2} spacing="xs">
        <Tile label="平均速度誤差" value={`${number(summary.speed_error)} m/s`} />
        <Tile label="平均轉向誤差" value={`${number(summary.turn_error)} rad/s`} />
        <Tile label="走路時跌倒" value={formatPercent(summary.walk_fall_rate)} />
        <Tile label="被推後沒有跌倒" value={formatPercent(1 - summary.push_fall_rate)} />
      </SimpleGrid>
      <div>
        <Heading title="有沒有照指令走" note={motions.length > 0 ? '點一項就播放' : undefined} />
        {result.walks.map((walk) => (
          <button
            key={walk.name}
            type="button"
            className="run-row run-test"
            aria-pressed={walk.name === test}
            disabled={!motions.includes(walk.name)}
            onClick={() => onTest(walk.name)}
          >
            <IconPlayerPlayFilled size={12} />
            <span>
              {WALKS[walk.name] ?? walk.name}
              <small>
                指令 {mainSpeed(walk.command, walk.command)}，實際{' '}
                {walk.velocity ? mainSpeed(walk.command, walk.velocity) : '–'}
              </small>
            </span>
            <FallRate value={walk.fall_rate} />
          </button>
        ))}
      </div>
      <div>
        <Heading title={`走路時被推 ${result.push_seconds} 秒，跌倒的比例`} />
        <Table layout="fixed" verticalSpacing={4} horizontalSpacing={4} withRowBorders={false}>
          <Table.Thead>
            <Table.Tr>
              <Table.Th />
              {forces.map((force) => (
                <Table.Th key={force} ta="center">
                  {force} N
                </Table.Th>
              ))}
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {SIDES.map(([side, label]) => (
              <Table.Tr key={side}>
                <Table.Td className="nowrap">{label}</Table.Td>
                {forces.map((force) => {
                  const name = pushName(side, force);
                  const push = result.pushes.find((p) => p.side === side && p.force === force)!;
                  return (
                    <Table.Td key={force}>
                      <button
                        type="button"
                        className="run-row run-push"
                        aria-pressed={name === test}
                        aria-label={`${label} ${force} N，${formatPercent(push.fall_rate)} 跌倒`}
                        disabled={!motions.includes(name)}
                        onClick={() => onTest(name)}
                      >
                        <FallRate value={push.fall_rate} short />
                      </button>
                    </Table.Td>
                  );
                })}
              </Table.Tr>
            ))}
          </Table.Tbody>
        </Table>
      </div>
    </>
  );
}

export function Heading({ title, note }: { title: string; note?: string }) {
  return (
    <Group justify="space-between" mb={4}>
      <Text size="sm" fw={600}>
        {title}
      </Text>
      {note && (
        <Text size="xs" c="dimmed">
          {note}
        </Text>
      )}
    </Group>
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

function FallRate({ value, short }: { value: number; short?: boolean }) {
  const color = value === 0 ? 'good' : value < 0.5 ? 'fair' : 'bad';
  return (
    <span className="run-fall" data-level={color}>
      {short ? formatPercent(value) : value === 0 ? '沒有跌倒' : `${formatPercent(value)} 跌倒`}
    </span>
  );
}

function Tile({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <Text size="xs" c="dimmed">
        {label}
      </Text>
      <Text size="lg" fw={600} className="tabular">
        {value}
      </Text>
    </div>
  );
}
