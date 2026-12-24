import { Anchor, Checkbox, Table, Text } from '@mantine/core';
import { Link } from 'react-router';

import type { Run } from '../api/client';
import { formatNumber } from '../lib/metrics';
import { formatTime } from '../lib/time';

export function RunTable(props: {
  runs: Run[];
  selected?: string[];
  onToggle?: (id: string) => void;
}) {
  const { runs, selected, onToggle } = props;
  if (runs.length === 0) return <Text c="dimmed">還沒有訓練紀錄。</Text>;
  return (
    <Table.ScrollContainer minWidth={760}>
      <Table highlightOnHover verticalSpacing="xs">
        <Table.Thead>
          <Table.Tr>
            {onToggle && <Table.Th w={40} aria-label="選取" />}
            <Table.Th>名稱</Table.Th>
            <Table.Th>任務</Table.Th>
            <Table.Th className="numeric">輪數</Table.Th>
            <Table.Th className="numeric">最後獎勵</Table.Th>
            <Table.Th className="numeric">回合長度</Table.Th>
            <Table.Th className="numeric">最後更新</Table.Th>
          </Table.Tr>
        </Table.Thead>
        <Table.Tbody>
          {runs.map((run) => (
            <Table.Tr key={run.id}>
              {onToggle && (
                <Table.Td>
                  <Checkbox
                    aria-label={`選取 ${run.name}`}
                    checked={selected?.includes(run.id) ?? false}
                    onChange={() => onToggle(run.id)}
                  />
                </Table.Td>
              )}
              <Table.Td>
                <Anchor component={Link} to={`/runs/${run.id}`} size="sm" fw={600}>
                  {run.name}
                </Anchor>
                <Text size="xs" c="dimmed">
                  {run.engine_label}
                </Text>
              </Table.Td>
              <Table.Td>
                <Text size="sm">{run.task ?? run.experiment}</Text>
              </Table.Td>
              <Table.Td className="numeric nowrap">
                {run.iteration?.toLocaleString('en-US') ?? '–'}
                {run.iterations_planned !== null &&
                  ` / ${run.iterations_planned.toLocaleString('en-US')}`}
              </Table.Td>
              <Table.Td className="numeric">{formatNumber(run.reward)}</Table.Td>
              <Table.Td className="numeric">{formatNumber(run.episode_length)}</Table.Td>
              <Table.Td className="numeric nowrap">{formatTime(run.updated_at)}</Table.Td>
            </Table.Tr>
          ))}
        </Table.Tbody>
      </Table>
    </Table.ScrollContainer>
  );
}
