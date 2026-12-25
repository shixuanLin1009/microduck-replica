import { Anchor, Code, SegmentedControl, Stack, Table, Text } from '@mantine/core';
import { useState } from 'react';
import { Link } from 'react-router';

import type { Job, Schemas } from '../../api/client';
import { taskCode, taskTitle, UNKNOWN, worldText } from '../../lib/runs';
import { formatTime } from '../../lib/time';
import { RunEnvironment } from '../EnvironmentView';

export function SettingsPanel({ detail, job }: { detail: Schemas['RunDetail']; job?: Job }) {
  const { summary } = detail;
  const [part, setPart] = useState('environment');
  const rows = [
    ['任務', `${taskTitle(summary)}（${taskCode(summary)}）`],
    ['模擬環境', worldText(summary.world) || UNKNOWN],
    ['訓練框架', summary.engine_label],
    ['模擬軟體', summary.world.simulator ?? UNKNOWN],
    ['物理引擎', summary.world.physics_engine ?? UNKNOWN],
    ['開始時間', formatTime(summary.started_at)],
  ];
  return (
    <Stack>
      <Table>
        <Table.Tbody>
          {rows.map(([label, value]) => (
            <Table.Tr key={label}>
              <Table.Td c="dimmed" className="nowrap">
                {label}
              </Table.Td>
              <Table.Td style={{ overflowWrap: 'anywhere' }}>{value}</Table.Td>
            </Table.Tr>
          ))}
          <Table.Tr>
            <Table.Td c="dimmed">資料夾</Table.Td>
            <Table.Td>
              <Code style={{ overflowWrap: 'anywhere' }}>{detail.path}</Code>
            </Table.Td>
          </Table.Tr>
        </Table.Tbody>
      </Table>
      {job && (
        <Anchor component={Link} to={`/jobs/${job.id}`} size="sm">
          工作與輸出紀錄
        </Anchor>
      )}
      <SegmentedControl
        aria-label="哪些設定"
        data={[
          { value: 'environment', label: '模擬環境參數' },
          { value: 'training', label: '獎勵權重與 PPO' },
        ]}
        value={part}
        onChange={setPart}
      />
      {part === 'environment' ? <RunEnvironment runId={summary.id} /> : <Training detail={detail} />}
    </Stack>
  );
}

function Training({ detail }: { detail: Schemas['RunDetail'] }) {
  return (
    <Stack>
      <Table>
        <Table.Thead>
          <Table.Tr>
            <Table.Th>獎勵項目</Table.Th>
            <Table.Th className="numeric">起始權重</Table.Th>
          </Table.Tr>
        </Table.Thead>
        <Table.Tbody>
          {detail.rewards.map((term) => (
            <Table.Tr key={term.name}>
              <Table.Td>
                {term.name}
                {term.scheduled && (
                  <Text size="xs" c="dimmed">
                    訓練中會自動調整
                  </Text>
                )}
              </Table.Td>
              <Table.Td className="numeric">{term.weight}</Table.Td>
            </Table.Tr>
          ))}
        </Table.Tbody>
      </Table>
      <Text size="sm" fw={600}>
        PPO 設定（agent.yaml）
      </Text>
      <Code block>{detail.agent_config}</Code>
    </Stack>
  );
}
