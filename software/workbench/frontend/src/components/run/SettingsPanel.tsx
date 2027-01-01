import { Anchor, Code, SegmentedControl, Stack, Table } from '@mantine/core';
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
    ['開始時間', formatTime(summary.started_at)],
  ];
  // The labels at the top of the page say the same where there is room for them.
  const labels = [
    ['訓練框架', summary.engine_label],
    ['模擬軟體', summary.world.simulator ?? UNKNOWN],
    ['物理引擎', summary.world.physics_engine ?? UNKNOWN],
  ];
  return (
    <Stack>
      <Table>
        <Table.Tbody>
          {[...rows, ...labels].map(([label, value], i) => (
            <Table.Tr key={label} hiddenFrom={i < rows.length ? undefined : 'lg'}>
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
          { value: 'training', label: 'PPO 設定' },
        ]}
        value={part}
        onChange={setPart}
      />
      {part === 'environment' ? <RunEnvironment runId={summary.id} /> : <Code block>{detail.agent_config}</Code>}
    </Stack>
  );
}
