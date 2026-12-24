import { Badge, Button, Code, Group, Stack, Table, Tabs, Text, Title } from '@mantine/core';
import { useMemo } from 'react';
import { Link, useParams } from 'react-router';

import { isActive, type Schemas, useJobs, useRun, useRunRecipe } from '../api/client';
import { Loaded } from '../components/common';
import { RecipeView } from '../components/RecipeView';
import { RunCharts } from '../components/RunCharts';
import { SavedCode } from '../components/SavedCode';
import { ScorePanel } from '../components/ScorePanel';
import { formatTime } from '../lib/time';

export function RunPage() {
  const { runId } = useParams();
  const { data: jobs } = useJobs();
  const job = jobs?.find((j) => j.run_id === runId);
  const live = job !== undefined && isActive(job);
  const query = useRun(runId, live);
  return (
    <Loaded query={query}>
      {(detail) => (
        <Stack>
          <Group justify="space-between">
            <Stack gap={2}>
              <Title order={3}>{detail.summary.name}</Title>
              <Group gap="xs">
                <Badge variant="light">{detail.summary.engine_label}</Badge>
                <Text size="sm">{detail.summary.task ?? detail.summary.experiment}</Text>
                <Text size="sm" c="dimmed">
                  {formatTime(detail.summary.started_at)} 開始
                </Text>
              </Group>
            </Stack>
            {job && (
              <Button component={Link} to={`/jobs/${job.id}`} variant="default">
                工作與輸出紀錄
              </Button>
            )}
          </Group>
          <RunTabs detail={detail} live={live} />
        </Stack>
      )}
    </Loaded>
  );
}

function Logic({ runId, live }: { runId: string; live: boolean }) {
  const query = useRunRecipe(runId, live);
  return <Loaded query={query}>{(recipe) => <RecipeView recipe={recipe} />}</Loaded>;
}

function RunTabs({ detail, live }: { detail: Schemas['RunDetail']; live: boolean }) {
  const { summary, tags } = detail;
  // Keeps the charts from redrawing when a poll returns the same tags.
  const tagKey = tags.join('\n');
  const runs = useMemo(
    () => [{ id: summary.id, name: summary.name, tags: tagKey ? tagKey.split('\n') : [] }],
    [summary.id, summary.name, tagKey],
  );
  return (
    <Tabs defaultValue={live || summary.engine !== 'isaaclab' ? 'charts' : 'score'} keepMounted={false}>
      <Tabs.List mb="md">
        <Tabs.Tab value="score">評估</Tabs.Tab>
        <Tabs.Tab value="charts">曲線</Tabs.Tab>
        <Tabs.Tab value="checkpoints">檢查點（{detail.checkpoints.length}）</Tabs.Tab>
        <Tabs.Tab value="logic">訓練邏輯</Tabs.Tab>
        <Tabs.Tab value="code">程式碼</Tabs.Tab>
        <Tabs.Tab value="settings">設定</Tabs.Tab>
      </Tabs.List>
      <Tabs.Panel value="score">
        <ScorePanel detail={detail} />
      </Tabs.Panel>
      <Tabs.Panel value="charts">
        <RunCharts runs={runs} live={live} />
      </Tabs.Panel>
      <Tabs.Panel value="checkpoints">
        <Table maw={640}>
          <Table.Thead>
            <Table.Tr>
              <Table.Th>檔案</Table.Th>
              <Table.Th className="numeric">輪數</Table.Th>
              <Table.Th className="numeric">大小</Table.Th>
              <Table.Th />
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {detail.checkpoints.map((checkpoint) => (
              <Table.Tr key={checkpoint.file}>
                <Table.Td>{checkpoint.file}</Table.Td>
                <Table.Td className="numeric">{checkpoint.iteration.toLocaleString('en-US')}</Table.Td>
                <Table.Td className="numeric">{(checkpoint.size_bytes / 1e6).toFixed(1)} MB</Table.Td>
                <Table.Td className="nowrap">
                  <Button
                    component={Link}
                    size="compact-xs"
                    mr="xs"
                    to={`/viewer?${new URLSearchParams({ run: summary.id, checkpoint: checkpoint.file })}`}
                  >
                    {summary.engine === 'isaaclab' ? '3D 操控' : '看 3D 動作'}
                  </Button>
                  <Button
                    component={Link}
                    size="compact-xs"
                    variant="light"
                    to={`/new?${new URLSearchParams({ run: summary.id, checkpoint: checkpoint.file })}`}
                  >
                    從這裡接續
                  </Button>
                </Table.Td>
              </Table.Tr>
            ))}
          </Table.Tbody>
        </Table>
      </Tabs.Panel>
      <Tabs.Panel value="logic">
        <Logic runId={summary.id} live={live} />
      </Tabs.Panel>
      <Tabs.Panel value="code">
        <SavedCode run={summary} />
      </Tabs.Panel>
      <Tabs.Panel value="settings">
        <Stack>
          <Text size="sm">
            資料夾：<Code>{detail.path}</Code>
          </Text>
          <Table maw={480}>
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
                      <Text span size="xs" c="dimmed">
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
      </Tabs.Panel>
    </Tabs>
  );
}
