import { Stack, Text, Title } from '@mantine/core';

import { type EngineId, useCurrentEnvironment } from '../api/client';
import { Loaded, ReadingCode } from '../components/common';
import { EnvironmentView, RunEnvironment } from '../components/EnvironmentView';
import { SourcePicker } from '../components/SourcePicker';

/** Everything that describes the simulated world, and where each number is changed. */
export function EnvironmentPage() {
  return (
    <Stack>
      <Title order={3}>模擬環境</Title>
      <Text size="sm" c="dimmed">
        模擬世界的所有參數：馬達、電壓、摩擦、重量、感測器誤差、地形和物理引擎。獎勵和 PPO 在「訓練邏輯」頁。要看某一筆訓練的環境，也可以在訓練紀錄點進那一筆，打開「設定」。
      </Text>
      <SourcePicker>
        {(source) =>
          source.kind === 'run' ? (
            <RunEnvironment key={source.runId} runId={source.runId} />
          ) : (
            <OfCode key={`${source.engine} ${source.task}`} engine={source.engine} task={source.task} />
          )
        }
      </SourcePicker>
    </Stack>
  );
}

function OfCode({ engine, task }: { engine: EngineId; task: string }) {
  const query = useCurrentEnvironment(engine, task);
  if (query.isLoading) return <ReadingCode />;
  return <Loaded query={query}>{(found) => <EnvironmentView environment={found} />}</Loaded>;
}
