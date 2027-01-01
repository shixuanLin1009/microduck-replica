import { Stack, Text, Title } from '@mantine/core';
import { Navigate } from 'react-router';

import { type EngineId, useCurrentEnvironment } from '../api/client';
import { Loaded, ReadingCode } from '../components/common';
import { EnvironmentView } from '../components/EnvironmentView';
import { SourcePicker } from '../components/SourcePicker';

/** Everything that describes the simulated world, and where each number is changed. */
export function EnvironmentPage() {
  return (
    <Stack>
      <Title order={3}>模擬環境</Title>
      <Text size="sm" c="dimmed">
        目前程式碼裡的模擬參數。某一筆訓練當時的參數，在那一筆的「設定」裡。
      </Text>
      <SourcePicker runs={false}>
        {(source) =>
          source.kind === 'run' ? (
            // An address from before runs had a page for this.
            <Navigate to={`/runs/${source.runId}?tab=settings`} replace />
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
