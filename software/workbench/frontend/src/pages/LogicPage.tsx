import { Anchor, Group, Stack, Text, Title } from '@mantine/core';
import { Link } from 'react-router';

import { type EngineId, useCurrentRecipe, useRunRecipe } from '../api/client';
import { Loaded, ReadingCode, StatusBadge } from '../components/common';
import { RecipeView } from '../components/RecipeView';
import { SourcePicker } from '../components/SourcePicker';

/** How the policy is trained: by the running training, the code on disk, or an earlier run. */
export function LogicPage() {
  return (
    <Stack>
      <Title order={3}>訓練邏輯</Title>
      <Text size="sm" c="dimmed">
        策略的訓練方式：獎勵函數、觀測、動作等設定，以及每一項在哪個檔案修改。
      </Text>
      <SourcePicker>
        {(source) =>
          source.kind === 'run' ? (
            <OfRun key={source.runId} runId={source.runId} live={source.live} />
          ) : (
            <OfCode key={`${source.engine} ${source.task}`} engine={source.engine} task={source.task} />
          )
        }
      </SourcePicker>
    </Stack>
  );
}

function OfRun({ runId, live }: { runId: string; live: boolean }) {
  const query = useRunRecipe(runId, live);
  return (
    <>
      <Group gap="xs">
        {live && <StatusBadge status="running" />}
        <Anchor size="sm" component={Link} to={`/runs/${runId}`}>
          看這筆訓練的曲線和保存的程式碼
        </Anchor>
      </Group>
      <Loaded query={query}>{(recipe) => <RecipeView recipe={recipe} />}</Loaded>
    </>
  );
}

function OfCode({ engine, task }: { engine: EngineId; task: string }) {
  const query = useCurrentRecipe(engine, task);
  if (query.isLoading) return <ReadingCode />;
  return <Loaded query={query}>{(recipe) => <RecipeView recipe={recipe} />}</Loaded>;
}
