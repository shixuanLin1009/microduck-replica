import {
  Alert,
  Button,
  Center,
  Grid,
  Group,
  Loader,
  ScrollArea,
  Select,
  Stack,
  Text,
  Title,
  UnstyledButton,
} from '@mantine/core';
import { useQuery } from '@tanstack/react-query';
import { useState } from 'react';

import { type Part, partUrl, useModel, useModels } from '../api/client';
import { Loaded, Section } from '../components/common';
import { PartView } from '../components/PartView';
import { loadStl, thumbnail } from '../lib/stl';

const useGeometry = (url: string) =>
  useQuery({
    queryKey: ['stl', url],
    queryFn: () => loadStl(url),
    staleTime: Infinity,
    structuralSharing: false,
  });

const useThumbnail = (url: string) => {
  const geometry = useGeometry(url).data;
  return useQuery({
    queryKey: ['thumbnail', url],
    queryFn: () => thumbnail(geometry!),
    enabled: geometry !== undefined,
    staleTime: Infinity,
  }).data;
};

const size = (part: Part) => part.size_mm.map((v) => v.toFixed(1)).join(' × ');

export default function PartsPage() {
  const files = useModels();
  const [chosen, setChosen] = useState<string | null>(null);
  return (
    <Stack>
      <Title order={3}>列印零件</Title>
      <Loaded query={files}>
        {(all) => {
          const file = all.find((f) => f.id === chosen) ?? all[0];
          if (!file) {
            return (
              <Alert>
                找不到 3MF 或 STL 檔。請在 workbench.toml 的 [models] folders 填入放零件的資料夾。
              </Alert>
            );
          }
          return (
            <>
              <Select
                label="檔案"
                maw={620}
                data={all.map((f) => ({ value: f.id, label: `${f.folder}/${f.name}` }))}
                value={file.id}
                onChange={setChosen}
                allowDeselect={false}
                searchable
              />
              <PartList key={file.id} fileId={file.id} />
            </>
          );
        }}
      </Loaded>
    </Stack>
  );
}

function PartList({ fileId }: { fileId: string }) {
  const model = useModel(fileId);
  const [index, setIndex] = useState(0);
  return (
    <Loaded query={model}>
      {({ parts }) => {
        const part = parts[index];
        if (!part) return <Alert>這個檔案裡沒有零件。</Alert>;
        return (
          <Grid>
            <Grid.Col span={{ base: 12, md: 4 }}>
              <Section title={`零件（${parts.length} 種）`}>
                <ScrollArea.Autosize mah={{ base: 260, md: '68vh' }}>
                  <Stack gap={4}>
                    {parts.map((p) => (
                      <PartRow
                        key={p.index}
                        part={p}
                        url={partUrl(fileId, p.index)}
                        active={p.index === index}
                        onClick={() => setIndex(p.index)}
                      />
                    ))}
                  </Stack>
                </ScrollArea.Autosize>
              </Section>
            </Grid.Col>
            <Grid.Col span={{ base: 12, md: 8 }}>
              <PartPanel key={index} part={part} url={partUrl(fileId, index)} />
            </Grid.Col>
          </Grid>
        );
      }}
    </Loaded>
  );
}

function PartRow(props: { part: Part; url: string; active: boolean; onClick: () => void }) {
  const { part, url, active, onClick } = props;
  const image = useThumbnail(url);
  return (
    <UnstyledButton
      onClick={onClick}
      aria-pressed={active}
      p={6}
      bg={active ? 'var(--mantine-primary-color-light)' : undefined}
      style={{ borderRadius: 8 }}
    >
      <Group wrap="nowrap" gap="sm">
        <div style={{ width: 56, height: 56, flexShrink: 0 }}>
          {image && <img src={image} alt="" width={56} height={56} />}
        </div>
        <div style={{ minWidth: 0 }}>
          <Text size="sm" fw={600} truncate title={part.name}>
            {part.name}
            {part.copies > 1 && ` ×${part.copies}`}
          </Text>
          <Text size="xs" c="dimmed">
            {size(part)} mm
          </Text>
          {part.plate && (
            <Text size="xs" c="dimmed" truncate>
              {part.plate}
            </Text>
          )}
        </div>
      </Group>
    </UnstyledButton>
  );
}

function PartPanel({ part, url }: { part: Part; url: string }) {
  const geometry = useGeometry(url);
  return (
    <Section
      title={part.name}
      right={
        <Button component="a" href={url} download={`${part.name}.stl`} size="xs" variant="default">
          下載 STL
        </Button>
      }
    >
      <Text size="sm" c="dimmed" mb="xs">
        {size(part)} mm・{part.triangles.toLocaleString('en-US')} 個三角形・
        {part.closed ? `體積 ${part.volume_cm3} cm³` : '表面沒有封閉，列印前要修補'}・格線每格 10 mm
      </Text>
      {geometry.data ? (
        <PartView geometry={geometry.data} height={part.size_mm[2] ?? 0} />
      ) : geometry.error ? (
        <Alert color="red">零件讀取失敗</Alert>
      ) : (
        <Center h={320}>
          <Loader />
        </Center>
      )}
    </Section>
  );
}
