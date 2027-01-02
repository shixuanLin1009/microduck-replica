import { Group, Progress, SimpleGrid, Stack, Text } from '@mantine/core';

import { useSystem } from '../api/client';
import { Loaded, Section } from './common';

function Meter(props: { label: string; value: string; percent: number | null; note?: string }) {
  return (
    <Stack gap={4}>
      <Group justify="space-between" gap="xs">
        <Text size="xs" c="dimmed">
          {props.label}
        </Text>
        <Text size="sm" fw={600} className="tabular">
          {props.value}
        </Text>
      </Group>
      {props.percent !== null && <Progress size="sm" color="var(--mantine-color-dimmed)" value={props.percent} aria-label={props.label} />}
      {props.note && (
        <Text size="xs" c="dimmed">
          {props.note}
        </Text>
      )}
    </Stack>
  );
}

const gb = (mb: number | null) => (mb === null ? '–' : (mb / 1024).toFixed(1));

export function SystemPanel() {
  const query = useSystem();
  return (
    <Section title="電腦狀態">
      <Loaded query={query}>
        {(s) => (
          <Stack>
            {s.gpu_error && (
              <Text size="sm" c="red">
                {s.gpu_error}
              </Text>
            )}
            <SimpleGrid cols={{ base: 1, xs: 2, md: 4 }}>
              {s.gpus.map((gpu) => [
                <Meter
                  key={`${gpu.index}-load`}
                  label={gpu.name}
                  value={gpu.utilization === null ? '–' : `${gpu.utilization}%`}
                  percent={gpu.utilization}
                  note={[
                    gpu.temperature_c !== null && `${gpu.temperature_c}°C`,
                    gpu.power_w !== null && `${Math.round(gpu.power_w)} W`,
                  ]
                    .filter(Boolean)
                    .join('・')}
                />,
                <Meter
                  key={`${gpu.index}-memory`}
                  label="顯示記憶體"
                  value={`${gb(gpu.memory_used_mb)} / ${gb(gpu.memory_total_mb)} GB`}
                  percent={
                    gpu.memory_used_mb !== null && gpu.memory_total_mb
                      ? (gpu.memory_used_mb / gpu.memory_total_mb) * 100
                      : null
                  }
                />,
              ])}
              <Meter label="CPU" value={`${Math.round(s.cpu_percent)}%`} percent={s.cpu_percent} />
              <Meter
                label="記憶體"
                value={`${s.memory_used_gb.toFixed(0)} / ${s.memory_total_gb.toFixed(0)} GB`}
                percent={(s.memory_used_gb / s.memory_total_gb) * 100}
                note={`磁碟剩 ${s.disk_free_gb.toFixed(0)} GB`}
              />
            </SimpleGrid>
            {s.gpu_processes.length > 0 && (
              <Text size="xs" c="dimmed">
                正在用 GPU 運算：
                {s.gpu_processes.map((p) => `${p.name}（${gb(p.memory_mb)} GB）`).join('、')}
              </Text>
            )}
          </Stack>
        )}
      </Loaded>
    </Section>
  );
}
