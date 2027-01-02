import { Alert, Badge, Button, Card, Center, Group, Loader, Modal, Stack, Text, Tooltip } from '@mantine/core';
import { useDisclosure } from '@mantine/hooks';
import { notifications } from '@mantine/notifications';
import type { ReactNode } from 'react';

import { type EngineId, errorMessage, isActive, type Job, type Run, useStopJob } from '../api/client';
import { FRAMEWORKS, physicsPlain, simulatorPlain, UNKNOWN } from '../lib/runs';

const STATUS: Record<Job['status'], { label: string; color: string }> = {
  queued: { label: '排隊中', color: 'gray.5' },
  running: { label: '訓練中', color: 'indigo.5' },
  stopping: { label: '停止中', color: 'yellow.5' },
  completed: { label: '完成', color: 'green.5' },
  stopped: { label: '已停止', color: 'gray.5' },
  failed: { label: '失敗', color: 'red.5' },
};

export function StatusBadge({ status }: { status: Job['status'] }) {
  const { label, color } = STATUS[status];
  return (
    <Badge
      color={color}
      variant="dot"
      className="status"
      data-status={status}
      style={{ flexShrink: 0 }}
      styles={{ label: { overflow: 'visible' } }}
    >
      {label}
    </Badge>
  );
}

/** Each kind of software has its own colour, whichever program it names. */
function Label(props: { text: string; color: string; plain: string }) {
  return (
    <Tooltip label={props.plain} multiline maw={300} events={{ hover: true, focus: true, touch: true }}>
      <Badge
        color={props.color}
        variant="dot"
        className="status"
        style={{ flexShrink: 0 }}
        styles={{ label: { overflow: 'visible' } }}
      >
        {props.text}
      </Badge>
    </Tooltip>
  );
}

/** Which program trains. `name` is the run's: some are named after settings taken from the other one. */
export function FrameworkBadge({ engine, name = '' }: { engine: EngineId; name?: string }) {
  const { label, plain } = FRAMEWORKS[engine];
  const copied = engine === 'isaaclab' && /mjlab/i.test(name);
  return (
    <Label
      text={label}
      color="blue.5"
      plain={`訓練框架：執行強化學習。${plain}${copied ? '名稱裡的 mjlab 是指獎勵設定照 mjlab 版。' : ''}`}
    />
  );
}

export function SimulatorBadge({ world }: { world: Run['world'] }) {
  return <Label text={world.simulator ?? UNKNOWN} color="teal.5" plain={simulatorPlain(world)} />;
}

export function PhysicsBadge({ world }: { world: Run['world'] }) {
  return <Label text={world.physics_engine ?? UNKNOWN} color="violet.5" plain={physicsPlain(world)} />;
}

export function Section(props: { title: ReactNode; right?: ReactNode; children: ReactNode }) {
  return (
    <Card withBorder>
      <Group justify="space-between" mb="sm" mih={30}>
        <Text size="sm" fw={600}>
          {props.title}
        </Text>
        {props.right}
      </Group>
      {props.children}
    </Card>
  );
}

/** One number with its name above it. */
export function Stat({ label, value }: { label: string; value: ReactNode }) {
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

/** For `onError`: shows what the backend answered. */
export const showError = (title: string) => (error: unknown) =>
  notifications.show({ color: 'red', title, message: errorMessage(error) });

/** Loading and error states, so pages only deal with data that has arrived. */
export function Loaded<T>(props: {
  query: { data: T | undefined; error: unknown };
  children: (data: T) => ReactNode;
}) {
  const { data, error } = props.query;
  if (data !== undefined) return props.children(data);
  if (error) {
    return (
      <Alert color="red" title="讀取失敗">
        {errorMessage(error)}
      </Alert>
    );
  }
  return (
    <Center p="xl">
      <Loader />
    </Center>
  );
}

export function ReadingCode() {
  return (
    <Group gap="xs">
      <Loader size="xs" />
      <Text size="sm">正在讀取目前的程式碼。改過程式後第一次讀取約需 10 到 30 秒。</Text>
    </Group>
  );
}

export function StopButton({ job }: { job: Job }) {
  const [opened, { open, close }] = useDisclosure();
  const stop = useStopJob();
  if (job.status !== 'queued' && !isActive(job)) return null;
  const queued = job.status === 'queued';
  const confirm = () =>
    stop.mutate(job.id, {
      onError: (error) => notifications.show({ color: 'red', message: errorMessage(error) }),
      onSettled: close,
    });
  return (
    <>
      <Button size="xs" color="red" variant="light" onClick={open} disabled={job.status === 'stopping'}>
        {queued ? '取消排隊' : '停止'}
      </Button>
      <Modal opened={opened} onClose={close} title={queued ? '取消排隊？' : '停止訓練？'}>
        <Stack>
          <Text size="sm">
            {queued
              ? `「${job.name}」不會開始訓練。`
              : `「${job.name}」會停止。已經存下的檢查點會保留，上次存檔之後的進度會遺失。`}
          </Text>
          <Group justify="flex-end">
            <Button variant="default" onClick={close}>
              返回
            </Button>
            <Button color="red" onClick={confirm} loading={stop.isPending}>
              {queued ? '取消排隊' : '停止訓練'}
            </Button>
          </Group>
        </Stack>
      </Modal>
    </>
  );
}
