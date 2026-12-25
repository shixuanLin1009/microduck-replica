import { Alert, Badge, Button, Card, Center, Group, Loader, Modal, Stack, Text } from '@mantine/core';
import { useDisclosure } from '@mantine/hooks';
import { notifications } from '@mantine/notifications';
import type { ReactNode } from 'react';

import { errorMessage, isActive, type Job, useStopJob } from '../api/client';

const STATUS: Record<Job['status'], { label: string; color: string }> = {
  queued: { label: '排隊中', color: 'gray' },
  running: { label: '訓練中', color: 'blue' },
  stopping: { label: '停止中', color: 'yellow' },
  completed: { label: '完成', color: 'green' },
  stopped: { label: '已停止', color: 'gray' },
  failed: { label: '失敗', color: 'red' },
};

export function StatusBadge({ status }: { status: Job['status'] }) {
  const { label, color } = STATUS[status];
  return (
    <Badge color={color} variant="light">
      {label}
    </Badge>
  );
}

export function Section(props: { title: ReactNode; right?: ReactNode; children: ReactNode }) {
  return (
    <Card withBorder>
      <Group justify="space-between" mb="sm">
        <Text fw={600}>{props.title}</Text>
        {props.right}
      </Group>
      {props.children}
    </Card>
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
