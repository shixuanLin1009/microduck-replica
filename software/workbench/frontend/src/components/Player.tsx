import {
  Alert,
  Badge,
  Button,
  Center,
  Code,
  Grid,
  Group,
  Loader,
  Stack,
  Text,
} from '@mantine/core';

import { useEffect, useState } from 'react';

import { useCloseViewer, type View } from '../api/client';
import { Section, showError } from './common';
import { passKeysOn, RobotControls } from './RobotControls';

export const PICTURE = '/viser/';

/** The controls beside the picture replace Viser's own panel, which covers a third of it. */
function prepare(picture: Window) {
  const style = picture.document.createElement('style');
  style.textContent = '.mantine-Paper-root { display: none !important }';
  picture.document.head.append(style);
  passKeysOn(picture);
}

/** The open 3D view, with controls when the robot takes commands. */
export function Player({ view }: { view: View }) {
  const close = useCloseViewer();
  const { settings, status, robot } = view;
  const file = robot?.checkpoint ?? settings.checkpoint.file;

  return (
    <Section
      title={`${settings.checkpoint.run_id.split('~').at(-1)}・${file}`}
      right={
        <Group gap="xs">
          {settings.follow && (
            <Badge variant="light" size="sm">
              自動換成最新檢查點
            </Badge>
          )}
          {status === 'ready' && (
            <Button component="a" href={PICTURE} target="_blank" size="xs" variant="default">
              在新分頁開啟
            </Button>
          )}
          <Button
            size="xs"
            color="red"
            variant="light"
            loading={close.isPending}
            onClick={() => close.mutate(undefined, { onError: showError('3D 播放') })}
          >
            關閉
          </Button>
        </Group>
      }
    >
      {status === 'ready' ? (
        <Grid>
          <Grid.Col span={{ base: 12, lg: robot ? 8 : 12 }}>
            <Picture view={view} className="picture" />
          </Grid.Col>
          {robot && (
            <Grid.Col span={{ base: 12, lg: 4 }}>
              <RobotControls robot={robot} />
            </Grid.Col>
          )}
        </Grid>
      ) : (
        <Picture view={view} />
      )}
    </Section>
  );
}

/** Viser's picture, or why there is none yet. */
export function Picture({ view, className }: { view: View; className?: string }) {
  const [picture, setPicture] = useState<Window | null>(null);
  const steerable = view.robot !== null;
  // The picture is often there about a second before the robot takes commands.
  useEffect(() => {
    if (picture && steerable) prepare(picture);
  }, [picture, steerable]);
  if (view.status === 'starting') {
    return (
      <Center mih={300} h="100%">
        <Stack align="center">
          <Loader />
          <Text size="sm" c="dimmed">
            正在載入模擬。第一次要編譯，可能需要一分鐘以上。
          </Text>
        </Stack>
      </Center>
    );
  }
  if (view.status === 'failed') {
    return (
      <Alert color="red" title="3D 播放已結束或啟動失敗">
        <Code block>{view.log || '沒有輸出'}</Code>
      </Alert>
    );
  }
  return (
    <iframe
      key={view.started_at}
      title="機器人 3D 畫面"
      src={PICTURE}
      className={className}
      onLoad={({ currentTarget }) => setPicture(currentTarget.contentWindow)}
    />
  );
}
