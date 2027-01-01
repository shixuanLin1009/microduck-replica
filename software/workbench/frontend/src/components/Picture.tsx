import { Alert, Center, Code, Loader, Stack, Text } from '@mantine/core';
import { useEffect, useState } from 'react';

import type { View } from '../api/client';
import { passKeysOn } from './RobotControls';

const PICTURE = '/viser/';

/** The controls beside the picture replace Viser's own panel, which covers a third of it. */
function prepare(picture: Window) {
  const style = picture.document.createElement('style');
  style.textContent = '.mantine-Paper-root { display: none !important }';
  picture.document.head.append(style);
  passKeysOn(picture);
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
