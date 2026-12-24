import { Alert, Badge, Button, Center, Code, Group, Loader, Stack, Text } from '@mantine/core';

import { useCloseViewer, type View } from '../api/client';
import { Section, showError } from './common';
import { RobotControls } from './RobotControls';

const PICTURE = '/viser/';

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
      {status === 'starting' && (
        <Center h={300}>
          <Stack align="center">
            <Loader />
            <Text size="sm" c="dimmed">
              正在載入模擬。第一次要編譯，可能需要一分鐘以上。
            </Text>
          </Stack>
        </Center>
      )}
      {status === 'failed' && (
        <Alert color="red" title="3D 播放已結束或啟動失敗">
          <Code block>{view.log || '沒有輸出'}</Code>
        </Alert>
      )}
      {status === 'ready' && (
        <Stack>
          <iframe
            key={view.started_at}
            title="機器人 3D 畫面"
            src={PICTURE}
            style={{ width: '100%', height: '60vh', border: 0, borderRadius: 8 }}
          />
          {robot && <RobotControls robot={robot} />}
        </Stack>
      )}
    </Section>
  );
}
