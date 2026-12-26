import {
  ActionIcon,
  Button,
  Group,
  SegmentedControl,
  SimpleGrid,
  Slider,
  Stack,
  Switch,
  Text,
} from '@mantine/core';
import {
  IconArrowBackUp,
  IconArrowDown,
  IconArrowForwardUp,
  IconArrowLeft,
  IconArrowRight,
  IconArrowUp,
  IconPlayerStopFilled,
} from '@tabler/icons-react';
import { useEffect, useEffectEvent, useRef, useState } from 'react';

import { type RobotCommand, type RobotStatus, useSendCommand } from '../api/client';
import { showError } from './common';

/** Forward, left and turn, each -1, 0 or 1. */
type Direction = readonly [number, number, number];
type Side = 'front' | 'back' | 'left' | 'right';
type Ball = Extract<RobotCommand, { type: 'throw' }>['ball'];

const STOP: Direction = [0, 0, 0];
const KEYS: Record<string, Direction> = {
  KeyW: [1, 0, 0],
  ArrowUp: [1, 0, 0],
  KeyS: [-1, 0, 0],
  ArrowDown: [-1, 0, 0],
  KeyA: [0, 1, 0],
  KeyD: [0, -1, 0],
  KeyQ: [0, 0, 1],
  ArrowLeft: [0, 0, 1],
  KeyE: [0, 0, -1],
  ArrowRight: [0, 0, -1],
};
const PAD: { label: string; icon: typeof IconArrowUp; direction: Direction }[] = [
  { label: '左轉', icon: IconArrowBackUp, direction: [0, 0, 1] },
  { label: '前進', icon: IconArrowUp, direction: [1, 0, 0] },
  { label: '右轉', icon: IconArrowForwardUp, direction: [0, 0, -1] },
  { label: '向左走', icon: IconArrowLeft, direction: [0, 1, 0] },
  { label: '停', icon: IconPlayerStopFilled, direction: STOP },
  { label: '向右走', icon: IconArrowRight, direction: [0, -1, 0] },
];
const SIDES: { value: Side; label: string }[] = [
  { value: 'front', label: '前' },
  { value: 'back', label: '後' },
  { value: 'left', label: '左' },
  { value: 'right', label: '右' },
];
const BALLS: { value: Ball; label: string }[] = [
  { value: 'light', label: '小球 10 g' },
  { value: 'tennis', label: '網球 58 g' },
  { value: 'heavy', label: '重球 200 g' },
];

export function RobotControls({ robot }: { robot: RobotStatus }) {
  const { mutate } = useSendCommand();
  const send = (command: RobotCommand) => mutate(command, { onError: showError('操控') });
  return (
    <Stack>
      <Status robot={robot} send={send} />
      <SimpleGrid type="container" cols={{ base: 1, '680px': 3 }} spacing="lg">
        {robot.walks && <WalkControls send={send} />}
        <PushControls send={send} />
        <BallControls send={send} />
      </SimpleGrid>
    </Stack>
  );
}

/** Lets the walking keys work after a click in the 3D picture, which has its own window. */
export function passKeysOn(picture: Window) {
  const pass = (event: KeyboardEvent) => {
    if (!(event.code in KEYS) || (event.target as Element).closest('input, textarea')) return;
    event.preventDefault();
    event.stopPropagation(); // the picture would move its camera
    const { type, code, ctrlKey, metaKey } = event;
    document.body.dispatchEvent(new KeyboardEvent(type, { code, ctrlKey, metaKey, bubbles: true }));
  };
  picture.addEventListener('keydown', pass, true);
  picture.addEventListener('keyup', pass, true);
  picture.addEventListener('blur', () => window.dispatchEvent(new Event('blur')));
}

type Send = (command: RobotCommand) => void;

function Status({ robot, send }: { robot: RobotStatus; send: Send }) {
  const [follow, setFollow] = useState(true);
  const speeds = (values: number[]) =>
    `前 ${values[0]!.toFixed(2)}、左 ${values[1]!.toFixed(2)} m/s、左轉 ${values[2]!.toFixed(2)} rad/s`;
  return (
    <Group justify="space-between">
      <Stack gap={0}>
        <Text size="sm">
          {robot.walks
            ? `指令：${speeds(robot.command)}${robot.auto ? '（自動示範）' : ''}`
            : '會一直重複這個動作，不能叫它走路。'}
        </Text>
        {robot.walks && <Text size="sm">實際：{speeds(robot.velocity)}</Text>}
        <Text size="xs" c="dimmed">
          {robot.falls !== null && `跌倒 ${robot.falls} 次・`}播放速度 {robot.real_time_factor.toFixed(2)} 倍
        </Text>
      </Stack>
      <Group gap="sm">
        <Switch
          label="鏡頭跟著機器人"
          checked={follow}
          onChange={({ currentTarget: { checked } }) => {
            setFollow(checked);
            send({ type: 'camera', follow: checked });
          }}
        />
        {robot.walks && (
          <Button size="xs" variant="default" onClick={() => send({ type: 'auto' })}>
            自動示範
          </Button>
        )}
        <Button size="xs" variant="default" onClick={() => send({ type: 'reset' })}>
          {robot.walks ? '重新站好' : '從頭再做一次'}
        </Button>
      </Group>
    </Group>
  );
}

function WalkControls({ send }: { send: Send }) {
  const [speed, setSpeed] = useState(0.3);
  const held = useRef(new Set<string>());

  const walk = ([forward, left, turn]: Direction) =>
    send({ type: 'walk', forward: forward * speed, left: left * speed, turn: turn * speed * 2.5 });
  const walkHeld = () => {
    const sum = [0, 0, 0];
    for (const key of held.current) KEYS[key]!.forEach((value, i) => (sum[i]! += value));
    walk(sum.map(Math.sign) as unknown as Direction);
  };

  const onKey = useEffectEvent((event: KeyboardEvent) => {
    const down = event.type === 'keydown';
    const typing = (event.target as Element).closest('input, textarea, [role="slider"]');
    if (!(event.code in KEYS) || (down && (typing || event.ctrlKey || event.metaKey))) return;
    if (down) event.preventDefault(); // the arrows would scroll the page
    if (down === held.current.has(event.code)) return;
    if (down) held.current.add(event.code);
    else held.current.delete(event.code);
    walkHeld();
  });
  const releaseAll = useEffectEvent(() => {
    if (held.current.size === 0) return;
    held.current.clear();
    walkHeld();
  });
  useEffect(() => {
    const key = (event: KeyboardEvent) => onKey(event);
    const blur = () => releaseAll();
    window.addEventListener('keydown', key);
    window.addEventListener('keyup', key);
    window.addEventListener('blur', blur);
    return () => {
      window.removeEventListener('keydown', key);
      window.removeEventListener('keyup', key);
      window.removeEventListener('blur', blur);
    };
  }, []);

  return (
    <Stack gap="xs">
      <Text fw={600} size="sm">
        走路
      </Text>
      <Group align="flex-start">
        <SimpleGrid cols={3} spacing={6} w={156} style={{ flexShrink: 0 }}>
          {PAD.map(({ label, icon: Icon, direction }) => (
            <ActionIcon
              key={label}
              size={48}
              variant={direction === STOP ? 'filled' : 'light'}
              aria-label={label}
              title={label}
              onClick={() => walk(direction)}
            >
              <Icon size={22} />
            </ActionIcon>
          ))}
          <span />
          <ActionIcon size={48} variant="light" aria-label="後退" title="後退" onClick={() => walk([-1, 0, 0])}>
            <IconArrowDown size={22} />
          </ActionIcon>
        </SimpleGrid>
        <Text size="xs" c="dimmed" style={{ flex: '1 1 130px' }}>
          按鈕按一下就一直走，按「停」才停。鍵盤按住才走：W、S 前後，A、D 左右，Q、E
          轉向。
        </Text>
      </Group>
      <LabelledSlider label="速度" unit="m/s" value={speed} onChange={setSpeed} min={0.1} max={0.4} step={0.05} />
    </Stack>
  );
}

function PushControls({ send }: { send: Send }) {
  const [force, setForce] = useState(2);
  const [seconds, setSeconds] = useState(0.2);
  const push = (side: Side | 'top') => send({ type: 'push', side, force, seconds });
  return (
    <Stack gap="xs">
      <Text fw={600} size="sm">
        推它
      </Text>
      <Group gap={6}>
        {SIDES.map(({ value, label }) => (
          <Button key={value} size="xs" variant="light" onClick={() => push(value)}>
            從{label}面推
          </Button>
        ))}
        <Button size="xs" variant="light" onClick={() => push('top')}>
          從上面壓
        </Button>
      </Group>
      <LabelledSlider label="力道" unit="N" value={force} onChange={setForce} min={0.5} max={10} step={0.5} />
      <LabelledSlider label="時間" unit="秒" value={seconds} onChange={setSeconds} min={0.1} max={3} step={0.1} />
      <Text size="xs" c="dimmed">
        機器人大約重 8 N。推的時候畫面上會有一條紅線。
      </Text>
    </Stack>
  );
}

function BallControls({ send }: { send: Send }) {
  const [ball, setBall] = useState<Ball>('tennis');
  const [speed, setSpeed] = useState(3);
  return (
    <Stack gap="xs">
      <Text fw={600} size="sm">
        丟球
      </Text>
      <SegmentedControl
        size="xs"
        aria-label="球的種類"
        data={BALLS}
        value={ball}
        onChange={(value) => setBall(value as Ball)}
      />
      <Group gap={6}>
        {SIDES.map(({ value, label }) => (
          <Button
            key={value}
            size="xs"
            variant="light"
            onClick={() => send({ type: 'throw', ball, side: value, speed })}
          >
            從{label}面丟
          </Button>
        ))}
      </Group>
      <LabelledSlider label="球速" unit="m/s" value={speed} onChange={setSpeed} min={1} max={8} step={0.5} />
    </Stack>
  );
}

function LabelledSlider(props: {
  label: string;
  unit: string;
  value: number;
  onChange: (value: number) => void;
  min: number;
  max: number;
  step: number;
}) {
  const { label, unit, ...slider } = props;
  return (
    <div>
      <Text size="xs">
        {label} {props.value} {unit}
      </Text>
      <Slider {...slider} size="sm" label={null} thumbProps={{ 'aria-label': label }} />
    </div>
  );
}
