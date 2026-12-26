import { ActionIcon, Alert, Button, Loader, Select, Text, useComputedColorScheme, useMantineTheme } from '@mantine/core';
import { useReducedMotion } from '@mantine/hooks';
import { IconPlayerPauseFilled, IconPlayerPlayFilled } from '@tabler/icons-react';
import { type ReactNode, useEffect, useEffectEvent, useMemo, useRef, useState } from 'react';

import type { Motion } from '../../api/client';
import { isOnePlace, type Joint, jointsOf, placeOf } from '../../lib/anatomy';
import { formatNumber } from '../../lib/metrics';
import type { Scores } from '../../lib/motion';
import { type Playback, useFrame, usePlaying, useSpeed } from '../../lib/playback';
import type { Reading, Stage } from '../../lib/stage';
import { type Reward, type Term, termTitle } from '../../lib/terms';
import { testTitle } from '../../lib/tests';
import { Value } from './LogicPanel';
import type { Recording } from './RunWorkspace';

const BAR = 84;
const TOP = 12;
const SPEEDS = [1, 0.5, 0.25];

interface Props {
  /** Width covered by the panels at the left. 0 when they are below. */
  insetLeft: number;
  motion: Motion | null;
  playback: Playback | null;
  scores: Scores | null;
  tests: string[];
  test: string | null;
  onTest: (name: string) => void;
  terms: (Term | Reward)[];
  picked: string | null;
  marked: string | null;
  onPick: (id: string | null) => void;
  onHover: (id: string | null) => void;
  /** The joints of the marked term, numbered on the robot. */
  joints: Joint[];
  joint: string | null;
  onJoint: (name: string) => void;
  onJointHover: (name: string | null) => void;
  showCommand: boolean;
  recording: Recording | null;
}

/** The recorded robot, with the training logic pinned to its body. */
export function DuckView(props: Props) {
  const { insetLeft, motion, playback, terms, picked, marked, joints, joint, recording } = props;
  const canvas = useRef<HTMLCanvasElement>(null);
  const pins = useRef<HTMLDivElement>(null);
  const marks = useRef<HTMLDivElement>(null);
  const [stage, setStage] = useState<Stage | null>(null);
  const [state, setState] = useState<'loading' | 'ready' | string>('loading');
  const [reading, setReading] = useState<Reading | null>(null);
  const calm = useReducedMotion(false, { getInitialValueInEffect: false });
  const scheme = useComputedColorScheme('light');
  const theme = useMantineTheme();
  const onPick = useEffectEvent((id: string | null) => props.onPick(id));

  useEffect(() => {
    let closed = false;
    let made: Stage | undefined;
    // The 3D library is large, so only this picture loads it.
    import('../../lib/stage')
      .then(async ({ Stage }) => {
        if (closed) return;
        made = new Stage(canvas.current!, calm);
        made.onPick = (id) => onPick(id);
        made.onReading = setReading;
        setStage(made);
        await made.load();
        if (!closed) setState('ready');
      })
      .catch((error: unknown) => {
        if (!closed) setState(error instanceof Error ? error.message : String(error));
      });
    return () => {
      closed = true;
      made?.dispose();
      setStage(null);
    };
  }, [calm]);

  useEffect(() => {
    if (playback && calm) playback.playing = false;
    stage?.setMotion(motion, playback);
  }, [stage, motion, playback, calm]);
  useEffect(() => {
    const { gray, dark } = theme.colors;
    stage?.setTheme(
      scheme === 'dark'
        ? { background: dark[8]!, floor: dark[7]!, line: dark[5]! }
        : { background: gray[0]!, floor: gray[1]!, line: gray[3]! },
    );
  }, [stage, scheme, theme]);
  useEffect(() => {
    stage?.setInsets({ left: insetLeft, top: TOP, bottom: BAR });
  }, [stage, insetLeft]);
  useEffect(() => stage?.showCommand(props.showCommand), [stage, props.showCommand]);

  // The same names every time the recipe is polled, so that the pins keep still.
  const names = [...new Set(terms.map((term) => term.name))].join('\n');
  const pinned = useMemo(
    () =>
      names
        .split('\n')
        .filter(Boolean)
        .map((name) => terms.find((term) => term.name === name)!),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [names],
  );
  useEffect(() => {
    const layer = pins.current!;
    stage?.setPins(
      pinned.map(({ name }, i) => ({
        id: name,
        place: placeOf(name),
        row: () => document.querySelector(`.run-term[data-term="${CSS.escape(name)}"]`),
        label: layer.querySelectorAll<HTMLElement>('.run-label')[i]!,
        line: layer.querySelectorAll('line')[i]!,
        dot: layer.querySelectorAll('circle')[i]!,
      })),
    );
  }, [stage, pinned]);

  const jointNames = joints.map(({ name }) => name).join();
  useEffect(() => {
    const buttons = [...marks.current!.querySelectorAll('button')];
    stage?.setJoints(joints.map(({ body }, i) => ({ body, element: buttons[i]! })));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [stage, jointNames]);

  const term = pinned.find((t) => t.name === marked);
  const turned = joints.find(({ name }) => name === joint)?.body;
  useEffect(() => {
    const height = term?.params.target_height;
    stage?.setFocus(
      term?.name ?? null,
      term
        ? {
            place: turned ? { ...placeOf(term.name), parts: [turned] } : placeOf(term.name),
            color: 'kind' in term && term.kind === 'penalty' ? '#e0601f' : '#0ca678',
            targetHeight: typeof height === 'number' ? height : undefined,
          }
        : null,
    );
  }, [stage, term, turned]);
  const pickedTerm = pinned.find((t) => t.name === picked);
  // Joints are all over the robot, so they are seen best with all of it in the picture.
  const close = pickedTerm !== undefined && jointsOf(pickedTerm).length === 0;
  const first = useRef(true);
  useEffect(() => {
    // The first picture already shows the whole robot.
    if (stage && !(first.current && !picked)) stage.flyTo(picked && close ? placeOf(picked) : null);
    first.current = false;
  }, [stage, picked, close]);

  // Dots move away from under a mouse that keeps still. Only the mouse itself changes the choice.
  const onPointerMove = ({ target }: { target: EventTarget }) => {
    const mark = (target as Element).closest<HTMLElement | SVGElement>('[data-term], [data-joint]');
    props.onHover(mark?.dataset.term ?? null);
    props.onJointHover(mark?.dataset.joint ?? null);
  };
  const onPointerLeave = () => {
    props.onHover(null);
    props.onJointHover(null);
  };

  return (
    <div className="run-stage" onPointerMove={onPointerMove} onPointerLeave={onPointerLeave}>
      <canvas ref={canvas} aria-label="機器人 3D 畫面" />
      <div ref={pins} key={names} className="run-pins" hidden={state !== 'ready'}>
        <svg aria-hidden data-joints={joints.length > 0}>
          {pinned.map((t) => (
            <g
              key={t.name}
              data-kind={'kind' in t ? t.kind : undefined}
              // It is in many places, which get numbers instead.
              data-joints={jointsOf(t).length > 0}
            >
              <line data-shown={isOnePlace(placeOf(t.name))} />
              <circle
                r={4.5}
                data-term={t.name}
                onClick={() => props.onPick(t.name)}
              />
            </g>
          ))}
        </svg>
        {pinned.map((t) => {
          const values = props.scores?.terms.get(t.name);
          return (
            <div key={t.name} className="run-label" data-kind={'kind' in t ? t.kind : undefined}>
              <span>{termTitle(t.name)}</span>
              {values && playback && <Value values={values} playback={playback} />}
            </div>
          );
        })}
      </div>
      <div ref={marks} key={jointNames} className="run-joints" hidden={state !== 'ready'}>
        {joints.map(({ name, title }, i) => (
          <button
            key={name}
            type="button"
            tabIndex={-1} // the same joints are buttons in the panel
            data-mode={!joint ? undefined : name === joint ? 'on' : 'off'}
            onClick={() => props.onJoint(name)}
            data-joint={name}
          >
            <span>
              <b>{i + 1}</b>
              {name === joint && title}
            </span>
          </button>
        ))}
      </div>
      {state === 'loading' && (
        <div className="run-message">
          <Loader size="sm" /> 正在載入機器人
        </div>
      )}
      {state !== 'loading' && state !== 'ready' && (
        <div className="run-message">
          <Alert color="red" title="無法顯示 3D 畫面">
            {state}
          </Alert>
        </div>
      )}
      {reading && state === 'ready' && (picked || props.showCommand) && (
        <ReadingCard reading={reading} level={term?.params.target_height} />
      )}
      {motion && playback ? (
        <Timeline key={motion.test} {...props} motion={motion} playback={playback} />
      ) : (
        <NoMotion recording={recording} />
      )}
    </div>
  );
}

function ReadingCard(props: { reading: Reading; level: unknown }) {
  const [value, label, legend] = describe(props.reading, props.level);
  return (
    <div className="run-reading">
      <b className="tabular">{value}</b>
      {label}
      <div>{legend}</div>
    </div>
  );
}

function describe(reading: Reading, level: unknown): [string, string, ReactNode] {
  const colors = (command: string, actual: string) => (
    <>
      <span className="run-command">藍</span>是{command}，<span className="run-actual">橘</span>是
      {actual}
    </>
  );
  switch (reading.hint) {
    case 'speed':
    case 'turn': {
      const unit = reading.hint === 'turn' ? 'rad/s' : 'm/s';
      return [
        `${reading.actual.toFixed(2)} ${unit}`,
        `指令 ${reading.command.toFixed(2)} ${unit}`,
        colors('指令', '實際'),
      ];
    }
    case 'tilt':
      return [`${reading.degrees.toFixed(1)}°`, '軀幹傾角', colors('正上方', '軀幹的方向')];
    case 'feet':
      return [
        `${(Math.max(...reading.heights) * 100).toFixed(1)} 公分`,
        '抬得較高那隻腳',
        <>
          <span className="run-ground">綠圈</span>著地，<span className="run-actual">橘圈</span>騰空
          {typeof level === 'number' && <div>藍色平面是 {formatNumber(level * 100)} 公分的目標</div>}
        </>,
      ];
  }
}

function NoMotion({ recording }: { recording: Recording | null }) {
  const text = !recording
    ? '還沒有檢查點，存好第一個之後就能錄下動作。'
    : recording.busy
      ? '正在評估並錄下動作，完成後會自動播放。'
      : recording.score?.status === 'failed'
        ? '評估失敗，原因在左邊的「評估」。'
        : recording.start
          ? '這個檢查點還沒有錄下動作。錄一次之後馬上就能播放。'
          : '不知道這筆訓練是哪個任務，請先在「評估」選擇。';
  return (
    <div className="run-timeline">
      {recording?.busy && <Loader size="sm" />}
      <Text size="sm" style={{ flex: 1 }}>
        {text}
      </Text>
      {recording && !recording.busy && (
        <Button
          size="xs"
          onClick={recording.start}
          disabled={!recording.start}
          loading={recording.starting}
        >
          錄下動作
        </Button>
      )}
    </div>
  );
}

function Timeline(props: Props & { motion: Motion; playback: Playback }) {
  const { motion, playback, scores, tests, test, onTest } = props;
  const frame = useFrame(playback);
  const playing = usePlaying(playback);
  const speed = useSpeed(playback);
  const last = playback.frames - 1;
  const seconds = (frames: number) => (frames / playback.fps).toFixed(1);
  return (
    <div className="run-timeline">
      <ActionIcon
        variant="subtle"
        size="lg"
        aria-label={playing ? '暫停' : '播放'}
        onClick={() => playback.toggle()}
      >
        {playing ? <IconPlayerPauseFilled size={18} /> : <IconPlayerPlayFilled size={18} />}
      </ActionIcon>
      <Select
        aria-label="播放哪一項測試"
        size="xs"
        className="run-test-select"
        allowDeselect={false}
        value={test}
        data={tests.map((name) => ({ value: name, label: testTitle(name, props.recording?.score?.result?.skill?.starts) }))}
        onChange={(name) => name && onTest(name)}
        maxDropdownHeight={420}
      />
      <div className="run-track">
        {scores && <TotalScore total={scores.total} />}
        <i style={{ left: `${(100 * frame) / Math.max(1, last)}%` }} />
        <input
          type="range"
          aria-label="播放位置"
          min={0}
          max={last}
          value={frame}
          onChange={({ currentTarget }) => playback.seek(Number(currentTarget.value))}
        />
      </div>
      <Text size="xs" c={motion.fell_at === null ? 'dimmed' : 'red'} className="tabular nowrap">
        {seconds(frame)} / {seconds(last)} 秒{motion.fell_at !== null && '，跌倒'}
      </Text>
      <Button
        variant="subtle"
        size="compact-sm"
        aria-label={`播放速度 ${speed} 倍`}
        onClick={() => playback.setSpeed(SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length]!)}
      >
        {speed}×
      </Button>
    </div>
  );
}

/** Total score at each moment, as the background of the timeline. */
function TotalScore({ total }: { total: number[] }) {
  const high = Math.max(...total, 1e-6);
  const points = total.map((value, i) => `${i},${100 - (92 * Math.max(0, value)) / high}`);
  const last = Math.max(1, total.length - 1);
  return (
    <svg viewBox={`0 0 ${last} 100`} preserveAspectRatio="none" aria-hidden>
      <title>總獎勵</title>
      <polygon points={`0,100 ${points.join(' ')} ${last},100`} />
    </svg>
  );
}
