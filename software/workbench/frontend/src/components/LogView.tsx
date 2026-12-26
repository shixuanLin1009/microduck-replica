import { Group, Switch, Text } from '@mantine/core';
import { useEffect, useRef, useState } from 'react';

import { errorMessage, fetchLog } from '../api/client';

const MAX_LINES = 3000;

/** Follows a job's output, asking only for what was added since the last request. */
export function LogView({ jobId, live }: { jobId: number; live: boolean }) {
  const [text, setText] = useState('');
  const [skipped, setSkipped] = useState(false);
  const [error, setError] = useState<string>();
  const [follow, setFollow] = useState(true);
  const box = useRef<HTMLPreElement>(null);
  const offset = useRef<number>(undefined);

  useEffect(() => {
    offset.current = undefined;
    setText('');
    setSkipped(false);
  }, [jobId]);

  // Runs once more when `live` turns false, which picks up the last lines.
  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    const poll = async () => {
      try {
        const chunk = await fetchLog(jobId, offset.current);
        if (cancelled) return;
        offset.current = chunk.next_offset;
        setError(undefined);
        if (chunk.skipped) setSkipped(true);
        if (chunk.text) {
          setText((old) => {
            const lines = (old + chunk.text).split('\n');
            if (lines.length > MAX_LINES) setSkipped(true);
            return lines.slice(-MAX_LINES).join('\n');
          });
        }
      } catch (problem) {
        if (!cancelled) setError(errorMessage(problem));
      }
      if (!cancelled && live) timer = window.setTimeout(poll, 1500);
    };
    void poll();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [jobId, live]);

  useEffect(() => {
    if (follow && box.current) box.current.scrollTop = box.current.scrollHeight;
  }, [text, follow]);

  return (
    <>
      <Group justify="space-between" mb="xs">
        <Text size="sm" c={error ? 'red' : 'dimmed'}>
          {error ?? (skipped ? '只顯示最後一段，完整紀錄在本機的工作資料夾' : '')}
        </Text>
        <Switch
          size="sm"
          label="自動捲到最新"
          checked={follow}
          onChange={(event) => setFollow(event.currentTarget.checked)}
        />
      </Group>
      <pre className="log" ref={box} tabIndex={0} aria-label="訓練輸出">
        {text || '還沒有輸出'}
      </pre>
    </>
  );
}
