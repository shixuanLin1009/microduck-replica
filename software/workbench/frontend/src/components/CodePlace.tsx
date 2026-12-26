import { ActionIcon, Badge, Code, CopyButton, Group, Text, Tooltip } from '@mantine/core';
import { IconCheck, IconCopy } from '@tabler/icons-react';

import type { CodeRef } from '../lib/terms';

/** File and line. The page is also opened from other computers, so it offers a copy, not a link. */
export function CodePlace({ place, label }: { place: CodeRef; label?: string }) {
  const full = `${place.path}:${place.line}`;
  const short = place.file.split('/').slice(-2).join('/');
  return (
    <Group gap={6} wrap="nowrap" align="center">
      {label && (
        <Text size="sm" className="nowrap">
          {label}
        </Text>
      )}
      <Tooltip label={full} multiline maw={480} style={{ overflowWrap: 'anywhere' }}>
        <Code style={{ overflowWrap: 'anywhere' }}>
          {short}:{place.line}
        </Code>
      </Tooltip>
      <CopyButton value={full}>
        {({ copied, copy }) => (
          <ActionIcon size="sm" variant="subtle" color="gray" onClick={copy} aria-label={`複製 ${short}:${place.line} 的完整路徑`}>
            {copied ? <IconCheck size={14} /> : <IconCopy size={14} />}
          </ActionIcon>
        )}
      </CopyButton>
      <Badge size="xs" variant="light" color={place.own ? 'green' : 'gray'} style={{ flexShrink: 0 }}>
        {place.own ? '你的專案' : '框架內建'}
      </Badge>
    </Group>
  );
}

/** The repository can be checked out more than once, and changes in one copy do not reach another. */
export function OtherCheckout({ folder }: { folder?: string | null }) {
  if (!folder) return null;
  return (
    <Text size="sm">
      這筆訓練用的是另一份工作目錄的程式碼，要改請改這裡面的檔案：<Code style={{ overflowWrap: 'anywhere' }}>{folder}</Code>
    </Text>
  );
}

/** A piece of code with the place it comes from. */
export function CodeBlock({ place, label }: { place: CodeRef; label: string }) {
  return (
    <div>
      <CodePlace place={place} label={label} />
      <Code block mt={4} className="source">
        {place.text}
      </Code>
    </div>
  );
}
