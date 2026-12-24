import { Accordion, Alert, Badge, Group, Stack, Table, Text } from '@mantine/core';

import { useChanges } from '../api/client';
import { formatValue } from '../lib/terms';
import { Loaded, Section } from './common';

const STATUS = {
  added: { label: '新增', color: 'green' },
  removed: { label: '刪除', color: 'red' },
  changed: { label: '修改', color: 'blue' },
};

/** A patch with its added and removed lines marked. */
export function Patch({ text }: { text: string }) {
  return (
    <pre className="source patch">
      {text.split('\n').map((line, i) => (
        <span
          key={i}
          className={
            /^(\+\+\+|---|@@|diff |index )/.test(line)
              ? 'patch-head'
              : line.startsWith('+')
                ? 'patch-add'
                : line.startsWith('-')
                  ? 'patch-remove'
                  : undefined
          }
        >
          {line}
          {'\n'}
        </span>
      ))}
    </pre>
  );
}

/** Settings and code that differ from one run to another, or to the code on disk now. */
export function ChangesView({ before, after }: { before: string; after: string | null }) {
  const query = useChanges(before, after);
  return (
    <Loaded query={query}>
      {({ settings, files, missing }) => (
        <Stack>
          {after === null && (
            <Text size="sm" c="dimmed">
              只比較任務和學習方法的設定。輪數、環境數、亂數種子和存檔間隔每次啟動都可以不同，所以不列出。
            </Text>
          )}
          <Section title={`設定差異（${settings.length}）`}>
            {settings.length === 0 ? (
              <Text size="sm">設定完全相同。</Text>
            ) : (
              <Table.ScrollContainer minWidth={420}>
                <Table>
                  <Table.Thead>
                    <Table.Tr>
                      <Table.Th>項目</Table.Th>
                      <Table.Th>之前</Table.Th>
                      <Table.Th>之後</Table.Th>
                    </Table.Tr>
                  </Table.Thead>
                  <Table.Tbody>
                    {settings.map((change) => (
                      <Table.Tr key={change.name}>
                        <Table.Td style={{ overflowWrap: 'anywhere' }}>{change.name}</Table.Td>
                        <Table.Td style={{ overflowWrap: 'anywhere' }}>{formatValue(change.before)}</Table.Td>
                        <Table.Td style={{ overflowWrap: 'anywhere' }}>{formatValue(change.after)}</Table.Td>
                      </Table.Tr>
                    ))}
                  </Table.Tbody>
                </Table>
              </Table.ScrollContainer>
            )}
          </Section>
          <Section title={files ? `程式碼差異（${files.length} 個檔案）` : '程式碼差異'}>
            {files === null ? (
              <Alert color="yellow">
                {missing.map((id) => id.split('~').at(-1)).join('、')} 沒有保存當時的程式碼，所以只能比較設定。
              </Alert>
            ) : files.length === 0 ? (
              <Text size="sm">程式碼完全相同。</Text>
            ) : (
              <Accordion variant="contained" multiple>
                {files.map((file) => (
                  <Accordion.Item key={file.name} value={file.name}>
                    <Accordion.Control>
                      <Group gap="xs">
                        <Badge size="sm" variant="light" color={STATUS[file.status].color}>
                          {STATUS[file.status].label}
                        </Badge>
                        <Text size="sm" style={{ overflowWrap: 'anywhere' }}>
                          {file.name}
                        </Text>
                      </Group>
                    </Accordion.Control>
                    <Accordion.Panel>
                      <Patch text={file.diff} />
                    </Accordion.Panel>
                  </Accordion.Item>
                ))}
              </Accordion>
            )}
          </Section>
        </Stack>
      )}
    </Loaded>
  );
}
