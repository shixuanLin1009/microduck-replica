import { Accordion, Alert, Button, Code, Group, Select, Stack, Table, Text } from '@mantine/core';
import { IconDownload } from '@tabler/icons-react';
import { useState } from 'react';

import { type Schemas, useRunCode, useSavedFile } from '../api/client';
import { formatTime } from '../lib/time';
import { ChangesView, Patch } from './ChangesView';
import { Loaded, Section } from './common';

/** The code and settings that were saved when a run started. */
export function SavedCode({ run }: { run: Schemas['RunSummary'] }) {
  const query = useRunCode(run.id);
  const [comparing, setComparing] = useState(false);
  return (
    <Loaded query={query}>
      {({ snapshot, wrong_copy, engine_diffs }) => (
        <Stack>
          {snapshot ? (
            <Snapshot run={run} snapshot={snapshot} />
          ) : (
            <Alert color="yellow" title="這筆訓練沒有保存程式碼">
              {wrong_copy
                ? '當時保存到的是另一份工作目錄的程式碼，不是訓練它的那一份，所以不顯示。'
                : '它開始的時候，工作台還沒有這個功能或沒有開著。'}
              設定（獎勵權重、參數）仍然保留，可以在「訓練邏輯」查看。
            </Alert>
          )}
          {!snapshot && Object.keys(engine_diffs).length > 0 && (
            <Section title="訓練程式自己留下的未提交修改">
              <Diffs diffs={engine_diffs} />
            </Section>
          )}
          {comparing ? (
            <ChangesView before={run.id} after={null} />
          ) : (
            <Group>
              <Button variant="default" onClick={() => setComparing(true)} disabled={!run.task}>
                和電腦上目前的程式碼比較
              </Button>
            </Group>
          )}
        </Stack>
      )}
    </Loaded>
  );
}

function Diffs({ diffs }: { diffs: Record<string, string> }) {
  return (
    <Accordion variant="contained">
      {Object.entries(diffs).map(([name, text]) => (
        <Accordion.Item key={name} value={name}>
          <Accordion.Control>{name}</Accordion.Control>
          <Accordion.Panel>
            <Patch text={text} />
          </Accordion.Panel>
        </Accordion.Item>
      ))}
    </Accordion>
  );
}

function Snapshot({ run, snapshot }: { run: Schemas['RunSummary']; snapshot: Schemas['Snapshot'] }) {
  const { files, git, changed_since_start: changed } = snapshot;
  const [chosen, setChosen] = useState<string | null>(null);
  const diffs = Object.fromEntries(
    git.filter((state) => state.diff).map((state) => [state.folder, state.diff]),
  );
  const groups = [
    { group: '你的專案', items: files.filter((f) => f.own).map((f) => f.name) },
    { group: '框架內建', items: files.filter((f) => !f.own).map((f) => f.name) },
  ];
  return (
    <>
      {changed.length > 0 && (
        <Alert color="yellow" title="有檔案在訓練開始後才修改">
          保存的內容可能和實際訓練用的不同：{changed.join('、')}
        </Alert>
      )}
      <Section
        title="當時的程式碼"
        right={
          <Button component="a" href={`/api/runs/${run.id}/code.zip`} size="xs" leftSection={<IconDownload size={16} />}>
            下載全部
          </Button>
        }
      >
        <Stack>
          <Text size="sm">
            {snapshot.from_git
              ? `這 ${files.length} 個檔案是依訓練時記錄的版本，從 git 取回的。框架內建的檔案則是取回時電腦上的內容。`
              : `${formatTime(snapshot.created_at)} 保存了 ${files.length} 個檔案，${
                  snapshot.before_start
                    ? '在訓練開始前一刻。'
                    : `在訓練開始後 ${Math.round(snapshot.seconds_after_start ?? 0)} 秒。`
                }`}
          </Text>
          <Select
            label="查看檔案"
            placeholder="選一個檔案"
            searchable
            data={groups}
            value={chosen}
            onChange={setChosen}
          />
          {chosen && <FileText runId={run.id} name={chosen} />}
        </Stack>
      </Section>
      <Section title="版本">
        <Stack>
          <Table.ScrollContainer minWidth={420}>
            <Table>
              <Table.Tbody>
                {git.map((state) => (
                  <Table.Tr key={state.folder}>
                    <Table.Td style={{ overflowWrap: 'anywhere' }}>{state.folder}</Table.Td>
                    <Table.Td>
                      <Code>{state.commit.slice(0, 8)}</Code> {state.subject}
                    </Table.Td>
                    <Table.Td className="nowrap">{state.diff ? '有未提交的修改' : '沒有未提交的修改'}</Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          </Table.ScrollContainer>
          {Object.keys(diffs).length > 0 && (
            <>
              <Text size="sm" fw={600}>
                當時未提交的修改
              </Text>
              <Diffs diffs={diffs} />
            </>
          )}
          {snapshot.command.length > 0 && (
            <>
              <Text size="sm" fw={600}>
                執行的指令
              </Text>
              <Code block style={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>
                {[
                  ...Object.entries(snapshot.environment).map(([k, v]) => `${k}=${v}`),
                  ...snapshot.command,
                ].join(' ')}
              </Code>
            </>
          )}
          {snapshot.packages.length > 0 && (
          <Accordion variant="contained">
            <Accordion.Item value="packages">
              <Accordion.Control>安裝的套件（{snapshot.packages.length}）</Accordion.Control>
              <Accordion.Panel>
                <Code block>{snapshot.packages.join('\n')}</Code>
              </Accordion.Panel>
            </Accordion.Item>
          </Accordion>
          )}
        </Stack>
      </Section>
    </>
  );
}

function FileText({ runId, name }: { runId: string; name: string }) {
  const query = useSavedFile(runId, name);
  return <Loaded query={query}>{(text) => <Code block className="source">{text}</Code>}</Loaded>;
}
