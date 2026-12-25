import { Accordion, Alert, Badge, Code, List, Stack, Table, Text, TextInput, Title } from '@mantine/core';
import { IconSearch } from '@tabler/icons-react';
import { useState } from 'react';

import { type EngineId, useCurrentEnvironment, useRunEnvironment } from '../api/client';
import { CodePlace } from '../components/CodePlace';
import { Loaded, ReadingCode, Section } from '../components/common';
import { MotorView } from '../components/MotorView';
import { SourcePicker } from '../components/SourcePicker';
import {
  describe,
  DRAWN,
  type Environment,
  eventValue,
  type GroupId,
  GROUPS,
  type Setting,
  settingValue,
} from '../lib/environment';
import { formatNumber } from '../lib/metrics';
import { formatValue } from '../lib/terms';

/** Everything that describes the simulated world, and where each number is changed. */
export function EnvironmentPage() {
  return (
    <Stack>
      <Title order={3}>模擬環境</Title>
      <Text size="sm" c="dimmed">
        模擬世界的所有參數：馬達、電壓、摩擦、重量、感測器誤差、地形和物理引擎。獎勵和 PPO 在「訓練邏輯」頁。
      </Text>
      <SourcePicker>
        {(source) =>
          source.kind === 'run' ? (
            <OfRun key={source.runId} runId={source.runId} />
          ) : (
            <OfCode key={`${source.engine} ${source.task}`} engine={source.engine} task={source.task} />
          )
        }
      </SourcePicker>
    </Stack>
  );
}

function OfRun({ runId }: { runId: string }) {
  return <Loaded query={useRunEnvironment(runId)}>{(found) => <EnvironmentView environment={found} />}</Loaded>;
}

function OfCode({ engine, task }: { engine: EngineId; task: string }) {
  const query = useCurrentEnvironment(engine, task);
  if (query.isLoading) return <ReadingCode />;
  return <Loaded query={query}>{(found) => <EnvironmentView environment={found} />}</Loaded>;
}

function EnvironmentView({ environment }: { environment: Environment }) {
  const [search, setSearch] = useState('');
  const [opened, setOpened] = useState<string[]>(['motor', 'supply']);
  const words = search.trim().toLowerCase();
  const matches = (...texts: (string | undefined)[]) => texts.some((text) => text?.toLowerCase().includes(words));
  const groups = environment.groups
    .map(({ id, settings }) => {
      const whole = matches(GROUPS[id][0]);
      return {
        id,
        settings: settings.filter((setting) => {
          const { title, english, code, plain } = describe(setting);
          return whole || matches(title, english, code, plain, setting.path);
        }),
      };
    })
    .filter((group) => group.settings.length > 0);
  const other = Object.entries(environment.other).filter(([name]) => matches(name));
  const shown = [...groups.map((group) => group.id as string), ...(other.length > 0 ? ['other'] : [])];

  return (
    <>
      <Notes environment={environment} />
      {environment.motor && (
        <Section title="馬達能力">
          <MotorView environment={environment} />
        </Section>
      )}
      <TextInput
        aria-label="搜尋參數"
        placeholder="搜尋參數，例如：摩擦、電壓、kp"
        leftSection={<IconSearch size={16} />}
        value={search}
        onChange={(event) => setSearch(event.currentTarget.value)}
        maw={560}
      />
      {shown.length === 0 && <Text size="sm">沒有符合「{search}」的參數。</Text>}
      <Accordion
        variant="contained"
        multiple
        // A search opens everything it found.
        value={words ? shown : opened}
        onChange={(value) => !words && setOpened(value)}
      >
        {groups.map(({ id, settings }) => (
          <SettingsOf key={id} id={id} settings={settings} environment={environment} />
        ))}
        {other.length > 0 && (
          <Accordion.Item value="other">
            <Accordion.Control>其他底層設定（{other.length}）</Accordion.Control>
            <Accordion.Panel>
              <Text size="sm" c="dimmed" mb="sm">
                設定檔裡其餘的項目，用原本的名稱列出，通常不需要改。
              </Text>
              <Table>
                <Table.Tbody>
                  {other.map(([name, value]) => (
                    <Table.Tr key={name}>
                      <Table.Td c="dimmed" style={{ overflowWrap: 'anywhere' }}>
                        {name}
                      </Table.Td>
                      <Table.Td style={{ overflowWrap: 'anywhere' }}>{formatValue(value)}</Table.Td>
                    </Table.Tr>
                  ))}
                </Table.Tbody>
              </Table>
            </Accordion.Panel>
          </Accordion.Item>
        )}
      </Accordion>
      <Missing environment={environment} />
    </>
  );
}

function Notes({ environment }: { environment: Environment }) {
  const { run_id, code, task, task_guessed } = environment;
  return (
    <>
      <Text size="sm">
        要改數值，請到每一項右邊的檔案和行數。改完後從下一次訓練開始生效，不影響正在跑的訓練。
      </Text>
      {run_id && code === 'current' && (
        <Alert color="yellow" title="這筆訓練沒有保存當時的程式碼">
          數值是這筆訓練當時的設定，修改位置則來自電腦上目前的程式碼。數值已經改過的項目不會顯示位置。
        </Alert>
      )}
      {run_id && !task && (
        <Alert color="yellow">這筆訓練沒有記錄是哪個任務，所以只能列出數值，找不到大部分的修改位置。</Alert>
      )}
      {task_guessed && (
        <Alert color="yellow">
          這筆訓練沒有記錄是哪個任務。修改位置是依 {task} 找的，這是從資料夾名稱和地形推測的。
        </Alert>
      )}
    </>
  );
}

function SettingsOf(props: { id: GroupId; settings: Setting[]; environment: Environment }) {
  const { id, settings, environment } = props;
  const [title, note] = GROUPS[id];
  return (
    <Accordion.Item value={id}>
      <Accordion.Control>
        {title}（{settings.length}）
      </Accordion.Control>
      <Accordion.Panel>
        <Text size="sm" c="dimmed" mb="xs">
          {note}
        </Text>
        {settings.map((setting) => (
          <Row key={`${setting.id} ${setting.path}`} setting={setting} environment={environment} />
        ))}
      </Accordion.Panel>
    </Accordion.Item>
  );
}

function Row({ setting, environment }: { setting: Setting; environment: Environment }) {
  const { title, english, code, plain } = describe(setting);
  const { place, mode, stages } = setting;
  return (
    <div className="setting-row">
      <div>
        <Text size="sm" fw={600}>
          {title}
        </Text>
        <Text size="xs" c="dimmed" style={{ overflowWrap: 'anywhere' }}>
          {english && `${english} · `}
          <span style={{ fontFamily: 'var(--mantine-font-family-monospace)' }}>{code}</span>
        </Text>
        {plain && (
          <Text size="sm" c="dimmed">
            {plain}
          </Text>
        )}
      </div>
      <div>
        <Text size="sm" className="tabular" style={{ overflowWrap: 'anywhere' }}>
          {settingValue(setting, environment)}
        </Text>
        {mode && (
          <Badge size="sm" variant="light" tt="none">
            {DRAWN[mode] ?? mode}
          </Badge>
        )}
        {stages
          .filter((stage) => stage.iteration > 0)
          .map((stage) => (
            <Text key={stage.iteration} size="xs" c="dimmed">
              第 {formatNumber(stage.iteration)} 輪起 {eventValue(setting, stage.value)}
            </Text>
          ))}
      </div>
      <div>
        {place ? (
          <CodePlace place={place} />
        ) : (
          <Text size="xs" c="dimmed">
            程式碼裡沒有找到設定的位置，通常是框架的預設值
          </Text>
        )}
      </div>
    </div>
  );
}

/** What a reader could expect in the list, but the simulation does not have. */
function Missing({ environment }: { environment: Environment }) {
  return (
    <Section title="這些不在模擬裡">
      <List size="sm" spacing={4}>
        <List.Item>
          <b>減速比 1:320：</b>沒有單獨的參數，效果已經算在馬達的扭矩、摩擦和慣量裡，不要再乘一次。
        </List.Item>
        {!environment.backlash && (
          <List.Item>
            <b>齒輪背隙：</b>
            這個任務沒有模擬。{environment.engine === 'isaaclab' && (
              <>
                訓練時加上 <Code>presets=backlash</Code> 就會有 ±1°。
              </>
            )}
          </List.Item>
        )}
        <List.Item>
          <b>電池慢慢沒電：</b>每隻機器人的電池電壓固定，只有出力時會暫時下降。
        </List.Item>
        <List.Item>
          <b>舵機發熱與過載保護：</b>模擬中的舵機不會變熱，也不會自己斷電。
        </List.Item>
      </List>
    </Section>
  );
}
