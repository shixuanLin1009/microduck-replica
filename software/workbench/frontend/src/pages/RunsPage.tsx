import { Button, Group, List, Menu, Modal, SegmentedControl, Stack, Text, TextInput, Title } from '@mantine/core';
import { IconColumns3, IconEye, IconEyeOff, IconSearch, IconTrash } from '@tabler/icons-react';
import { useState } from 'react';
import { Link } from 'react-router';

import { type Run, useDeleteRuns, useHideRuns, useRuns } from '../api/client';
import { Loaded, showError } from '../components/common';
import { MAX_SERIES } from '../components/MetricChart';
import { type RunColumns, RunTable, useRunColumns } from '../components/RunTable';
import { runWords } from '../lib/runs';

export function RunsPage() {
  const runs = useRuns();
  const shown = useRunColumns();
  return (
    <Stack>
      <Title order={3}>訓練紀錄</Title>
      <Loaded query={runs}>{(all) => <Runs all={all} shown={shown} />}</Loaded>
    </Stack>
  );
}

function Runs({ all, shown }: { all: Run[]; shown: RunColumns }) {
  const [filter, setFilter] = useState('');
  const [hidden, setHidden] = useState(false);
  const [ticked, setTicked] = useState<string[]>([]);
  const [deleting, setDeleting] = useState<Run[]>([]);
  const hide = useHideRuns();

  const words = filter.trim().toLowerCase();
  const listed = all.filter((run) => run.hidden === hidden && runWords(run).includes(words));
  // Only what can be seen is acted on.
  const chosen = listed.filter((run) => ticked.includes(run.id));
  const ids = chosen.map((run) => run.id);
  const count = all.filter((run) => run.hidden).length;
  const comparable = ids.length >= 2 && ids.length <= MAX_SERIES;

  return (
    <>
      <Group>
        <TextInput
          aria-label="篩選"
          placeholder="用名稱、任務、環境或標籤篩選"
          leftSection={<IconSearch size={16} />}
          value={filter}
          onChange={(event) => setFilter(event.currentTarget.value)}
          style={{ flex: 1, minWidth: 220, maxWidth: 360 }}
        />
        {(count > 0 || hidden) && (
          <SegmentedControl
            aria-label="顯示哪些"
            data={[
              { value: 'shown', label: `顯示中（${all.length - count}）` },
              { value: 'hidden', label: `已隱藏（${count}）` },
            ]}
            value={hidden ? 'hidden' : 'shown'}
            onChange={(value) => {
              setHidden(value === 'hidden');
              setTicked([]);
            }}
          />
        )}
        <Columns shown={shown} />
      </Group>
      {/* Always as high, so that the table stays in place when a run is ticked. */}
      <Group gap="xs" mih={36}>
        {ids.length === 0 ? (
          <Text size="sm" c="dimmed">
            勾選後可以比較、{hidden ? '恢復' : '隱藏'}或刪除。
          </Text>
        ) : (
          <>
            <Text size="sm" c="dimmed">
              已勾選 {ids.length} 筆
            </Text>
            {comparable ? (
              <Button
                component={Link}
                to={`/compare?${new URLSearchParams(ids.map((id) => ['run', id]))}`}
                size="xs"
              >
                比較 {ids.length} 筆
              </Button>
            ) : (
              <Button size="xs" disabled title={`勾選 2 到 ${MAX_SERIES} 筆可以比較曲線`}>
                比較
              </Button>
            )}
            <Button
              size="xs"
              variant="default"
              loading={hide.isPending}
              leftSection={hidden ? <IconEye size={16} /> : <IconEyeOff size={16} />}
              onClick={() =>
                hide.mutate({ ids, hidden: !hidden }, { onError: showError('隱藏'), onSettled: () => setTicked([]) })
              }
            >
              {hidden ? '恢復顯示' : '隱藏'}
            </Button>
            <Button
              size="xs"
              variant="light"
              color="red"
              leftSection={<IconTrash size={16} />}
              onClick={() => setDeleting(chosen)}
            >
              刪除
            </Button>
          </>
        )}
      </Group>
      <RunTable
        runs={listed}
        shown={shown}
        selected={ids}
        onSelect={setTicked}
        empty={words ? `沒有符合「${filter}」的訓練。` : hidden ? '沒有隱藏的訓練。' : undefined}
      />
      <DeleteDialog
        runs={deleting}
        onClose={() => setDeleting([])}
        onDone={() => {
          setDeleting([]);
          setTicked([]);
        }}
      />
    </>
  );
}

function Columns({ shown }: { shown: RunColumns }) {
  return (
    <Menu position="bottom-end">
      <Menu.Target>
        <Button variant="default" leftSection={<IconColumns3 size={16} />}>
          欄位
        </Button>
      </Menu.Target>
      <Menu.Dropdown>
        {shown.choices.map(({ accessor, title, on }) => (
          <Menu.CheckboxItem key={accessor} checked={on} onChange={() => shown.toggle(accessor)}>
            {title}
          </Menu.CheckboxItem>
        ))}
      </Menu.Dropdown>
    </Menu>
  );
}

function DeleteDialog(props: { runs: Run[]; onClose: () => void; onDone: () => void }) {
  const { runs } = props;
  const remove = useDeleteRuns();
  const confirm = () =>
    remove.mutate(
      runs.map((run) => run.id),
      { onError: showError('有訓練沒有刪除'), onSettled: props.onDone },
    );
  return (
    <Modal opened={runs.length > 0} onClose={props.onClose} title={`刪除 ${runs.length} 筆訓練？`}>
      <Stack>
        <List size="sm" mah={240} style={{ overflowY: 'auto' }}>
          {runs.map((run) => (
            <List.Item key={run.id} style={{ overflowWrap: 'anywhere' }}>
              {run.name}（{run.iteration?.toLocaleString('en-US') ?? '–'} 輪）
            </List.Item>
          ))}
        </List>
        <Text size="sm">
          檢查點、曲線和設定會移到訓練電腦的垃圾桶。後悔時，可以在那台電腦的垃圾桶裡還原；清空垃圾桶才會真的刪除並空出硬碟空間。
        </Text>
        <Text size="sm" c="dimmed">
          只是不想看到的話，用「隱藏」就好，隨時可以在網頁上恢復。
        </Text>
        <Group justify="flex-end">
          <Button variant="default" onClick={props.onClose}>
            返回
          </Button>
          <Button color="red" onClick={confirm} loading={remove.isPending}>
            移到垃圾桶
          </Button>
        </Group>
      </Stack>
    </Modal>
  );
}
