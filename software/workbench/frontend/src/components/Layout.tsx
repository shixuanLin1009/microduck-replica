import { AppShell, Badge, Burger, Button, Group, NavLink, Text } from '@mantine/core';
import { useDisclosure } from '@mantine/hooks';
import { IconApps, IconChartLine, IconCube, IconHome, IconListDetails, IconPlayerPlay, IconPlus } from '@tabler/icons-react';
import { Link, Outlet, useLocation } from 'react-router';

import { isActive, useJobs } from '../api/client';

const PAGES = [
  { to: '/home', label: '總覽', icon: IconHome },
  { to: '/runs', label: '訓練紀錄', icon: IconChartLine },
  { to: '/logic', label: '訓練邏輯', icon: IconListDetails },
  { to: '/viewer', label: '3D 播放', icon: IconPlayerPlay },
  { to: '/parts', label: '列印零件', icon: IconCube },
];

export function Layout() {
  const [opened, { toggle, close }] = useDisclosure();
  const { pathname } = useLocation();
  const { data: jobs, isError } = useJobs();
  const active = jobs?.find(isActive);

  return (
    <AppShell
      header={{ height: 56 }}
      navbar={{ width: 200, breakpoint: 'sm', collapsed: { mobile: !opened } }}
      padding="md"
    >
      <AppShell.Header>
        <Group h="100%" px="md" justify="space-between" wrap="nowrap">
          <Group gap="sm" wrap="nowrap">
            <Burger opened={opened} onClick={toggle} hiddenFrom="sm" size="sm" aria-label="選單" />
            <Text fw={700} className="nowrap">
              🦆 <Text span inherit visibleFrom="xs">MicroDuck </Text>工作台
            </Text>
          </Group>
          <Group gap="sm" wrap="nowrap">
            {isError && <Badge color="red" style={{ flexShrink: 0 }}>後端離線</Badge>}
            {active && (
              <Badge component={Link} to={`/jobs/${active.id}`} style={{ cursor: 'pointer', flexShrink: 0 }}>
                訓練中
              </Badge>
            )}
            <Button
              component={Link}
              to="/new"
              size="xs"
              leftSection={<IconPlus size={16} />}
              style={{ flexShrink: 0 }}
            >
              新增訓練
            </Button>
          </Group>
        </Group>
      </AppShell.Header>
      <AppShell.Navbar p="xs">
        {PAGES.map(({ to, label, icon: Icon }) => (
          <NavLink
            key={to}
            component={Link}
            to={to}
            label={label}
            leftSection={<Icon size={18} />}
            active={pathname.startsWith(to)}
            onClick={close}
          />
        ))}
        <NavLink
          component={Link}
          to="/"
          label="切換專案"
          leftSection={<IconApps size={18} />}
          mt="auto"
        />
      </AppShell.Navbar>
      <AppShell.Main>
        <Outlet />
      </AppShell.Main>
    </AppShell>
  );
}
