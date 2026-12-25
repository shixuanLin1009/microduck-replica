import '@mantine/core/styles.css';
import '@mantine/notifications/styles.css';
import 'mantine-datatable/styles.css';
import './app.css';

import { createTheme, MantineProvider, v8CssVariablesResolver } from '@mantine/core';
import { Notifications } from '@mantine/notifications';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { lazy, StrictMode, Suspense } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router';

import { useViewer } from './api/client';
import { Loaded } from './components/common';
import { Layout } from './components/Layout';
import { ComparePage } from './pages/ComparePage';
import { EnvironmentPage } from './pages/EnvironmentPage';
import { HomePage } from './pages/HomePage';
import { JobPage } from './pages/JobPage';
import { LogicPage } from './pages/LogicPage';
import { NewJobPage } from './pages/NewJobPage';
import { RunPage } from './pages/RunPage';
import { RunsPage } from './pages/RunsPage';

// The 3D library is large, so only this page loads it.
const PartsPage = lazy(() => import('./pages/PartsPage'));

const theme = createTheme({
  primaryColor: 'teal',
  // White text on the fill, and the fill as text on white, both stay readable.
  primaryShade: { light: 9, dark: 8 },
  defaultRadius: 'md',
  fontFamily: '"Noto Sans TC", "PingFang TC", "Microsoft JhengHei", system-ui, sans-serif',
  respectReducedMotion: true,
});
const queryClient = new QueryClient({ defaultOptions: { queries: { retry: 1 } } });

/** The address of the former 3D page. The open view is now part of its run. */
function OpenView() {
  return (
    <Loaded query={useViewer()}>
      {(view) => (
        <Navigate to={view ? `/runs/${view.settings.checkpoint.run_id}` : '/runs'} replace />
      )}
    </Loaded>
  );
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    {/* Its light badges and buttons are a thin tint, which is calmer than the default in dark mode. */}
    <MantineProvider theme={theme} defaultColorScheme="auto" cssVariablesResolver={v8CssVariablesResolver}>
      <Notifications position="top-right" />
      <QueryClientProvider client={queryClient}>
        {/* As transitions, page changes would wait for a robot that is walking on the page. */}
        <BrowserRouter useTransitions={false}>
          <Routes>
            <Route index element={<Navigate to="/home" replace />} />
            <Route element={<Layout />}>
              <Route path="home" element={<HomePage />} />
              <Route path="new" element={<NewJobPage />} />
              <Route path="runs" element={<RunsPage />} />
              <Route path="runs/:runId" element={<RunPage />} />
              <Route path="compare" element={<ComparePage />} />
              <Route path="logic" element={<LogicPage />} />
              <Route path="environment" element={<EnvironmentPage />} />
              <Route path="viewer" element={<OpenView />} />
              <Route
                path="parts"
                element={
                  <Suspense>
                    <PartsPage />
                  </Suspense>
                }
              />
              <Route path="jobs/:jobId" element={<JobPage />} />
            </Route>
          </Routes>
        </BrowserRouter>
      </QueryClientProvider>
    </MantineProvider>
  </StrictMode>,
);
