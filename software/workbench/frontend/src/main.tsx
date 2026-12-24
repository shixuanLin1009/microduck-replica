import '@mantine/core/styles.css';
import '@mantine/notifications/styles.css';
import './app.css';

import { createTheme, MantineProvider } from '@mantine/core';
import { Notifications } from '@mantine/notifications';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { lazy, StrictMode, Suspense } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter, Route, Routes } from 'react-router';

import { Layout } from './components/Layout';
import { ComparePage } from './pages/ComparePage';
import { HomePage } from './pages/HomePage';
import { JobPage } from './pages/JobPage';
import { LogicPage } from './pages/LogicPage';
import { NewJobPage } from './pages/NewJobPage';
import { ProjectsPage } from './pages/ProjectsPage';
import { RunPage } from './pages/RunPage';
import { RunsPage } from './pages/RunsPage';
import { ViewerPage } from './pages/ViewerPage';

// The 3D library is large, so only this page loads it.
const PartsPage = lazy(() => import('./pages/PartsPage'));

const theme = createTheme({
  primaryColor: 'blue',
  defaultRadius: 'md',
  fontFamily: 'system-ui, "Noto Sans TC", "PingFang TC", "Microsoft JhengHei", sans-serif',
});
const queryClient = new QueryClient({ defaultOptions: { queries: { retry: 1 } } });

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <MantineProvider theme={theme} defaultColorScheme="auto">
      <Notifications position="top-right" />
      <QueryClientProvider client={queryClient}>
        <BrowserRouter>
          <Routes>
            <Route index element={<ProjectsPage />} />
            <Route element={<Layout />}>
              <Route path="home" element={<HomePage />} />
              <Route path="new" element={<NewJobPage />} />
              <Route path="runs" element={<RunsPage />} />
              <Route path="runs/:runId" element={<RunPage />} />
              <Route path="compare" element={<ComparePage />} />
              <Route path="logic" element={<LogicPage />} />
              <Route path="viewer" element={<ViewerPage />} />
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
