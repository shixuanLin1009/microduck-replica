import { Badge, createTheme, type CSSVariablesResolver, v8CssVariablesResolver } from '@mantine/core';

/** The colours and sizes of the workbench. DESIGN.md says what each is for. */
export const theme = createTheme({
  colors: {
    // 9 is the accent and 8 a darker form of it, where primaryShade looks for them. It is for
    // what can be pressed or is chosen, never for data.
    indigo: [
      '#eef0fc', '#dfe2f9', '#c2c7f3', '#a3aaee', '#828fff',
      '#6f7be0', '#4f5abf', '#444ea8', '#5763c9', '#5e6ad2',
    ],
    // 1 to 3 are surfaces and lines, 6 is secondary text.
    gray: [
      '#f7f8f8', '#f1f2f4', '#e8e9ec', '#dfe1e5', '#cfd2d7',
      '#7d828b', '#62666d', '#4a4d54', '#2e3036', '#16171a',
    ],
    // 8 is the page, 7 a card on it, 6 what lies on a card, 4 the lines.
    dark: [
      '#f7f8f8', '#d0d6e0', '#8a8f98', '#7a7f88', '#2b2d33',
      '#24262b', '#1a1b1e', '#111214', '#08090a', '#010102',
    ],
  },
  primaryColor: 'indigo',
  // For every colour: red and green text on white stays readable.
  primaryShade: { light: 9, dark: 8 },
  black: '#16171a',
  defaultRadius: 'md',
  fontFamily:
    '"Inter Variable", "Noto Sans TC", "PingFang TC", "Microsoft JhengHei", system-ui, sans-serif',
  fontFamilyMonospace: '"JetBrains Mono Variable", ui-monospace, "DejaVu Sans Mono", monospace',
  headings: {
    fontWeight: '600',
    sizes: { h3: { fontSize: '1.25rem', lineHeight: '1.4' } },
  },
  respectReducedMotion: true,
  components: {
    Badge: Badge.extend({
      defaultProps: { tt: 'none', fw: 500 },
      styles: { root: { letterSpacing: 0 } },
    }),
  },
});

/**
 * Light badges and buttons are a thin tint, which is calmer than the default in dark mode.
 * Links are a shade darker than buttons, to be readable on the grey page.
 */
export const variables: CSSVariablesResolver = (theme) => {
  const all = v8CssVariablesResolver(theme);
  return { ...all, light: { ...all.light, '--mantine-color-anchor': theme.colors.indigo![6]! } };
};
