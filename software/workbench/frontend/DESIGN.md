# Design of the workbench

Read this before changing how a page looks. The values are in `src/theme.ts` (Mantine theme) and at the top of `src/app.css`.

The direction comes from the [Linear entry of getdesign.md](https://getdesign.md/linear.app/design-md), an unofficial analysis of Linear's public pages: a neutral surface ladder, thin lines instead of shadows, and one accent used sparingly. That entry covers a dark marketing site, so the light mode, the data colours and the sizes here are our own. No logo, font or picture of Linear is used.

## Colour

Each colour has one job.

| Colour | Light / dark | Only for |
| --- | --- | --- |
| Accent, indigo | `#5e6ad2` / `#5763c9`; links `#4f5abf` / `#828fff` | The main button, links, focus, a switch that is on, progress of a training, what is chosen on the robot |
| `--reward` | `#087f5b` / `#38d9a9` | Rewards and good test results |
| `--penalty` | `#c2410c` / `#f0915a` | Penalties and bad test results |
| Red | Mantine `red` | Errors, and buttons that stop or delete |
| Series colours | `SERIES_COLORS` in `MetricChart.tsx` | Lines in a chart; checked for colour-blind readers |

- One filled button per page. The others are `variant="default"`.
- The menu, tabs of the run page and hover use grey (`--selected`), not the accent.
- Meters of the computer are grey. A high GPU load is normal during training, so it is not a warning.
- A state or a kind of software is a coloured dot with plain text (`className="status"`, shade 5 of a colour, which shows in both modes), not a coloured pill.
- Names in lists are in the text colour, so that a table is not a column of coloured links.

## Surfaces

Page, then card, then what lies on a card. Each step is a little lighter in dark mode; a 1 px line separates them. No shadows, except for menus and dialogs.

| | Light | Dark |
| --- | --- | --- |
| Page, header and menu (`--canvas`) | `#f7f8f8` | `#08090a` |
| Card | `#ffffff` | `#111214` |
| Input, menu, hover | `#ffffff`, `#f1f2f4` | `#1a1b1e` |
| Logs and code (`--inset`) | `#f7f8f8` | `#08090a` |

## Text

- Inter for Latin letters and digits, and the system's Traditional Chinese font. JetBrains Mono for logs, code and paths. Both come with the page, nothing is loaded from elsewhere.
- Page title 20 px, section title 14 px, both weight 600. Body 14 px. Names above numbers and table headings 12 px in secondary grey.
- No weight above 600, no letter spacing: both look bad on Chinese.
- Numbers that change or stand in a column use `tabular`.
- Secondary text stays at a contrast of at least 4.5:1.

## Order

What changes and can be acted on comes first: the home page starts with the training, then the computer, then earlier runs.
