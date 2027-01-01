// Clicks through the whole app in a real browser, with a stand-in for the training engines.
//   npm run build && npm run e2e
// Set CHROMIUM to a browser binary, and SHOTS to a folder to keep screenshots.
import { execFileSync, spawn } from 'node:child_process';
import assert from 'node:assert/strict';
import { appendFileSync, copyFileSync, cpSync, mkdirSync, mkdtempSync, readdirSync, rmSync, statSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

import { chromium } from 'playwright-core';

const PORT = Number(process.env.PORT ?? 8297);
const MENU = PORT + 1;
const URL = `http://127.0.0.1:${PORT}`;
const backend = resolve(import.meta.dirname, '../../backend');
const work = mkdtempSync(join(tmpdir(), 'workbench-e2e-'));
const isaac = process.env.ISAAC_ROOT ?? join(work, 'isaaclab');
mkdirSync(isaac, { recursive: true });
mkdirSync(join(work, 'mjlab'));
const python = join(backend, '.venv/bin/python');
const fake = join(backend, 'tests/fake_train.py');
const fakePlay = join(backend, 'tests/fake_play.py');
execFileSync(python, [join(backend, 'tests/fake_project.py'), isaac, join(work, 'project'), join(work, 'mjlab')]);
// A skill that nothing in the workbench knows. Its package registers and describes it.
const tasks = join(work, 'project/src/microduck_hd1910_isaaclab');
appendFileSync(
  join(tasks, 'tasks.py'),
  '\ngym.register(id="Replica-Hop-Flat-MicroDuck-HD1910FT", kwargs={"env_cfg_entry_point": f"{_CFG}:DuckEnvCfg"})\n',
);
writeFileSync(join(tasks, 'skill_tests.py'), 'SKILLS = {"Hop": {"title": "三級跳"}}\n');
const engine = (id, root) =>
  `[engines.${id}]\nroot = ${JSON.stringify(root)}\ncommand = ${JSON.stringify([python, fake, id])}\n` +
  `play_command = ${JSON.stringify([python, fakePlay])}\n`;
const cad = join(work, 'cad');
mkdirSync(cad);
const corners = ['0 0 0', '40 0 0', '0 40 0', '0 0 40'];
const facets = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]].map(
  (f) => `facet normal 0 0 0\nouter loop\n${f.map((i) => `vertex ${corners[i]}\n`).join('')}endloop\nendfacet`,
);
writeFileSync(join(cad, 'wedge.stl'), `solid wedge\n${facets.join('\n')}\nendsolid wedge\n`);
const config = join(work, 'workbench.toml');
writeFileSync(
  config,
  `[server]\nport = ${PORT}\nlauncher = "process"\nmenu_port = ${MENU}\nstate_dir = ${JSON.stringify(join(work, 'state'))}\n` +
    engine('isaaclab', isaac) +
    engine('mjlab', join(work, 'mjlab')) +
    `[models]\nfolders = [${JSON.stringify(cad)}]\n`,
);

const server = spawn(python, ['-m', 'workbench.main', '--config', config], {
  stdio: 'inherit',
  // Its trash, so that deleting a run does not fill the one of whoever runs this.
  env: { ...process.env, XDG_DATA_HOME: join(work, 'share') },
});
// The menu of all services. Nothing uses the port of the second one, so it counts as not running.
const services = join(work, 'services.toml');
writeFileSync(
  services,
  `[[services]]\nname = "MicroDuck"\nport = ${PORT}\n[[services]]\nname = "EBiM 機械手臂"\nport = ${PORT + 2}\n`,
);
const portal = resolve(import.meta.dirname, '../../../portal/portal.py');
const menu = spawn(python, ['-I', portal, '--port', String(MENU), '--services', services], { stdio: 'inherit' });
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM,
  // Without a UTF-8 locale, Chromium replaces Chinese file names of downloads.
  env: { ...process.env, LC_ALL: 'C.UTF-8' },
  // The parts page needs WebGL, also on a machine without a GPU.
  args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
});
const problems = [];
let refusing = false; // the browser logs an answer that refuses as an error
let page;
try {
  for (let i = 0; ; i++) {
    if (await fetch(`${URL}/api/engines`).then((r) => r.ok, () => false)) break;
    assert(i < 100, 'the backend did not start');
    await new Promise((done) => setTimeout(done, 100));
  }
  page = await browser.newPage({
    viewport: { width: 1280, height: 900 },
    // WebGL without a GPU is slow, so only pictures that are kept get the full resolution.
    deviceScaleFactor: process.env.SHOTS ? 2 : 1,
    locale: 'zh-TW',
  });
  page.setDefaultTimeout(15_000);
  page.on('pageerror', (error) => problems.push(error.message));
  page.on('console', (message) => message.type() === 'error' && !refusing && problems.push(message.text()));
  const shot = async (name) => {
    if (!process.env.SHOTS) return;
    await page.waitForTimeout(600);
    await page.screenshot({ path: join(process.env.SHOTS, `${name}.png`) });
  };

  const tab = (name) => page.locator('.run-rail').getByRole('button', { name });

  // A smoke test fills the reward table for the next form.
  await page.goto(`${URL}/new`);
  await page.getByLabel('名稱').fill('baseline');
  await page.getByRole('button', { name: /先試跑/ }).click();
  await page.getByText('完成', { exact: true }).waitFor();
  await page.getByText('Learning iteration 4/5').waitFor();

  // A slow run with one edited weight.
  await page.goto(`${URL}/new`);
  await page.getByLabel('名稱').fill('slow airtime');
  await page.getByLabel('訓練輪數').fill('400');
  await page.getByRole('button', { name: '獎勵權重' }).click();
  await page.getByLabel('air_time 權重').fill('1.5');
  assert(await page.getByLabel('action_rate_l2 權重').isDisabled());
  await shot('new');
  await page.getByRole('button', { name: '開始訓練' }).click();
  await page.waitForURL(/\/jobs\/2$/);
  const [job] = await fetch(`${URL}/api/jobs`).then((r) => r.json());
  assert.deepEqual(job.settings.reward_weights, { air_time: 1.5 });
  assert.match(job.settings.experiment, /^\d{4}-\d\d-\d\d_velocity$/);

  // A skill can be chosen by the name that its package gives it.
  await page.goto(`${URL}/new`);
  await page.getByRole('combobox', { name: '任務' }).click();
  await shot('new-tasks');
  await page.getByRole('option', { name: '三級跳（Replica-Hop-Flat-MicroDuck-HD1910FT）' }).click();
  await page.getByText('讓 256 隻機器人各做一次這個動作').waitFor();
  await page.getByRole('button', { name: '更多設定' }).click();
  assert.equal(await page.getByLabel('左右對稱訓練').count(), 0);
  await shot('new-skill');
  // The name follows the skill until somebody changes it, and a name that no folder can have is refused.
  assert.match(await page.getByRole('combobox', { name: '實驗' }).inputValue(), /_hop$/);
  await page.getByRole('combobox', { name: '實驗' }).fill('腳踝');
  await page.getByLabel('名稱').fill('refused');
  await page.getByRole('button', { name: '開始訓練' }).click();
  await page.getByText('只能用英文、數字和').waitFor();

  // A second one waits its turn.
  await page.goto(`${URL}/new?job=2`);
  await page.getByText('放進已有的實驗').waitFor();
  await page.getByLabel('名稱').fill('slow next');
  await page.getByRole('button', { name: '開始訓練' }).click();
  await page.waitForURL(/\/jobs\/3$/);
  await page.getByText('前面的訓練結束後就會開始').waitFor();

  await page.goto(URL);
  await page.getByRole('link', { name: '切換服務' }).click();
  await page.getByText('還沒啟動').waitFor();
  await shot('menu');
  await page.getByRole('link', { name: /MicroDuck/ }).click();
  await page.getByText('排隊中（1）').waitFor();
  await page.getByText(/第 \d+ 輪 \/ 400/).waitFor();
  await page.waitForTimeout(4000);
  await shot('home');
  await page.getByRole('link', { name: 'slow airtime' }).first().click();
  await page.getByText('Learning iteration 10/400').waitFor();
  await shot('job');

  // The page of its run shows the robot walking along with the training, and the robot obeys.
  await page.getByRole('link', { name: '看動作與曲線' }).click();
  await page.frameLocator('iframe').getByText('--follow').waitFor();
  await page.getByText('（自動示範）').waitFor();
  await page.getByRole('button', { name: '前進' }).click();
  await page.getByText('指令：前 0.30').waitFor();
  await page.keyboard.down('KeyQ');
  await page.getByText('指令：前 0.00、左 0.00 m/s、左轉 0.75').waitFor();
  await page.keyboard.up('KeyQ');
  await page.getByText('指令：前 0.00、左 0.00 m/s、左轉 0.00').waitFor();
  // The keys also work after a click in the picture.
  await page.frameLocator('iframe').locator('body').click();
  await page.keyboard.down('KeyS');
  await page.getByText('指令：前 -0.30').waitFor();
  await page.keyboard.up('KeyS');
  await page.getByText('指令：前 0.00、左 0.00 m/s、左轉 0.00').waitFor();
  await page.getByRole('button', { name: '從左面推' }).click();
  await page.getByRole('button', { name: '從前面丟' }).click();
  await page.getByText('跌倒 2 次').waitFor();
  await page.getByRole('img', { name: '平均總獎勵 曲線' }).waitFor();
  await shot('training');
  // Opened again after it was closed, it still moves on to newer checkpoints.
  // Closing can take seconds, and somebody may press the button meanwhile.
  await page.route('**/api/viewer/close', async (route) => {
    await new Promise((done) => setTimeout(done, 1500));
    await route.continue();
  });
  await page.getByRole('button', { name: '結束操控' }).click();
  await page.locator('iframe').waitFor({ state: 'detached' });
  await page.getByRole('button', { name: '即時操控' }).click();
  await page.frameLocator('iframe').getByText('--follow').waitFor();
  await page.unroute('**/api/viewer/close');
  await page.goBack();
  await page.getByRole('button', { name: '停止' }).click();
  await page.getByRole('button', { name: '停止訓練' }).click();
  await page.getByText('已停止').waitFor();

  // The stopped training was tested by itself.
  await page.goto(`${URL}/runs`);
  await page.getByRole('link', { name: /slow_airtime/ }).click();
  await page.getByRole('button', { name: '暫停' }).waitFor();
  await tab('評估').click();
  await page.getByText('被推後沒有跌倒').waitFor();
  // A test plays its recording.
  await page.getByRole('button', { name: /^從左邊推 3 N/ }).click();
  await page.getByText(/3\.9 秒，跌倒/).waitFor();
  assert.match(page.url(), /test=push_left_3/);
  await page.getByRole('slider', { name: '播放位置' }).fill('60');
  await page.getByText('2.4 / 3.9 秒，跌倒').waitFor();
  await page.getByRole('button', { name: '播放', exact: true }).click();
  await shot('score');
  // The recording as a video file. A cancelled one is not saved.
  const downloads = [];
  page.on('download', (download) => downloads.push(download));
  await page.getByRole('button', { name: '下載影片' }).click();
  await page.getByRole('button', { name: '取消錄影' }).click();
  await page.getByRole('button', { name: '下載影片' }).click();
  await page.getByRole('button', { name: '取消錄影' }).waitFor();
  await shot('filming');
  await page.getByRole('button', { name: '下載影片' }).waitFor({ timeout: 60_000 });
  await page.waitForTimeout(500);
  assert.equal(downloads.length, 1);
  const film = downloads[0];
  assert.match(film.suggestedFilename(), /^slow_airtime_wb2_第\d+輪_從左邊推.*\.(mp4|webm)$/);
  assert(statSync(await film.path()).size > 20_000, 'the video is empty');
  if (process.env.SHOTS) copyFileSync(await film.path(), join(process.env.SHOTS, film.suggestedFilename()));

  // The framework is beside the name, also where another run is chosen.
  await page.locator('.header-slot').getByText('Isaac Lab', { exact: true }).waitFor();
  await page.getByRole('combobox', { name: '訓練紀錄' }).click();
  await page.getByRole('option').getByText('Isaac Lab', { exact: true }).first().waitFor();
  await shot('choose-run');
  await page.keyboard.press('Escape');

  // The list of runs tells the task, and more in columns that are off at first.
  const back = page.url();
  await page.goto(`${URL}/runs`);
  await page.getByText('走路・平地', { exact: true }).first().waitFor();
  assert.equal(await page.getByRole('columnheader', { name: '物理引擎' }).count(), 0);
  await shot('run-list');
  await page.getByLabel('篩選').fill('崎嶇');
  await page.getByText('沒有符合「崎嶇」的訓練。').waitFor();
  await page.getByLabel('篩選').fill('');

  // Sorted by name, one more column, one run hidden and shown again.
  const names = () => page.locator('.run-table tbody a[href^="/runs/"]').allTextContents();
  await page.getByRole('columnheader', { name: '名稱' }).click();
  assert.deepEqual(await names(), ['baseline_smoke_wb1', 'slow_airtime_wb2', 'slow_next_wb3']);
  await page.getByRole('columnheader', { name: '名稱' }).click();
  assert.equal((await names())[0], 'slow_next_wb3');
  await page.getByRole('button', { name: '欄位' }).click();
  await page.getByRole('menuitemcheckbox', { name: '物理引擎' }).click();
  await page.keyboard.press('Escape');
  await page.reload();
  await page.getByRole('columnheader', { name: '物理引擎' }).waitFor();
  await page.getByText('MuJoCo Warp', { exact: true }).first().waitFor();
  assert.equal((await names())[0], 'slow_next_wb3');
  await page.getByRole('checkbox', { name: '選取 baseline_smoke_wb1' }).check();
  await page.getByRole('button', { name: '隱藏', exact: true }).click();
  await page.getByText('已隱藏（1）').click();
  await page.getByRole('checkbox', { name: '選取 baseline_smoke_wb1' }).check();
  await page.getByRole('button', { name: '恢復顯示' }).click();
  await page.getByText('顯示中（3）').click();

  await page.goto(back);

  // Click a part of the training logic: its explanation, and the same mark on the robot.
  await tab('訓練邏輯').click();
  await page.locator('.run-term', { hasText: '線速度追蹤' }).click();
  await page.getByText('這段動作的獎勵變化').waitFor();
  await page.getByText('藍是指令，橘是實際').waitFor();
  await shot('logic-robot');
  await page.keyboard.press('Escape');
  await page.getByText('當下總獎勵').waitFor();
  await page.mouse.move(900, 700);
  await page.locator('.run-term', { hasText: '線速度追蹤' }).hover();
  await page.getByRole('tooltip').getByText('跟上前後左右速度').waitFor();
  await page.getByRole('tooltip').getByText('Linear velocity tracking · track_lin_vel').waitFor();
  await shot('plain');
  // Only the row under the mouse has a label and a line, and the label is beside the row.
  await page.waitForTimeout(500);
  assert.equal(await page.locator('.run-label:visible').count(), 1);
  assert.equal(await page.locator('.run-pins line:visible').count(), 1);
  const middle = async (selector) => {
    const box = await page.locator(selector, { hasText: '線速度追蹤' }).boundingBox();
    return box.y + box.height / 2;
  };
  assert(Math.abs((await middle('.run-term')) - (await middle('.run-label'))) < 1.5, 'the label is not beside its row');
  // A dot that moves on while the mouse keeps still stays chosen, until the mouse leaves it.
  const marks = page.locator('.run-term[data-marked="true"]');
  await page.mouse.move(900, 700);
  const dot = await page.locator('.run-pins circle[data-term="track_lin_vel"]').boundingBox();
  await page.mouse.move(dot.x + dot.width / 2, dot.y + dot.height / 2);
  await marks.waitFor();
  await page.waitForTimeout(1500);
  assert.equal(await marks.count(), 1);
  await page.mouse.move(700, 750);
  await marks.waitFor({ state: 'detached' });
  await page.getByText('Observation', { exact: true }).click();
  // A term about joints numbers them, the same in the list and on the robot.
  await page.locator('.run-term', { hasText: '關節位置' }).click();
  assert.equal(await page.locator('.run-joints button').count(), 14);
  const numbers = (selector) => page.locator(`${selector} b`).allTextContents();
  assert.deepEqual(await numbers('.run-joint'), await numbers('.run-joints'));
  await page.locator('.run-joint', { hasText: '左膝' }).hover();
  await page.locator('.run-joints button[data-mode="on"] span', { hasText: '左膝' }).waitFor();
  await shot('joints');
  await page.locator('.run-joints span', { hasText: /^14$/ }).click();
  await page.locator('.run-joint[data-marked="true"]', { hasText: 'right_ankle' }).waitFor();

  // A run of another skill: its own numbers and no walking commands.
  const jumps = await fetch(`${URL}/api/runs`).then((r) => r.json());
  const { path: walked } = await fetch(`${URL}/api/runs/${jumps.find((r) => r.name === 'baseline_smoke_wb1').id}`).then((r) => r.json());
  const jumped = join(isaac, 'logs/rsl_rl/fake_hop/2026-01-02_03-04-05_jump');
  cpSync(walked, jumped, { recursive: true });
  writeFileSync(join(jumped, 'run.json'), JSON.stringify({ task: 'Replica-Hop-Flat-MicroDuck-HD1910FT' }));
  await page.goto(`${URL}/runs/isaaclab~fake_hop~2026-01-02_03-04-05_jump?tab=score`);
  await page.getByRole('button', { name: '評估這個檢查點' }).click();
  await page.getByText('雙腳離地').waitFor();
  await page.getByText('3.1 公分').waitFor();
  assert.equal(await page.getByRole('combobox', { name: '任務' }).count(), 0);
  await page.getByRole('link', { name: '從這裡接續' }).waitFor();
  await page.getByText('這是測試用的跳躍。').waitFor();
  await page.getByRole('button', { name: '成功的一隻' }).click();
  await page.getByRole('slider', { name: '播放位置' }).fill('37');
  await shot('skill');
  await page.getByRole('button', { name: '即時操控' }).click();
  await page.getByRole('button', { name: '從頭再做一次' }).waitFor();
  assert.equal(await page.getByRole('button', { name: '前進' }).count(), 0);
  await shot('skill-live');
  await page.getByRole('button', { name: '結束操控' }).click();
  await page.locator('iframe').waitFor({ state: 'detached' });
  // The rest counts the runs.
  rmSync(join(isaac, 'logs/rsl_rl/fake_hop'), { recursive: true });

  await page.goto(`${URL}/runs`);
  await page.getByText('速度誤差 0.04 m/s，跌倒 2%').first().waitFor();
  await page.getByRole('checkbox', { name: /slow_airtime/ }).check();
  await page.getByRole('checkbox', { name: /baseline_smoke/ }).check();
  await page.getByRole('link', { name: '比較 2 筆' }).click();
  await page.getByText('最後的數值').waitFor();
  await page.locator('canvas').nth(1).waitFor();
  assert.equal(await page.locator('canvas').count(), 2);
  await shot('compare-small');

  // What changed between the two, in the settings and in the code.
  await page.getByRole('tab', { name: '設定與程式碼差異' }).click();
  await page.getByRole('row', { name: 'env.rewards.air_time.weight 3 1.5' }).waitFor();
  await page.getByText('程式碼完全相同').waitFor();

  // How it is trained: from the code on disk, and from a run with its saved code.
  await page.getByRole('link', { name: '訓練邏輯' }).click();
  await page.getByText('獎勵項（Reward）').waitFor();
  await page.getByText('懲罰項（Penalty）').waitFor();
  await shot('logic');
  await page.getByRole('button', { name: /線速度追蹤/ }).click();
  await page.getByText('Follow the commanded walking speed').waitFor();
  await shot('logic-open');
  await page.getByText('microduck_hd1910_isaaclab/env_cfg.py:9').first().waitFor();
  await page.getByRole('button', { name: /動作變化率/ }).click();
  await page.getByText('要改的是排程').waitFor();

  // The simulated world: the motor's numbers, and where each one is set.
  await page.getByRole('link', { name: '模擬環境' }).click();
  await page.getByText('馬達能力').waitFor();
  await page.getByText('microduck_hd1910_isaaclab/constants.py:1', { exact: true }).waitFor();
  await page.getByRole('textbox', { name: '搜尋參數' }).fill('電壓範圍');
  await page.getByText('6.4 到 8.4 V').waitFor();
  assert.equal(await page.locator('.setting-row').count(), 1);
  await shot('environment');
  // The former address of a run's own world leads to its settings.
  const [{ id: newest }] = await fetch(`${URL}/api/runs`).then((r) => r.json());
  await page.goto(`${URL}/environment?from=run:${newest}`);
  await page.waitForURL(/\/runs\/.*tab=settings/);
  await page.goto(`${URL}/runs`);
  await page.getByRole('link', { name: /slow_airtime/ }).click();
  await page.getByText('當下總獎勵').waitFor();
  await tab('程式碼').click();
  await page.getByText('在訓練開始前一刻').waitFor();
  await page.getByRole('combobox', { name: '查看檔案' }).click();
  await page.getByRole('option', { name: /rewards\.py/ }).click();
  await page.getByText('def track_lin_vel').waitFor();
  await page.getByRole('button', { name: '和電腦上目前的程式碼比較' }).click();
  await page.getByText('程式碼完全相同').waitFor();
  await shot('saved-code');

  // The settings of a run hold its simulated world.
  await tab('設定').click();
  await page.getByText('馬達能力').waitFor();
  await shot('run-settings');

  // Continue from a checkpoint.
  await page.goto(`${URL}/runs`);
  await page.getByRole('link', { name: /baseline_smoke/ }).click();
  await page.getByRole('link', { name: '從這裡接續' }).click();
  await page.getByText('從 model_4.pt 接續').waitFor();

  // Record a checkpoint that has no recording yet.
  await page.goBack();
  await page.getByRole('combobox', { name: '檢查點' }).click();
  await page.getByRole('option', { name: '第 0 輪' }).click();
  await page.getByRole('button', { name: '錄下動作' }).click();
  await page.getByText(/評估失敗/).waitFor(); // the stand-in cannot load this one
  await page.getByRole('combobox', { name: '檢查點' }).click();
  await page.getByRole('option', { name: '第 4 輪' }).click();
  await page.getByRole('button', { name: '錄下動作' }).click();
  await page.getByRole('button', { name: '暫停' }).waitFor();

  // Steer the simulation of a checkpoint, then go back to the recording.
  await page.getByRole('button', { name: '即時操控' }).click();
  await page.frameLocator('iframe').getByText('fake viewer').waitFor();
  await page.getByText('實際：').waitFor();
  await shot('live');
  // The address of the former 3D page leads here.
  await page.goto(`${URL}/viewer`);
  await page.waitForURL(/\/runs\/.*baseline_smoke/);
  await page.getByRole('button', { name: '即時操控' }).click();
  await page.locator('iframe').waitFor();
  await page.getByRole('button', { name: '結束操控' }).click();
  await page.locator('iframe').waitFor({ state: 'detached' });
  await page.getByRole('button', { name: '暫停' }).waitFor();
  const other = page.getByRole('combobox', { name: '訓練紀錄' });
  await other.click();
  await page.getByRole('option', { name: /slow_airtime/ }).click();
  await page.waitForURL(/\/runs\/.*slow_airtime/);

  // Measure a part between two clicks.
  await page.goto(`${URL}/parts`);
  await page.getByText('40.0 × 40.0 × 40.0 mm・').waitFor();
  await page.waitForTimeout(1500);
  const { x, y, width, height } = await page.locator('canvas').boundingBox();
  await page.mouse.click(x + width / 2 - 60, y + height / 2 + 20);
  await page.getByText('再點第二個點').waitFor();
  await page.mouse.click(x + width / 2 - 20, y + height / 2 + 60);
  await shot('wedge');
  await page.getByText(/兩點距離 \d+\.\d+ mm/).waitFor();

  if (process.env.ISAAC_ROOT) {
    await page.goto(`${URL}/runs`);
    await page.getByRole('link', { name: /mjlab_20000/ }).waitFor();
    await shot('runs');
    await page.getByRole('link', { name: /mjlab_20000/ }).click();
    await tab('曲線').click();
    await page.getByRole('img', { name: '平均總獎勵 曲線' }).waitFor();
    await shot('run');
    await page.goto(`${URL}/runs`);
    await page.getByRole('checkbox', { name: /mjlab_20000/ }).check();
    await page.getByRole('checkbox', { name: /flat_6000/ }).check();
    await page.getByRole('link', { name: '比較 2 筆' }).click();
    await page.getByText('最後的數值').waitFor();
    await shot('compare');
    await page.emulateMedia({ colorScheme: 'dark' });
    await shot('compare-dark');
    await page.emulateMedia({ colorScheme: 'light' });
  }

  // A run in use stays. One that is not goes to the trash.
  const remove = async (name) => {
    await page.goto(`${URL}/runs`);
    await page.getByRole('checkbox', { name: `選取 ${name}` }).check();
    await page.getByRole('button', { name: '刪除', exact: true }).click();
    await shot('delete');
    await page.getByRole('button', { name: '移到垃圾桶' }).click();
  };
  const again = await fetch(`${URL}/api/jobs`).then((r) => r.json()).then(([last]) =>
    fetch(`${URL}/api/jobs`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ ...last.settings, name: 'slow last', checkpoint: null, watch: false, score: false }),
    }),
  );
  assert(again.ok);
  await page.goto(`${URL}/runs`);
  await page.getByRole('link', { name: 'slow_last_wb4' }).waitFor({ timeout: 60_000 });
  refusing = true;
  await remove('slow_last_wb4');
  await page.getByText(/還在跑/).waitFor();
  // One that has just ended could still be training, so this one ended an hour ago.
  const ended = (await fetch(`${URL}/api/runs`).then((r) => r.json())).find((r) => r.name === 'baseline_smoke_wb1');
  const { path: folder } = await fetch(`${URL}/api/runs/${ended.id}`).then((r) => r.json());
  await remove('baseline_smoke_wb1');
  await page.getByText(/還有更新/).waitFor();
  refusing = false;
  const past = Date.now() / 1000 - 3600;
  for (const name of ['.', ...readdirSync(folder, { recursive: true })]) utimesSync(join(folder, name), past, past);
  await remove('baseline_smoke_wb1');
  await page.getByRole('link', { name: 'baseline_smoke_wb1' }).waitFor({ state: 'detached' });
  assert.equal((await names()).length, 3);
  assert.equal(readdirSync(join(work, 'share', 'Trash', 'files')).length, 1);

  await page.setViewportSize({ width: 390, height: 844 });
  const [{ run_id: ran }] = await fetch(`${URL}/api/jobs`).then((r) => r.json());
  for (const path of ['/', '/home', '/new', '/runs', `/runs/${ran}`, '/logic', '/environment', '/jobs/2', '/parts']) {
    await page.goto(URL + path);
    await page.waitForTimeout(800);
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
    );
    assert(overflow <= 0, `${path} is ${overflow}px too wide on a phone`);
    if (path !== '/runs') await shot(`phone${path.slice(0, 9).replace(/\W/g, '-')}`);
  }
  // On a phone the robot stays in sight while the data below it scrolls.
  await page.goto(`${URL}/runs/${ran}?tab=settings`);
  await page.getByText('馬達能力').waitFor();
  await shot('phone-settings');
  await page.getByText('馬達能力').scrollIntoViewIfNeeded();
  assert(await page.evaluate(() => window.scrollY > 100), 'nothing to scroll');
  assert.equal(Math.round((await page.locator('.run-stage').boundingBox()).y), 56);
  const onTop = await page.evaluate(
    () => document.elementFromPoint(195, 200)?.closest('.run-stage, .run-panel, .run-rail')?.className,
  );
  assert.equal(onTop, 'run-stage');
  assert.deepEqual(problems, []);
  console.log('all browser checks passed');
} catch (error) {
  // What was on the page when it went wrong.
  await page?.screenshot({ path: join(process.env.SHOTS ?? tmpdir(), 'workbench-e2e-failed.png') });
  throw error;
} finally {
  await browser.close();
  for (const { id, status } of await fetch(`${URL}/api/jobs`).then((r) => r.json(), () => [])) {
    if (status === 'running') await fetch(`${URL}/api/jobs/${id}/stop`, { method: 'POST' });
  }
  menu.kill('SIGINT');
  server.kill('SIGINT');
  await new Promise((done) => server.once('exit', done));
  rmSync(work, { recursive: true, force: true });
}
