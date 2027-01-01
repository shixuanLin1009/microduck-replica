import { expect, test } from 'vitest';

import { filmName, filmSize } from './film';
import { Playback } from './playback';

test('a video has an even size of at most 1920 pixels', () => {
  expect(filmSize(801, 715)).toEqual({ width: 802, height: 716 });
  expect(filmSize(3000, 1501)).toEqual({ width: 1920, height: 960 });
});

test('a file name tells the run, the checkpoint and the test', () => {
  expect(filmName(['a/b c', '第20000輪', '前進：快'], 'video/mp4;codecs=avc1')).toBe('a_b_c_第20000輪_前進：快.mp4');
  expect(filmName(['a'], 'video/webm')).toBe('a.webm');
});

test('while a video is made, playback runs once and cannot be changed', () => {
  const playback = new Playback(10, 10);
  playback.seek(5);
  let ended = 0;
  playback.playOnce(() => ended++);
  expect([playback.frame, playback.playing]).toEqual([0, true]);
  playback.toggle();
  playback.seek(8);
  playback.setSpeed(0.25);
  playback.advance(0.5);
  expect(playback.frame).toBe(5);
  playback.advance(0.6);
  expect([ended, playback.frame, playback.playing]).toEqual([1, 9, true]);
  playback.release();
  expect([playback.frame, playback.playing]).toEqual([5, false]);
  playback.seek(3);
  expect(playback.frame).toBe(3);
});
