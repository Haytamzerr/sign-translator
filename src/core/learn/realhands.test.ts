/**
 * Teaching a sign must not make the app write that word for other signs,
 * tested with REAL hand tracking (see training/signbank_hands.py): MediaPipe
 * run on real signers, with its flickering left/right labels, lost frames
 * and trembling, which is what the app gets from a webcam.
 *
 * A person is simulated around each recording, as people really use the
 * app: the hand rises into view, waits a moment, signs at its own speed,
 * waits, and drops. Takes are recorded the way Teach mode records them
 * (each take ends by itself, see takeDone), then other signs are performed
 * and every word the app writes is counted.
 *
 * Before the fixes in core/sides.ts, core/recognizer.ts and core/decoder.ts,
 * a taught sign was written for up to a quarter of all other signs.
 */
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { HandContinuity } from '../continuity';
import { SignDecoder } from '../decoder';
import { extractFrame } from '../features';
import { Recognizer } from '../recognizer';
import { SideKeeper } from '../sides';
import { FrameSmoother } from '../smoothing';
import { detectKind, prepareTake, takeDone, trimEmpty } from '../teach';
import type { Frame, RawHand, Sign } from '../types';
import { backgroundFromDemos } from './background';
import { decodeDemos, DemoLibrary } from './demos';

// ---------- Data ----------

interface Clip {
  name: string;
  fps: number;
  aspect: number;
  frames: RawHand[][];
}

function loadClips(): Clip[] {
  const index = JSON.parse(readFileSync('src/core/learn/testdata/signbank_hands.json', 'utf8'));
  const buf = readFileSync('src/core/learn/testdata/signbank_hands.bin');
  const data = new Int16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2);
  return index.clips.map((c: { name: string; fps: number; aspect: number; frames: number; offset: number }) => {
    let k = c.offset;
    const frames: RawHand[][] = [];
    for (let f = 0; f < c.frames; f++) {
      const hands: RawHand[] = [];
      for (let n = data[k++]!; n > 0; n--) {
        const side = data[k++] === 1 ? 'Right' : 'Left';
        const score = data[k++]! / 1000;
        const landmarks = Array.from({ length: 21 }, () => ({
          x: data[k++]! / index.scale,
          y: data[k++]! / index.scale,
          z: data[k++]! / index.scale,
        }));
        hands.push({ side, score, landmarks });
      }
      frames.push(hands);
    }
    return { name: c.name, fps: c.fps, aspect: c.aspect, frames };
  });
}

const clips = loadClips();
const demoIndex = JSON.parse(readFileSync('public/models/learn/sign_demos.json', 'utf8'));
const demoBuf = readFileSync('public/models/learn/sign_demos.bin');
const demos = decodeDemos(demoIndex, new Int16Array(demoBuf.buffer, demoBuf.byteOffset, demoBuf.byteLength / 2));
const background = backgroundFromDemos(new DemoLibrary(30, demoIndex.layout, demos));

let seed = 11;
const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());

// ---------- A simulated person ----------

/** The hands of one performance, 30 frames per second: rise, wait, sign, wait, drop. */
function performance(clip: Clip): RawHand[][] {
  const speed = 0.8 + rnd() * 0.45;
  const n = Math.max(4, Math.round((clip.frames.length * 30) / clip.fps / speed));
  const signing = Array.from({ length: n }, (_, k) => clip.frames[Math.round((k * (clip.frames.length - 1)) / Math.max(1, n - 1))]!);
  const first = clip.frames.find((f) => f.length)!;
  const last = [...clip.frames].reverse().find((f) => f.length)!;
  // A hand moved down by dy (out of view below the picture once its wrist passes the edge).
  const lowered = (hands: RawHand[], dy: number) =>
    hands
      .map((h) => ({ ...h, landmarks: h.landmarks.map((p) => ({ ...p, y: p.y + dy })) }))
      .filter((h) => h.landmarks[0]!.y < 0.97);
  const out: RawHand[][] = [];
  const rise = 8 + Math.round(rnd() * 10);
  for (let k = rise; k > 0; k--) out.push(lowered(first, (k / rise) * 0.7));
  for (let k = Math.round(rnd() * 24); k > 0; k--) out.push(first);
  out.push(...signing);
  for (let k = Math.round(rnd() * 36); k > 0; k--) out.push(last);
  const drop = 8 + Math.round(rnd() * 10);
  for (let k = 1; k <= drop; k++) out.push(lowered(last, (k / drop) * 0.7));
  return out;
}

/** Through the app's own pipeline (as in SignEngine.processFrame), with the person standing a little differently each time. */
function camera(clip: Clip, hands: RawHand[][], t0: number, pad = 10): Frame[] {
  const angle = gauss() * 0.1;
  const scale = 1 + (rnd() - 0.5) * 0.3;
  const dx = gauss() * 0.05;
  const dy = gauss() * 0.04;
  const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
  const sides = new SideKeeper();
  const continuity = new HandContinuity();
  const smoother = new FrameSmoother();
  const frames: Frame[] = [];
  let t = t0;
  const step = (found: RawHand[]) => {
    t += 33;
    const moved = found.map((h) => ({
      ...h,
      landmarks: h.landmarks.map((p) => {
        const x = (p.x - 0.5) * clip.aspect;
        const y = p.y - 0.5;
        return {
          x: ((x * cos - y * sin) * scale) / clip.aspect + 0.5 + dx + gauss() * 0.002,
          y: (x * sin + y * cos) * scale + 0.5 + dy + gauss() * 0.002,
          z: p.z * scale + gauss() * 0.004,
        };
      }),
    }));
    frames.push(smoother.smooth(extractFrame(continuity.apply(sides.apply(moved, t), t, 2), clip.aspect, t)));
  };
  for (let k = 0; k < pad; k++) step([]);
  hands.forEach(step);
  for (let k = 0; k < pad; k++) step([]);
  return frames;
}

const perform = (clip: Clip, t0 = 0) => camera(clip, performance(clip), t0);

/** Teach mode: 5 takes, each starting a little before the person moves and ending by itself. */
function teach(clip: Clip): Sign {
  const takes = Array.from({ length: 5 }, () => {
    const frames = camera(clip, performance(clip), 0, 15 + Math.round(rnd() * 15));
    const take: Frame[] = [];
    for (const f of frames) {
      take.push(f);
      if (takeDone(take)) break;
    }
    return trimEmpty(take);
  });
  const kind = detectKind(takes);
  const samples = takes.map((f) => prepareTake(f, kind, 1.5));
  return { id: clip.name, label: clip.name, language: 'asl', kind, category: '', samples, createdAt: 0, updatedAt: 0 };
}

/** Every word the app writes for each performance. */
function words(library: Sign[], performances: Frame[][]): string[][] {
  const recognizer = new Recognizer({ sensitivity: 1, eitherHand: true });
  recognizer.setLibrary(library);
  recognizer.setBackground(background);
  const decoder = new SignDecoder(recognizer, { holdMs: 400, moveThreshold: 1.5, minConfidence: 0.55 });
  return performances.map((frames) => frames.flatMap((f) => decoder.push(f).commit?.label ?? []));
}

function shuffled<T>(list: T[]): T[] {
  return list
    .map((item) => ({ item, r: rnd() }))
    .sort((a, b) => a.r - b.r)
    .map((x) => x.item);
}

// ---------- Tests ----------

describe('teaching a sign, with real hand tracking', () => {
  it('has real recordings to test with', () => {
    expect(clips.length).toBeGreaterThan(150);
  });

  it('a taught sign is not written for other signs, and is written for itself', () => {
    seed = 11;
    const order = shuffled(clips);
    const taught = order.slice(0, 12);
    const others = order.slice(12, 112);
    let wrong = 0;
    let found = 0;
    for (const clip of taught) {
      const sign = teach(clip);
      wrong += words([sign], others.map((o, i) => perform(o, i * 1e5))).filter((w) => w.length > 0).length;
      found += words([sign], [0, 1, 2, 3, 4, 5].map((i) => perform(clip, i * 1e5))).filter((w) => w.includes(clip.name)).length;
    }
    const wrongRate = wrong / (taught.length * others.length);
    const foundRate = found / (taught.length * 6);
    console.log(`one taught sign: written for ${(wrongRate * 100).toFixed(1)}% of other signs, found ${(foundRate * 100).toFixed(0)}% of the time`);
    expect(wrongRate).toBeLessThanOrEqual(0.01);
    expect(foundRate).toBeGreaterThanOrEqual(0.75);
  }, 120_000);

  it('five taught signs are not confused with each other or with other signs', () => {
    seed = 5;
    const order = shuffled(clips);
    const taught = order.slice(0, 5);
    const library = taught.map(teach);
    const others = order.slice(5, 85);
    const wrong = words(library, others.map((o, i) => perform(o, i * 1e5))).filter((w) => w.length > 0).length;
    let right = 0;
    let confused = 0;
    for (const clip of taught) {
      for (const w of words(library, [0, 1, 2, 3, 4, 5].map((i) => perform(clip, i * 1e5)))) {
        if (w.includes(clip.name)) right++;
        if (w.some((label) => label !== clip.name)) confused++;
      }
    }
    console.log(`five taught signs: ${wrong}/${others.length} other signs written, ${right}/30 right, ${confused}/30 confused`);
    expect(wrong / others.length).toBeLessThanOrEqual(0.02);
    expect(confused).toBe(0);
    expect(right).toBeGreaterThanOrEqual(22);
  }, 120_000);
});
