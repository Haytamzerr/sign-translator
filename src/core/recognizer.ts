/**
 * The recognizer: compares what the camera sees now with the examples in the
 * user's sign library and says which sign it is (or that it is none of them).
 *
 * It learns instantly: adding an example only means storing it. Recognition is
 * "nearest neighbors": find the stored examples most similar to the input.
 */

import { frameShapeDistance, hasHands, mirrorFrame } from './features';
import { dtw, toSequence, trimEntryExit, trimStill, type SeqStep } from './sequence';
import { oneHandInSlot0, steadySlots } from './sides';
import type { Candidate, Frame, Sign, SignKind } from './types';

export interface RecognizerOptions {
  /** Multiplies every acceptance threshold: above 1 accepts more, below 1 is stricter. */
  sensitivity: number;
  /** Also recognize the mirror image of each sign (made with the other hand). */
  eitherHand: boolean;
}

/** Default and allowed range for each sign's acceptance threshold. */
const THRESHOLDS: Record<SignKind, { initial: number; min: number; max: number }> = {
  static: { initial: 0.16, min: 0.07, max: 0.3 },
  dynamic: { initial: 0.18, min: 0.08, max: 0.4 },
};
/** How sharply confidence drops as distance grows (softmax temperature). */
const SHARPNESS = 5;
/** Number of frames taken from each still example. */
const FRAMES_PER_STATIC_SAMPLE = 6;
/** For still signs, the score of a sign is the average of its k best matches. */
const K_NEAREST = 3;
/**
 * Background check: a taught sign's threshold is kept below this share of its
 * distance to real other signs, so those stay outside. The distance used is
 * that of the BACKGROUND_RANK-th closest real sign, not the closest: if the
 * sign you teach happens to be one of the real recordings, it can still be
 * recognized.
 */
const BACKGROUND_MARGIN = 0.8;
const BACKGROUND_RANK = 5;

interface Prototype {
  sign: Sign;
  sample: number;
  frame: Frame;
}
interface Template {
  sign: Sign;
  sample: number;
  seq: SeqStep[];
  /** How long the movement lasts, in ms. */
  ms: number;
  /** Made from the mirror image of the example (the other hand). */
  mirrored: boolean;
}

/**
 * A movement can only be a sign if it lasts between these shares of that
 * sign's examples. Comparison stretches both to the same length, so without
 * this check a short twitch could look like a long sign.
 */
const DURATION_RANGE: [number, number] = [0.4, 2.5];
/** A moving sign's threshold: this many times the typical distance between its own examples. */
const TYPICAL_FACTOR = 2;
/** An example this many times further from the others than is typical is a failed take. */
const OUTLIER_FACTOR = 2;
/** An example shorter than this share of the typical one stopped too early: a failed take. */
const SHORT_TAKE = 0.5;

function duration(frames: Frame[]): number {
  return frames.length > 1 ? frames[frames.length - 1]!.t - frames[0]!.t : 0;
}

function median(values: number[]): number {
  const v = [...values].sort((a, b) => a - b);
  const mid = Math.floor(v.length / 2);
  return v.length % 2 ? v[mid]! : (v[mid - 1]! + v[mid]!) / 2;
}

/** Below this speed (hand sizes per second) the hand counts as waiting, not signing. */
const CORE_STILL_SPEED = 0.9;

/**
 * The part of a movement that is the sign itself: without the hand rising
 * into view, dropping out of view, or waiting still before and after. Every
 * movement starts and ends like that, so an example that kept those parts
 * would look a little like everything. Examples and live movements are cut
 * the same way, so they are compared like for like.
 */
export function signCore(frames: Frame[]): Frame[] {
  return trimStill(trimEntryExit(frames.filter(hasHands)), CORE_STILL_SPEED);
}

/** Picks evenly spaced frames from the middle 60% of a still example. */
export function staticKeyFrames(sample: Frame[], count = FRAMES_PER_STATIC_SAMPLE): Frame[] {
  const withHands = sample.filter(hasHands);
  if (withHands.length === 0) return [];
  const start = Math.floor(withHands.length * 0.2);
  const end = Math.max(start + 1, Math.ceil(withHands.length * 0.8));
  const middle = withHands.slice(start, end);
  if (middle.length <= count) return middle;
  return Array.from({ length: count }, (_, i) => middle[Math.round((i * (middle.length - 1)) / (count - 1))]!);
}

export class Recognizer {
  private prototypes: Prototype[] = [];
  private templates: Template[] = [];
  private thresholds = new Map<string, number>();
  /** For each moving sign, the typical distance between two of its examples. */
  private spread = new Map<string, number>();
  private signs: Sign[] = [];
  /** Real recordings of other signs (see core/learn/background.ts). */
  private backgroundSeqs: SeqStep[][] = [];
  private backgroundFrames: Frame[] = [];

  constructor(private options: RecognizerOptions) {}

  setOptions(options: RecognizerOptions): void {
    const rebuild = options.eitherHand !== this.options.eitherHand;
    this.options = options;
    if (rebuild) this.setLibrary(this.signs);
  }

  get size(): number {
    return this.signs.length;
  }

  get hasStatic(): boolean {
    return this.prototypes.length > 0;
  }

  get hasDynamic(): boolean {
    return this.templates.length > 0;
  }

  /**
   * Gives the recognizer real recordings of other signs, used to keep each
   * taught sign's threshold tight enough that those are not mistaken for it.
   */
  setBackground(all: Frame[][]): void {
    const recordings = all.map(oneHandInSlot0);
    this.backgroundSeqs = recordings.filter((r) => r.length >= 4).map((r) => toSequence(r));
    // Still handshapes: the start, middle and end of each recording.
    this.backgroundFrames = recordings.flatMap((r) => [0.15, 0.5, 0.85].map((q) => r[Math.floor((r.length - 1) * q)]!));
    this.calibrate();
  }

  /** Prepares every example once, so recognition per frame stays fast. */
  setLibrary(signs: Sign[]): void {
    this.signs = signs;
    this.prototypes = [];
    this.templates = [];
    this.spread.clear();
    for (const sign of signs) {
      sign.samples.forEach((stored, index) => {
        // Signs taught before the side fix may have the hand jumping between slots.
        const sample = steadySlots(stored);
        const variants = (this.options.eitherHand ? [sample, sample.map(mirrorFrame)] : [sample]).map(oneHandInSlot0);
        for (const v of variants) {
          if (sign.kind === 'static') {
            for (const frame of staticKeyFrames(v)) this.prototypes.push({ sign, sample: index, frame });
          } else if (v.some(hasHands)) {
            const c = signCore(v);
            const core = c.length >= 4 ? c : v.filter(hasHands);
            this.templates.push({ sign, sample: index, seq: toSequence(core), ms: duration(core), mirrored: v !== variants[0] });
          }
        }
      });
      if (sign.kind === 'dynamic') this.checkTakes(sign);
    }
    this.calibrate();
  }

  /**
   * Measures how much a moving sign's examples differ from each other, and
   * leaves out failed takes: one much further from the others than is
   * typical (a different movement), or much shorter (stopped too early).
   */
  private checkTakes(sign: Sign): void {
    const own = this.templates.filter((t) => t.sign.id === sign.id && !t.mirrored);
    const nearest = own.map((a) => {
      let best = Infinity;
      for (const b of own) if (b.sample !== a.sample) best = Math.min(best, dtw(a.seq, b.seq));
      return best;
    });
    const finite = nearest.filter((d) => d < Infinity);
    if (!finite.length) return;
    const typical = median(finite);
    this.spread.set(sign.id, typical);
    const far = Math.max(typical * OUTLIER_FACTOR, typical + THRESHOLDS.dynamic.min);
    const typicalMs = median(own.map((t) => t.ms));
    const failed = new Set(own.filter((t, i) => nearest[i]! > far || t.ms < typicalMs * SHORT_TAKE).map((t) => t.sample));
    // Keep at least two examples.
    if (failed.size && own.length - failed.size >= 2) {
      this.templates = this.templates.filter((t) => t.sign.id !== sign.id || !failed.has(t.sample));
    }
  }

  /** The acceptance threshold for a sign, including the sensitivity setting. */
  threshold(signId: string, kind: SignKind): number {
    return (this.thresholds.get(signId) ?? THRESHOLDS[kind].initial) * this.options.sensitivity;
  }

  /**
   * Automatic calibration. For each sign we check how different its own
   * examples are from each other ("leave one out"). A sign you perform very
   * consistently gets a strict threshold; a looser sign gets a wider one.
   *
   * For a moving sign the typical difference is used, not the largest: one
   * failed take would otherwise make the sign accept almost any movement.
   */
  private calibrate(): void {
    this.thresholds.clear();
    for (const sign of this.signs) {
      const limits = THRESHOLDS[sign.kind];
      if (sign.samples.length < 2) {
        this.thresholds.set(sign.id, limits.initial);
        continue;
      }
      let value: number;
      if (sign.kind === 'static') {
        let worst = 0;
        const own = this.prototypes.filter((p) => p.sign.id === sign.id);
        for (const p of own) {
          let best = Infinity;
          for (const q of own) if (q.sample !== p.sample) best = Math.min(best, frameShapeDistance(p.frame, q.frame));
          if (best < Infinity) worst = Math.max(worst, best);
        }
        value = worst * 1.6 + limits.min * 0.5;
      } else {
        const typical = this.spread.get(sign.id);
        value = typical === undefined ? limits.initial : typical * TYPICAL_FACTOR + limits.min * 0.5;
      }
      this.thresholds.set(sign.id, Math.min(limits.max, Math.max(limits.min, value)));
    }
    this.applyBackground();
  }

  /** How close this sign comes to real other signs (see BACKGROUND_RANK), or null without background. */
  backgroundDistance(sign: Sign): number | null {
    const distances: number[] = [];
    if (sign.kind === 'static') {
      if (!this.backgroundFrames.length) return null;
      const own = this.prototypes.filter((p) => p.sign.id === sign.id);
      if (!own.length) return null;
      for (const frame of this.backgroundFrames) {
        const d = own.map((p) => frameShapeDistance(frame, p.frame)).sort((a, b) => a - b).slice(0, K_NEAREST);
        distances.push(d.reduce((a, b) => a + b, 0) / d.length);
      }
    } else {
      if (!this.backgroundSeqs.length) return null;
      const own = this.templates.filter((t) => t.sign.id === sign.id);
      if (!own.length) return null;
      for (const seq of this.backgroundSeqs) distances.push(Math.min(...own.map((t) => dtw(seq, t.seq))));
    }
    distances.sort((a, b) => a - b);
    return distances[Math.min(distances.length - 1, BACKGROUND_RANK - 1)]!;
  }

  /** Tightens thresholds so real other signs stay outside them. */
  private applyBackground(): void {
    for (const sign of this.signs) {
      const near = this.backgroundDistance(sign);
      if (near === null) continue;
      const limits = THRESHOLDS[sign.kind];
      const current = this.thresholds.get(sign.id) ?? limits.initial;
      this.thresholds.set(sign.id, Math.max(limits.min, Math.min(current, near * BACKGROUND_MARGIN)));
    }
  }

  /** Recognizes a held handshape from a single frame. */
  classifyStatic(input: Frame): Candidate[] {
    if (!hasHands(input) || this.prototypes.length === 0) return [];
    const frame = oneHandInSlot0([input])[0]!;
    const perSign = new Map<string, { sign: Sign; distances: number[] }>();
    for (const p of this.prototypes) {
      const d = frameShapeDistance(frame, p.frame);
      const entry = perSign.get(p.sign.id) ?? { sign: p.sign, distances: [] };
      entry.distances.push(d);
      perSign.set(p.sign.id, entry);
    }
    const scored = [...perSign.values()].map(({ sign, distances }) => {
      distances.sort((a, b) => a - b);
      const k = distances.slice(0, K_NEAREST);
      return { sign, distance: k.reduce((s, v) => s + v, 0) / k.length };
    });
    return this.rank(scored);
  }

  /** Recognizes a moving sign from a segment of frames. */
  classifyDynamic(frames: Frame[]): Candidate[] {
    const withHands = signCore(oneHandInSlot0(frames));
    if (withHands.length < 4 || this.templates.length === 0) return [];
    const seq = toSequence(withHands);
    const ms = duration(withHands);
    const best = new Map<string, { sign: Sign; distance: number }>();
    for (const t of this.templates) {
      // Much shorter or much longer than this example: not the same sign.
      const stretch = t.ms > 0 ? ms / t.ms : 1;
      if (stretch < DURATION_RANGE[0] || stretch > DURATION_RANGE[1]) continue;
      const d = dtw(seq, t.seq);
      const cur = best.get(t.sign.id);
      if (!cur || d < cur.distance) best.set(t.sign.id, { sign: t.sign, distance: d });
    }
    return this.rank([...best.values()]);
  }

  /**
   * Turns distances into probabilities. Each sign's distance is divided by its
   * threshold (ratio). An extra "unknown" option always sits at ratio 1, so if
   * nothing is clearly closer than its threshold, "unknown" wins and the
   * confidence of every real sign stays low. That is how random hand movements
   * are rejected instead of being forced into the nearest word.
   */
  private rank(scored: { sign: Sign; distance: number }[]): Candidate[] {
    const withRatio = scored.map(({ sign, distance }) => ({
      sign,
      distance,
      ratio: distance / this.threshold(sign.id, sign.kind),
    }));
    const unknownWeight = Math.exp(-SHARPNESS);
    const weights = withRatio.map((c) => Math.exp(-SHARPNESS * c.ratio));
    const total = weights.reduce((s, w) => s + w, unknownWeight);
    return withRatio
      .map((c, i) => ({
        signId: c.sign.id,
        label: c.sign.label,
        kind: c.sign.kind,
        distance: c.distance,
        ratio: c.ratio,
        confidence: weights[i]! / total,
      }))
      .sort((a, b) => a.ratio - b.ratio);
  }
}
