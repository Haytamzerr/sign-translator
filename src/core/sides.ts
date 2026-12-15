/**
 * Keeping each hand on the same side from one frame to the next.
 *
 * MediaPipe labels every hand "Left" or "Right", but the label often flickers:
 * one hand making a sign can be called Right, Left, Right... in consecutive
 * frames, especially when the palm turns. The app stores the right hand in
 * one slot and the left hand in the other, so a flickering label makes the
 * same hand jump between slots. Two takes of the same sign then look nothing
 * alike, the sign's acceptance threshold becomes very loose (see
 * Recognizer.calibrate), and the sign ends up matching almost any movement.
 *
 * Fix: a hand keeps the side it had in the previous frame, found by where it
 * is (a hand moves only a little between two frames). The label decides only
 * for a hand that just appeared, and can turn a hand around only when it
 * disagrees for many frames in a row.
 */

import type { Frame, HandFeature, RawHand } from './types';

/** A wrist that moved less than this between two frames (share of the picture width) is the same hand. */
const MAX_STEP = 0.25;
/** A side is forgotten after this long without the hand. */
const FORGET_MS = 400;
/** Confident label disagreements, in a row, needed to turn a hand to the other side. */
const FLIP_AFTER = 8;

interface Track {
  side: RawHand['side'];
  x: number;
  y: number;
  t: number;
  /** Sum of the confidence of recent labels that disagree with `side`. */
  doubt: number;
}

export class SideKeeper {
  private tracks: Track[] = [];

  apply(hands: RawHand[], t: number): RawHand[] {
    this.tracks = this.tracks.filter((k) => t - k.t <= FORGET_MS);
    const wrist = (h: RawHand) => h.landmarks[0]!;

    // Match hands to known tracks, closest pairs first.
    const pairs: { h: number; k: number; d: number }[] = [];
    hands.forEach((h, i) =>
      this.tracks.forEach((k, j) => {
        const d = Math.hypot(wrist(h).x - k.x, wrist(h).y - k.y);
        if (d < MAX_STEP) pairs.push({ h: i, k: j, d });
      }),
    );
    pairs.sort((a, b) => a.d - b.d);
    const sideOf = new Map<number, RawHand['side']>();
    const usedTracks = new Set<number>();
    for (const p of pairs) {
      if (sideOf.has(p.h) || usedTracks.has(p.k)) continue;
      const track = this.tracks[p.k]!;
      const hand = hands[p.h]!;
      // A label that keeps disagreeing for long is probably right after all.
      track.doubt = hand.side === track.side ? 0 : track.doubt + hand.score;
      const otherTaken = [...sideOf.values()].includes(track.side === 'Left' ? 'Right' : 'Left');
      if (track.doubt >= FLIP_AFTER && !otherTaken && !this.tracks.some((k, j) => j !== p.k && k.side !== track.side)) {
        track.side = hand.side;
        track.doubt = 0;
      }
      sideOf.set(p.h, track.side);
      usedTracks.add(p.k);
      track.x = wrist(hand).x;
      track.y = wrist(hand).y;
      track.t = t;
    }

    // New hands: their own label, unless that side is already taken in this frame.
    const fresh: Track[] = [];
    hands.forEach((hand, i) => {
      if (sideOf.has(i)) return;
      const taken = new Set(sideOf.values());
      const side = !taken.has(hand.side) ? hand.side : hand.side === 'Left' ? 'Right' : 'Left';
      sideOf.set(i, side);
      fresh.push({ side, x: wrist(hand).x, y: wrist(hand).y, t, doubt: 0 });
    });
    // Keep the tracks seen now, the new ones, and older ones whose side is still free.
    const now = new Set(sideOf.values());
    this.tracks = [
      ...this.tracks.filter((_, j) => usedTracks.has(j)),
      ...fresh,
      ...this.tracks.filter((k, j) => !usedTracks.has(j) && !now.has(k.side)),
    ];

    return hands.map((hand, i) => ({ ...hand, side: sideOf.get(i)! }));
  }

  reset(): void {
    this.tracks = [];
  }
}

/**
 * The same repair for frames already recorded (signs taught before this fix
 * were stored with flickering sides). Distances are in hand sizes. A hand is
 * moved to the other slot only when that is clearly where it came from: right
 * next to where the other slot's hand just was, and far from (or never seen
 * in) its own slot. Two hands close together are left as they are.
 */
export function steadySlots(frames: Frame[]): Frame[] {
  const last: ({ pos: [number, number]; t: number } | null)[] = [null, null];
  return frames.map((frame) => {
    let hands = frame.hands;
    const dist = (h: HandFeature, s: number) => {
      const l = last[s];
      return l && frame.t - l.t <= FORGET_MS ? Math.hypot(h.pos[0] - l.pos[0], h.pos[1] - l.pos[1]) / h.scale : Infinity;
    };
    const [a, b] = hands;
    if (a && b) {
      const straight = dist(a, 0) + dist(b, 1);
      const swapped = dist(a, 1) + dist(b, 0);
      if (swapped < 2 && straight > 4) hands = [b, a];
    } else if (a || b) {
      const s = a ? 0 : 1;
      const h = (a ?? b)!;
      if (dist(h, 1 - s) < 1 && dist(h, s) > 3) hands = s === 0 ? [null, h] : [h, null];
    }
    hands.forEach((h, s) => {
      if (h) last[s] = { pos: h.pos, t: frame.t };
    });
    return hands === frame.hands ? frame : { t: frame.t, hands };
  });
}

/** Share of frames with two hands below which a recording counts as one-handed. */
const ONE_HANDED_SHARE = 0.2;

/**
 * For a one-handed movement, which slot the hand sits in says nothing: the
 * slot only comes from MediaPipe's left/right label, which is often wrong at
 * first or turns over in the middle of a sign. The handshape itself already
 * shows which hand it is (a left hand is a mirror image of a right hand).
 * So when a recording is one-handed, its hand always goes to slot 0, and a
 * stray second hand seen for a moment is dropped (the one closer to where the
 * hand just was is kept). Two-handed recordings are left as they are.
 */
export function oneHandInSlot0(frames: Frame[]): Frame[] {
  const shown = frames.filter((f) => f.hands[0] || f.hands[1]);
  const both = shown.filter((f) => f.hands[0] && f.hands[1]).length;
  if (shown.length === 0 || both > shown.length * ONE_HANDED_SHARE) return frames;
  let last: [number, number] | null = null;
  return frames.map((frame) => {
    const [a, b] = frame.hands;
    let hand = a ?? b;
    if (a && b && last) {
      const da = Math.hypot(a.pos[0] - last[0], a.pos[1] - last[1]);
      const db = Math.hypot(b.pos[0] - last[0], b.pos[1] - last[1]);
      hand = da <= db ? a : b;
    }
    if (hand) last = hand.pos;
    return hand === frame.hands[0] && !frame.hands[1] ? frame : { t: frame.t, hands: [hand, null] };
  });
}
