import { describe, expect, it } from 'vitest';
import { extractFrame } from './features';
import { oneHandInSlot0, SideKeeper, steadySlots } from './sides';
import type { Frame, RawHand } from './types';

/** A hand at (x, y) with a simple open shape. */
function hand(x: number, y: number, side: RawHand['side'], score = 0.9): RawHand {
  const landmarks = Array.from({ length: 21 }, (_, i) => ({ x: x + (i % 5) * 0.01, y: y - Math.floor(i / 5) * 0.02, z: 0 }));
  return { landmarks, side, score };
}

const slots = (f: Frame) => (f.hands[0] ? 'R' : '') + (f.hands[1] ? 'L' : '');

describe('hand sides', () => {
  it('keeps one hand on the same side when its label flickers', () => {
    const keeper = new SideKeeper();
    const labels: RawHand['side'][] = ['Right', 'Left', 'Right', 'Left', 'Left', 'Right', 'Left'];
    const frames = labels.map((side, i) => extractFrame(keeper.apply([hand(0.5 + i * 0.01, 0.5, side)], i * 33), 1, i * 33));
    expect(frames.map(slots).join(',')).toBe('R,R,R,R,R,R,R');
  });

  it('follows a label that disagrees for a long time (the first one was wrong)', () => {
    const keeper = new SideKeeper();
    const sides = Array.from({ length: 20 }, (_, i) => (i === 0 ? 'Right' : 'Left') as RawHand['side']);
    const out = sides.map((side, i) => keeper.apply([hand(0.5, 0.5, side, 0.95)], i * 33)[0]!.side);
    expect(out[0]).toBe('Right');
    expect(out[out.length - 1]).toBe('Left');
  });

  it('keeps two hands apart even when both get the same label', () => {
    const keeper = new SideKeeper();
    keeper.apply([hand(0.3, 0.5, 'Right'), hand(0.7, 0.5, 'Left')], 0);
    const out = keeper.apply([hand(0.31, 0.5, 'Left'), hand(0.69, 0.5, 'Left')], 33);
    expect(out.map((h) => h.side)).toEqual(['Right', 'Left']);
  });

  it('repairs recorded frames where the hand jumped to the other slot', () => {
    const labels: RawHand['side'][] = ['Right', 'Right', 'Left', 'Left', 'Right'];
    const raw = labels.map((side, i) => extractFrame([hand(0.5 + i * 0.01, 0.5, side)], 1, i * 33));
    expect(raw.map(slots).join(',')).toBe('R,R,L,L,R');
    expect(steadySlots(raw).map(slots).join(',')).toBe('R,R,R,R,R');
  });

  it('puts a one-handed movement in the same slot, whatever its labels', () => {
    const labels: RawHand['side'][] = ['Left', 'Left', 'Right', 'Right', 'Right'];
    const raw = labels.map((side, i) => extractFrame([hand(0.5 + i * 0.01, 0.5, side)], 1, i * 33));
    expect(oneHandInSlot0(raw).map(slots).join(',')).toBe('R,R,R,R,R');
    // Two hands most of the time: left as it is.
    const both = [0, 1, 2].map((i) => extractFrame([hand(0.3, 0.5, 'Right'), hand(0.7, 0.5, 'Left')], 1, i * 33));
    expect(oneHandInSlot0(both).map(slots).join(',')).toBe('RL,RL,RL');
  });
});
