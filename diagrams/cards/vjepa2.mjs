import { Card } from '../kit.mjs';
import { LEFT, RIGHT, ROW, views } from './shared.mjs';

/**
 * The part V-JEPA 2 and V-JEPA 2.1 share: an encoder that sees a few patches
 * of a clip, a predictor that fills in the rest as features, and a target
 * encoder that sees the whole clip. `scored` says which of the predictor's
 * outputs the loss lands on. Returns the y at which the block ends.
 */
export function jepa(
  c,
  { sample, seen, encoder, target, kept, predictor, scored },
) {
  views(c, { label: sample });
  c.pictos('sv', LEFT, ROW.pictos, [
    { cells: 'xxxx' + 'x..x' + 'x.xx' + 'xxxx', times: '×16' },
  ]);
  c.pictos('tv', RIGHT, ROW.pictos, [{ times: '×16' }]);
  c.text(LEFT, ROW.viewsText + 2, seen, { anchor: 'middle' });
  c.text(RIGHT, ROW.viewsText + 2, ['all of the clip'], { anchor: 'middle' });

  c.net('enc', 34, ROW.nets, 128, 46, {
    role: 'trained',
    label: 'encoder',
    sub: encoder,
  });
  c.net('tgt', 198, ROW.nets, 128, 46, {
    role: 'ema',
    label: 'target encoder',
    sub: target,
    kept,
  });
  c.link([LEFT, ROW.nets - 21], 'enc.t');
  c.link([RIGHT, ROW.nets - 33], 'tgt.t', { kind: 'target' });
  c.link('enc.r', 'tgt.l', { kind: 'ema' });

  const strip = c.strip('e', LEFT, ROW.strips, 'x p x x p x');
  c.link('enc.b', 'e#0.t', { head: false });
  c.text(LEFT + 18, ROW.strips + 34, ['only the patches', 'it was shown'], {
    tone: 'bright',
  });

  const pred = strip.y + strip.h + 18;
  c.net('pred', 34, pred, 128, 42, {
    role: 'trained',
    label: 'predictor',
    sub: predictor,
  });
  c.link('e.b', 'pred.t');
  const out = pred + 60;
  c.strip('o', LEFT, out, scored);
  c.strip('t', RIGHT, out, 'p p p p p p');
  c.link('pred.b', 'o#0.t', { head: false });
  c.link('tgt.b', 't#0.t', { kind: 'target', head: false });

  const mid = out + 39;
  const hit = [...scored.replace(/\s+/g, '')].flatMap((ch, k) =>
    ch === 'P' ? [k] : [],
  );
  c.loss('l1', 180, mid, 'L1', 'feature to feature', { w: 112 });
  c.link(c.comb('o', hit, 'r', { at: mid }), 'l1.l', { kind: 'loss' });
  c.link(c.comb('t', hit, 'l', { kind: 'aim', at: mid }), 'l1.r', {
    kind: 'aim',
  });
  return out + 81;
}

export default function vjepa2() {
  const c = new Card({
    id: 'vjepa2',
    title: 'V-JEPA 2',
    meta: 'ViT-L/16 · Meta, 2025',
    h: 676,
    alt:
      'One stage. A clip of 16 frames is cut into small tubes of 2 frames by 16 by 16 pixels. Most of them are hidden, ' +
      'in blocks that run through the whole clip. The encoder sees only the visible ones. A small predictor takes its ' +
      'output and predicts the features at the hidden places. The targets are the features that a target encoder, a ' +
      'moving average of the encoder, gives for the whole clip. The loss is the absolute error at the hidden places ' +
      'only. The target encoder is the released model.',
  });

  c.stage(
    ROW.heading,
    null,
    'Predicting the hidden parts of a clip, as features',
  );
  const end = jepa(c, {
    sample: 'one clip, or an image shown as a still clip',
    seen: ['a few patches, the same', 'ones in every frame'],
    encoder: 'ViT-L/16',
    target: 'ViT-L/16',
    kept: true,
    predictor: '12 blocks, width 384',
    scored: 'P p P P p P',
  });
  c.text(
    180,
    end + 22,
    ['The loss lands only where the encoder saw nothing.'],
    { anchor: 'middle' },
  );

  c.facts([
    ['data', '22M videos, over a million hours, and 1M images'],
    [
      'input',
      ['16 frames at 256 px, later 64; tubes of', '2 frames × 16 × 16 px'],
    ],
    ['encoder', ['24 blocks, width 1024, rotary positions,', 'no class token']],
  ]);
  return c;
}
