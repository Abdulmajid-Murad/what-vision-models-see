import { Card } from '../kit.mjs';
import { ROW, distil, views } from './shared.mjs';

// Three lanes: the Gram teacher, the student, the EMA teacher.
const GRAM = 66;
const MID = 180;
const EMA = 294;

export default function dinov3() {
  const c = new Card({
    id: 'dinov3',
    title: 'DINOv3',
    meta: 'ViT-L/16 · Meta, 2025',
    h: 728,
    alt:
      'Two stages. First a ViT-7B student learns from a moving-average teacher with the DINO loss on the class token, the ' +
      'iBOT loss on masked patch tokens and a KoLeo term, as in DINOv2. After one million steps a Gram loss is added: the ' +
      'similarities between all pairs of patch tokens of the student are held to those of a Gram teacher, an earlier copy ' +
      'of the teacher that sees the large crops at twice the size. Second, a ViT-L student is trained against the frozen ' +
      'ViT-7B with DINO, iBOT and KoLeo, without the Gram loss and with nothing masked, and a moving average of that ' +
      'student is the released model.',
  });

  c.stage(ROW.heading, 1, 'A ViT-7B learns from a slow copy of itself');
  views(c, { left: MID, right: EMA, extra: [GRAM] });
  c.pictos('gv', GRAM, ROW.pictos - 3, [
    { cols: 6, cell: 4.4, gap: 1.2, times: '×2' },
  ]);
  c.pictos('sv', MID, ROW.pictos, [
    { cells: '.mm.' + '.mm.' + '....' + '...m', times: '×2' },
    { cols: 2, times: '×8' },
  ]);
  c.pictos('tv', EMA, ROW.pictos, [{ times: '×2' }]);
  c.text(GRAM, ROW.viewsText, ['the 2 large crops', 'at twice the size'], {
    anchor: 'middle',
  });
  c.text(
    MID,
    ROW.viewsText,
    ['2 large crops (256 px),', 'patches masked,', '8 small (112 px)'],
    { anchor: 'middle' },
  );
  c.text(EMA, ROW.viewsText, ['the 2 large', 'crops as they are'], {
    anchor: 'middle',
  });

  c.net('gram', 18, ROW.nets, 96, 46, {
    role: 'frozen',
    label: 'Gram teacher',
    sub: 'earlier teacher',
  });
  c.net('student', 132, ROW.nets, 96, 46, {
    role: 'trained',
    label: 'student',
    sub: 'ViT-7B/16',
  });
  c.net('teacher', 246, ROW.nets, 96, 46, {
    role: 'ema',
    label: 'teacher',
    sub: 'ViT-7B/16',
  });
  c.link([GRAM, ROW.nets - 21], 'gram.t', { kind: 'target' });
  c.link([MID, ROW.nets - 9], 'student.t', { head: false });
  c.link([EMA, ROW.nets - 21], 'teacher.t', { kind: 'target' });
  c.link('student.r', 'teacher.l', { kind: 'ema' });

  c.strip('g', 44, ROW.strips, 'c r r p p p p p p');
  c.strip('s', MID, ROW.strips, 'C r r P M P M M P');
  c.strip('t', 316, ROW.strips, 'c r r p p p p p p');
  c.link('gram.b@0.27', 'g#0.t', { head: false, kind: 'target' });
  c.link('student.b', 's#0.t', { head: false });
  c.link('teacher.b@0.73', 't#0.t', { head: false, kind: 'target' });

  const first = ROW.strips + 5.5;
  c.loss('dino', 248, first, 'DINO', 'cross-entropy', { w: 84 });
  c.link('s#0.r', 'dino.l', { kind: 'loss' });
  c.link('t#0.l', 'dino.r', { kind: 'aim' });
  c.loss('koleo', 122, first, 'KoLeo');
  c.link('s#0.l', 'koleo.r', { kind: 'loss' });

  const mid = first + 6 * 14 - 7;
  c.loss('ibot', 248, mid, 'iBOT', 'cross-entropy', { w: 84 });
  c.link(c.comb('s', [4, 6, 7], 'r', { at: mid }), 'ibot.l', { kind: 'loss' });
  c.link(c.comb('t', [4, 6, 7], 'l', { kind: 'aim', at: mid }), 'ibot.r', {
    kind: 'aim',
  });

  c.loss('gramloss', 112, mid, 'Gram', 'L2', { w: 62 });
  c.link(c.comb('s', [3, 4, 5, 6, 7, 8], 'l', { at: mid }), 'gramloss.r', {
    kind: 'loss',
  });
  c.link(
    c.comb('g', [3, 4, 5, 6, 7, 8], 'r', { kind: 'aim', at: mid }),
    'gramloss.l',
    { kind: 'aim' },
  );

  c.text(
    180,
    ROW.strips + 146,
    [
      'Gram, added after 1M steps: the similarities between',
      'all pairs of patches are held to the earlier teacher’s.',
    ],
    { anchor: 'middle' },
  );

  distil(c, ROW.strips + 172, 2, 'The ViT-L is distilled from it', {
    student: 'ViT-L/16',
    teacher: 'ViT-7B/16',
    loss: ['DINO, iBOT', 'and KoLeo;', 'no Gram,', 'no masking'],
  });

  c.facts([
    ['data', '1.7B web images, picked by clustering, and public sets'],
    ['input', '256 px crops, later 512 and 768 px; 16 px patches'],
    [
      'encoder',
      [
        '24 blocks, width 1024, rotary positions,',
        '1 class and 4 register tokens',
      ],
    ],
  ]);
  return c;
}
