import { Card } from '../kit.mjs';
import { LEFT, RIGHT, ROW, distil, views } from './shared.mjs';

export default function lingbot() {
  const c = new Card({
    id: 'lingbot',
    title: 'LingBot-Vision',
    meta: 'ViT-L/16 · Robbyant, 2026',
    h: 794,
    alt:
      'Two stages. First a ViT-g student learns from a moving-average teacher with the DINO loss on the class token, the ' +
      'iBOT loss on masked patch tokens and a KoLeo term. In addition the teacher has a boundary head that draws line ' +
      'segments. With corner points from a small frozen network, the segments are tested against the image, and the ones ' +
      'that pass are redrawn as targets. Every patch that such a segment crosses is added to the masked patches of the ' +
      'student, and for those patches a boundary loss asks the student to predict the segments. Second, a ViT-L student is ' +
      'trained with the same losses against the frozen ViT-g, and that student, or a moving average of it, is the ' +
      'released model: the paper does not say which. In the first stage a phase with the Gram loss of DINOv3 follows ' +
      'the losses drawn.',
  });

  c.stage(ROW.heading, 1, 'A ViT-g learns from a slow copy of itself');
  views(c);
  c.pictos('sv', LEFT, ROW.pictos, [
    {
      cells: '..mm' + '.mmm' + 'mm..' + 'm...',
      line: [
        [0.02, 0.98],
        [0.98, 0.02],
      ],
    },
    { cols: 2 },
  ]);
  c.pictos('tv', RIGHT, ROW.pictos, [
    {
      line: [
        [0.02, 0.98],
        [0.98, 0.02],
      ],
    },
  ]);
  c.text(
    LEFT,
    ROW.viewsText,
    [
      'large crops: random blocks',
      'and every patch on a',
      'boundary masked; small crops',
    ],
    {
      anchor: 'middle',
    },
  );
  c.text(RIGHT, ROW.viewsText, ['the large crops,', 'nothing masked'], {
    anchor: 'middle',
  });

  c.net('student', 34, ROW.nets, 128, 46, {
    role: 'trained',
    label: 'student',
    sub: 'ViT-g/16',
  });
  c.net('teacher', 198, ROW.nets, 128, 46, {
    role: 'ema',
    label: 'teacher',
    sub: 'ViT-g/16',
  });
  c.link([LEFT, ROW.nets - 15], 'student.t');
  c.link([RIGHT, ROW.nets - 15], 'teacher.t', { kind: 'target' });
  c.link('student.r', 'teacher.l', { kind: 'ema' });

  c.strip('s', LEFT, ROW.strips, 'C r r p M B M B p');
  c.strip('t', RIGHT, ROW.strips, 'c r r p p p p p p');
  c.link('student.b', 's#0.t', { head: false });
  c.link('teacher.b', 't#0.t', { head: false, kind: 'target' });

  const first = ROW.strips + 5.5;
  c.loss('dino', 180, first, 'DINO', 'cross-entropy');
  c.link('s#0.r', 'dino.l', { kind: 'loss' });
  c.link('t#0.l', 'dino.r', { kind: 'aim' });
  c.loss('koleo', 50, first, 'KoLeo');
  c.link('s#0.l', 'koleo.r', { kind: 'loss' });

  const mid = first + 5.5 * 14;
  c.loss('ibot', 180, mid, 'iBOT', 'cross-entropy');
  c.link(c.comb('s', [4, 5, 6, 7], 'r', { at: mid }), 'ibot.l', {
    kind: 'loss',
  });
  c.link(c.comb('t', [4, 5, 6, 7], 'l', { kind: 'aim', at: mid }), 'ibot.r', {
    kind: 'aim',
  });

  // The boundary branch, under the strips.
  const row = ROW.strips + 152;
  c.loss('bnd', 116, row, 'boundary', 'cross-entropy', { w: 92 });
  c.link(c.comb('s', [5, 7], 'l', { at: first + 7 * 14 }), 'bnd.t@0.2', {
    kind: 'loss',
    route: 'v',
  });
  c.op('segments', RIGHT, row, 'segments, tested', { w: 112 });
  c.link('t.b', 'segments.t', { kind: 'target' });
  c.link('segments.l', 'bnd.r', { kind: 'aim' });
  c.net('corners', 206, row + 28, 112, 34, {
    role: 'frozen',
    label: 'corner finder',
  });
  c.link('corners.t', 'segments.b', { kind: 'target', head: false });

  c.text(
    180,
    row + 82,
    [
      'The teacher’s boundary head draws line segments. Those',
      'that pass a test against the image become the targets,',
      'and decide which patches are always masked.',
      'A Gram phase as in DINOv3 follows.',
    ],
    { anchor: 'middle' },
  );

  const end = distil(c, row + 134, 2, 'The ViT-L is distilled from it', {
    student: 'ViT-L/16',
    teacher: 'ViT-g/16',
    loss: ['same losses', 'no Gram phase'],
    kept: 'student',
  });
  c.text(
    180,
    end + 20,
    'Released: the student or its average. The paper does not say which.',
    { anchor: 'middle' },
  );

  c.facts([
    ['data', '161M web images, picked to resemble curated sets'],
    ['input', '256 px crops, later 512 px; 16 px patches'],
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
