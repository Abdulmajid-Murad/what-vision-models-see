import { Card } from '../kit.mjs';
import { LEFT, RIGHT, ROW, distil, views } from './shared.mjs';

export default function dinov2() {
  const c = new Card({
    id: 'dinov2',
    title: 'DINOv2',
    meta: 'ViT-L/14 with registers · Meta, 2023',
    h: 728,
    alt:
      'Two stages. First a ViT-g student and a teacher that is a moving average of the student see crops of one image: ' +
      'the student two large crops with some patches masked and eight small crops, the teacher the two large crops unmasked. ' +
      'The DINO loss matches the class token of the student to that of the teacher on another crop, the iBOT loss matches the ' +
      'masked patch tokens of the student to the same patches of the teacher, both as cross-entropy over prototypes, and a ' +
      'KoLeo term spreads the class tokens of the student. Second, a ViT-L student is trained with the same losses against ' +
      'the frozen ViT-g, with nothing masked, and a moving average of that student is the released model.',
  });

  c.stage(ROW.heading, 1, 'A ViT-g learns from a slow copy of itself');
  views(c);
  c.pictos('sv', LEFT, ROW.pictos, [
    { cells: '.mm.' + '.mm.' + '....' + '...m', times: '×2' },
    { cols: 2, times: '×8' },
  ]);
  c.pictos('tv', RIGHT, ROW.pictos, [{ times: '×2' }]);
  c.text(
    LEFT,
    ROW.viewsText,
    [
      '2 large crops (224 px),',
      'some patches masked,',
      'and 8 small crops (98 px)',
    ],
    { anchor: 'middle' },
  );
  c.text(RIGHT, ROW.viewsText, ['the 2 large crops,', 'nothing masked'], {
    anchor: 'middle',
  });

  c.net('student', 34, ROW.nets, 128, 46, {
    role: 'trained',
    label: 'student',
    sub: 'ViT-g/14',
  });
  c.net('teacher', 198, ROW.nets, 128, 46, {
    role: 'ema',
    label: 'teacher',
    sub: 'ViT-g/14',
  });
  c.link([LEFT, ROW.nets - 15], 'student.t');
  c.link([RIGHT, ROW.nets - 15], 'teacher.t', { kind: 'target' });
  c.link('student.r', 'teacher.l', { kind: 'ema' });

  c.strip('s', LEFT, ROW.strips, 'C r r p M p M M p');
  c.strip('t', RIGHT, ROW.strips, 'c r r p p p p p p');
  c.link('student.b', 's#0.t', { head: false });
  c.link('teacher.b', 't#0.t', { head: false, kind: 'target' });

  const first = ROW.strips + 5.5;
  c.loss('dino', 180, first, 'DINO', 'cross-entropy');
  c.link('s#0.r', 'dino.l', { kind: 'loss' });
  c.link('t#0.l', 'dino.r', { kind: 'aim' });
  c.loss('koleo', 50, first, 'KoLeo');
  c.link('s#0.l', 'koleo.r', { kind: 'loss' });

  const mid = first + 6 * 14 - 7;
  c.loss('ibot', 180, mid, 'iBOT', 'cross-entropy');
  c.link(c.comb('s', [4, 6, 7], 'r', { at: mid }), 'ibot.l', { kind: 'loss' });
  c.link(c.comb('t', [4, 6, 7], 'l', { kind: 'aim', at: mid }), 'ibot.r', {
    kind: 'aim',
  });

  c.text(
    180,
    ROW.strips + 146,
    [
      'MLP heads score each token against 131k prototypes.',
      'The teacher’s scores are balanced over the batch.',
    ],
    {
      anchor: 'middle',
    },
  );

  distil(c, ROW.strips + 172, 2, 'The ViT-L is distilled from it', {
    student: 'ViT-L/14',
    teacher: 'ViT-g/14',
    loss: ['same losses', 'nothing', 'masked'],
  });

  c.facts([
    ['data', '142M web images, picked to resemble curated sets'],
    ['input', '224 px crops, later 518 px; 14 px patches'],
    [
      'encoder',
      [
        '24 blocks, width 1024, learned positions,',
        '1 class and 4 register tokens',
      ],
    ],
  ]);
  return c;
}
