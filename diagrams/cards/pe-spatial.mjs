import { Card } from '../kit.mjs';
import { ROW, distil, views } from './shared.mjs';

// Three lanes: the frozen starting copy, the student, SAM 2.1.
const SELF = 66;
const MID = 180;
const SAM = 294;

// An 8 by 8 picture with three of every four 2 by 2 blocks masked.
const BLOCKS = ['mm..mmmm', 'mmmmmm..', '..mmmmmm', 'mmmm..mm']
  .flatMap((row) => [row, row])
  .join('');

export default function peSpatial() {
  const c = new Card({
    id: 'pe-spatial',
    title: 'PE-Spatial',
    meta: 'ViT-L/14 · Meta, 2025',
    h: 664,
    alt:
      'Two stages. First the large PE-Core G is trained further, with most of its input masked, under two frozen teachers. ' +
      'Each of its last-layer tokens is pulled, by a cosine loss, to the token at layer 41 of its own frozen starting ' +
      'copy. And the similarities between all pairs of its tokens are matched, by a squared error, to the similarities ' +
      'between the masks that SAM 2.1 draws for a grid of points. The result is PE-Spatial G. Second, PE-Core L is trained ' +
      'further with PE-Spatial G as its only teacher, with the same two kinds of loss on its tokens. That model is the one ' +
      'used here.',
  });

  c.stage(ROW.heading, 1, 'PE-Core G is aligned to itself and to SAM');
  views(c, { label: 'one image', left: MID, right: SAM, extra: [SELF] });
  c.pictos('gv', SELF, ROW.pictos, [{}]);
  c.pictos('sv', MID, ROW.pictos - 2, [
    { cols: 8, cell: 3.4, gap: 0.8, cells: BLOCKS },
  ]);
  c.pictos('tv', SAM, ROW.pictos, [{}]);
  c.text(SELF, ROW.viewsText, ['all of it'], { anchor: 'middle' });
  c.text(MID, ROW.viewsText + 2, ['3 in 4 patches', 'masked'], {
    anchor: 'middle',
  });
  c.text(SAM, ROW.viewsText, ['all of it, with', 'a grid of points'], {
    anchor: 'middle',
  });

  c.net('self', 18, ROW.nets, 96, 46, {
    role: 'frozen',
    label: 'its own start',
    sub: 'PE-Core G',
  });
  c.net('student', 132, ROW.nets, 96, 46, {
    role: 'trained',
    label: 'student',
    sub: 'PE-Core G',
  });
  c.net('sam', 246, ROW.nets, 96, 46, {
    role: 'frozen',
    label: 'SAM 2.1',
    sub: 'draws masks',
  });
  c.link([SELF, ROW.nets - 33], 'self.t', { kind: 'target' });
  c.link([MID, ROW.nets - 19], 'student.t');
  c.link([SAM, ROW.nets - 19], 'sam.t', { kind: 'target' });
  c.link('self.r', 'student.l', { kind: 'init' });

  c.strip('g', 44, ROW.strips, 'p p p p p p');
  c.strip('s', MID, ROW.strips, 'M P M M M P');
  c.strip('m', 316, ROW.strips, 'p p p p p p');
  c.link('self.b@0.27', 'g#0.t', { head: false, kind: 'target' });
  c.link('student.b', 's#0.t', { head: false });
  c.link('sam.b@0.73', 'm#0.t', { head: false, kind: 'target' });
  c.text(58, ROW.strips + 8, 'layer 41', { kind: 'sub' });
  c.text(302, ROW.strips + 8, 'masks', { kind: 'sub', anchor: 'end' });

  const mid = ROW.strips + 47;
  const every = [0, 1, 2, 3, 4, 5];
  c.loss('cos', 112, mid, 'cosine', 'token to token', { w: 90 });
  c.link(c.comb('s', every, 'l', { at: mid }), 'cos.r', { kind: 'loss' });
  c.link(c.comb('g', every, 'r', { kind: 'aim', at: mid }), 'cos.l', {
    kind: 'aim',
  });
  c.loss('pw', 248, mid, 'L2', 'pair to pair', { w: 84 });
  c.link(c.comb('s', every, 'r', { at: mid }), 'pw.l', { kind: 'loss' });
  c.link(c.comb('m', every, 'l', { kind: 'aim', at: mid }), 'pw.r', {
    kind: 'aim',
  });

  c.text(
    180,
    ROW.strips + 106,
    [
      'Left: each token is pulled to layer 41 of the frozen copy.',
      'Right: how alike two tokens are must match how alike',
      'SAM’s masks are at the same two places.',
    ],
    { anchor: 'middle' },
  );

  distil(c, ROW.strips + 146, 2, 'PE-Core L is distilled from the result', {
    student: 'PE-Core L/14',
    teacher: 'PE-Spatial G',
    loss: ['same two', 'to its last', 'layer'],
    kept: 'student',
  });

  c.facts([
    ['data', 'images from PE-Core’s 5.4B pairs, captions unused'],
    ['input', '448 px, 14 px patches'],
    [
      'encoder',
      ['24 blocks, width 1024, learned and rotary', 'positions, 1 class token'],
    ],
  ]);
  return c;
}
