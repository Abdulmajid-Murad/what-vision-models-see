import { Card } from '../kit.mjs';
import { LEFT, RIGHT, ROW, views } from './shared.mjs';

export default function franca() {
  const c = new Card({
    id: 'franca',
    title: 'Franca',
    meta: 'ViT-L/14 · valeo.ai, 2025',
    h: 724,
    alt:
      'One stage and an optional second. A ViT-L student and a teacher that is a moving average of the student see crops of ' +
      'one image: the student two large crops in which one block is kept and the rest is masked, and eight small crops; the ' +
      'teacher the two large crops unmasked. The DINO loss on the class token and the iBOT loss on masked patch tokens are ' +
      'each taken five times, on the first 64, 128, 256, 512 and all 1024 dimensions of a token, each with its own head. ' +
      'A KoLeo term spreads the class tokens. The teacher is the released model. Afterward the optional RASA head is ' +
      'fitted on the frozen model: a linear readout of the row and column of each patch is trained, and the plane it uses ' +
      'is removed from the patch tokens, ten times over.',
  });

  c.stage(ROW.heading, 1, 'A ViT-L learns from a slow copy of itself');
  views(c);
  c.pictos('sv', LEFT, ROW.pictos, [
    { cells: '..m.' + 'mmmm' + 'mmmm' + '..m.', times: '×2' },
    { cols: 2, times: '×8' },
  ]);
  c.pictos('tv', RIGHT, ROW.pictos, [{ times: '×2' }]);
  c.text(
    LEFT,
    ROW.viewsText,
    [
      '2 large crops (224 px): one',
      'block kept, the rest masked;',
      '8 small crops (98 px)',
    ],
    {
      anchor: 'middle',
    },
  );
  c.text(RIGHT, ROW.viewsText, ['the 2 large crops,', 'nothing masked'], {
    anchor: 'middle',
  });

  c.net('student', 34, ROW.nets, 128, 46, {
    role: 'trained',
    label: 'student',
    sub: 'ViT-L/14',
  });
  c.net('teacher', 198, ROW.nets, 128, 46, {
    role: 'ema',
    label: 'teacher',
    sub: 'ViT-L/14',
    kept: true,
  });
  c.link([LEFT, ROW.nets - 15], 'student.t');
  c.link([RIGHT, ROW.nets - 15], 'teacher.t', { kind: 'target' });
  c.link('student.r', 'teacher.l', { kind: 'ema' });

  c.strip('s', LEFT, ROW.strips, 'C .... M M p M p M');
  c.strip('t', RIGHT, ROW.strips, 'c .... p p p p p p');
  c.link('student.b', 's#0.t', { head: false });
  c.link('teacher.b', 't#0.t', { head: false, kind: 'target' });

  const first = ROW.strips + 5.5;
  c.loss('dino', 180, first, 'DINO', 'cross-entropy ×5');
  c.link('s#0.r', 'dino.l', { kind: 'loss' });
  c.link('t#0.l', 'dino.r', { kind: 'aim' });
  c.loss('koleo', 50, first, 'KoLeo');
  c.link('s#0.l', 'koleo.r', { kind: 'loss' });

  const mid = first + 6 * 14 - 7;
  c.loss('ibot', 180, mid, 'iBOT', 'cross-entropy ×5');
  c.link(c.comb('s', [1, 2, 4, 6], 'r', { at: mid }), 'ibot.l', {
    kind: 'loss',
  });
  c.link(c.comb('t', [1, 2, 4, 6], 'l', { kind: 'aim', at: mid }), 'ibot.r', {
    kind: 'aim',
  });

  c.nest(34, ROW.strips + 136, 64);
  c.text(108, ROW.strips + 143, [
    '×5: on the first 64, 128, 256, 512 and all',
    '1024 numbers of a token, each slice with',
    'its own head and its own prototypes.',
  ]);

  const y = ROW.strips + 184;
  c.stage(y, 2, 'Optional: RASA removes position afterward');
  c.net('frozen', 18, y + 40, 104, 46, {
    role: 'frozen',
    label: 'teacher',
    sub: 'from step 1',
  });
  c.strip('p', 140, y + 63, 'P P P P P P', { dir: 'h' });
  c.link('frozen.r', 'p#0.l', { head: false, kind: 'target' });
  c.loss('pos', 289, y + 63, 'position', ['linear readout', 'of row, column'], {
    w: 106,
  });
  c.link('p#5.r', 'pos.l', { kind: 'loss' });
  c.text(
    180,
    y + 108,
    [
      'The plane that the readout uses is removed from',
      'the patch tokens. Ten rounds, kept as a separate head.',
    ],
    {
      anchor: 'middle',
    },
  );

  c.facts([
    ['data', '600M web images, filtered only for safety'],
    ['input', '224 px crops, later 364 and 518 px; 14 px patches'],
    [
      'encoder',
      [
        '24 blocks, width 1024, learned positions,',
        '1 class token, no registers',
      ],
    ],
  ]);
  return c;
}
