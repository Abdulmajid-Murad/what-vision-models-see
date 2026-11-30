import { Card } from '../kit.mjs';
import { LEFT, RIGHT, ROW } from './shared.mjs';

const COLUMNS = [66, 180, 294];

/**
 * The part C-RADIOv4 and DUNE share: one student, and under its tokens three
 * heads, three losses and three frozen teachers, side by side.
 * `teachers` is a list of { label, sub, loss, what }.
 */
export function students(c, { seen, student, tokens, head, teachers }) {
  c.text(180, ROW.viewsLabel, seen, { anchor: 'middle' });
  c.grid('img', LEFT - 14.1, 122, { cell: 6, gap: 1.4 });
  c.net('student', 34, 170, 128, 46, {
    role: 'trained',
    label: 'student',
    sub: student,
    kept: true,
  });
  c.link('img.b', 'student.t');

  const strip = c.strip('s', 40, 240, tokens, { dir: 'h' });
  c.link('student.b', [LEFT, 234.5], { head: false });
  const trunk = strip.x + strip.w / 2;
  teachers.forEach((teacher, k) => {
    const x = COLUMNS[k];
    c.op(`h${k}`, x, 285, head, { w: 84 });
    c.link([trunk, 245.5], `h${k}.t`, { route: 'vhv', mid: 261 });
    c.loss(`l${k}`, x, 328, teacher.loss, teacher.what, { w: 96 });
    c.link(`h${k}.b`, `l${k}.t`, { kind: 'loss' });
    c.net(`t${k}`, x - 48, 372, 96, 46, {
      role: 'frozen',
      label: teacher.label,
      sub: teacher.sub,
    });
    c.link(`t${k}.t`, `l${k}.b`, { kind: 'aim' });
  });
  return 418;
}

export default function cradio() {
  const c = new Card({
    id: 'cradio',
    title: 'C-RADIOv4',
    meta: 'So400m/16 · NVIDIA, 2026',
    h: 580,
    alt:
      'One stage. A student encoder has no objective of its own. Its tokens pass through three small heads, one for each ' +
      'of three frozen teachers: SigLIP 2, DINOv3 and the image encoder of SAM 3. For SigLIP 2 and DINOv3 a class token of ' +
      'the student is matched to the summary of the teacher by its angle, and the patch tokens to the patch features of ' +
      'the teacher by squared error. For SAM 3 only the patch tokens are matched. The student is also held, by squared ' +
      'error, to a moving average of itself that sees a shifted crop. The student is the released model, without the heads.',
  });

  c.stage(ROW.heading, null, 'One student copies three teachers');
  const end = students(c, {
    seen: 'one image, cropped a little differently for each network',
    student: 'So400m/16',
    tokens: 'C C c . r r . P P P P P',
    head: 'head',
    teachers: [
      {
        label: 'SigLIP 2',
        sub: 'g/16, 1.2B',
        loss: 'angle, L2',
        what: ['summary,', 'patches'],
      },
      {
        label: 'DINOv3',
        sub: 'ViT-7B/16',
        loss: 'angle, L2',
        what: ['class token,', 'patches'],
      },
      {
        label: 'SAM 3',
        sub: 'its encoder',
        loss: 'L2',
        what: ['patches', 'only'],
      },
    ],
  });

  c.net('ema', 198, 170, 128, 46, { role: 'ema', label: 'its slow copy' });
  c.link('student.r', 'ema.l', { kind: 'ema' });
  c.loss('mesa', RIGHT, 240, 'L2', 'patches', { w: 72 });
  c.link('s.r', 'mesa.l', { kind: 'loss' });
  c.link('ema.b', 'mesa.t', { kind: 'aim' });

  c.text(
    180,
    end + 22,
    [
      'A class token of its own answers to each teacher. The heads',
      'are small MLPs; the one for SigLIP 2’s patches also attends.',
      'Training switches between sizes from 128 to 1,152 px.',
    ],
    { anchor: 'middle' },
  );

  c.facts([
    ['data', '700M images, no labels or captions'],
    ['input', '128 to 1,152 px, 16 px patches'],
    [
      'encoder',
      [
        '27 blocks, width 1152, learned positions,',
        '3 class and 7 register tokens',
      ],
    ],
  ]);
  return c;
}
