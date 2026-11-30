import { Card } from '../kit.mjs';
import { ROW } from './shared.mjs';
import { students } from './cradio.mjs';

export default function dune() {
  const c = new Card({
    id: 'dune',
    title: 'DUNE',
    meta: 'ViT-B/14 · NAVER LABS Europe, 2025',
    h: 566,
    alt:
      'One stage. A ViT-B student has no objective of its own. Its tokens pass through three projectors, each a single ' +
      'transformer block, one for each of three frozen ViT-L teachers: DINOv2, the 3D matching model MASt3R and the human ' +
      'pose model Multi-HMR. The outputs are matched to the tokens of the teacher with a cosine and a smooth L1 loss: the ' +
      'class token and the patch tokens for DINOv2, the patch tokens only for the other two. The student is the released ' +
      'model, without the projectors.',
  });

  c.stage(ROW.heading, null, 'One student copies three teachers');
  const end = students(c, {
    seen: 'one image, seen by all four networks',
    student: 'ViT-B/14',
    tokens: 'C . P P P P P',
    head: 'projector',
    teachers: [
      {
        label: 'DINOv2',
        sub: 'ViT-L/14',
        loss: 'cosine, L1',
        what: ['class token,', 'patches'],
      },
      {
        label: 'MASt3R',
        sub: '3D matching',
        loss: 'cosine, L1',
        what: ['patches', 'only'],
      },
      {
        label: 'Multi-HMR',
        sub: 'human pose',
        loss: 'cosine, L1',
        what: ['patches', 'only'],
      },
    ],
  });
  c.text(196, 196, [
    'The teachers are the',
    'encoders of three',
    'finished ViT-L models.',
  ]);

  c.text(
    180,
    end + 22,
    [
      'Each projector is one transformer block.',
      'Now and then a teacher is left out of a step.',
    ],
    { anchor: 'middle' },
  );

  c.facts([
    [
      'data',
      [
        '20.7M images from the teachers’ own',
        'training sets, annotations unused',
      ],
    ],
    ['input', '336 px, then 448 px; 14 px patches'],
    [
      'encoder',
      [
        '12 blocks, width 768, learned positions,',
        '1 class token, no registers',
      ],
    ],
  ]);
  return c;
}
