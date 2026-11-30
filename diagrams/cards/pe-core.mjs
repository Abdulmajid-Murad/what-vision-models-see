import { Card } from '../kit.mjs';
import { LEFT, PAIR, ROW, pair } from './shared.mjs';

export default function peCore() {
  const c = new Card({
    id: 'pe-core',
    title: 'PE-Core',
    meta: 'ViT-L/14 · Meta, 2025',
    h: 750,
    alt:
      'Three stages. First, an image encoder and a text encoder are trained with a contrastive loss between a summary of ' +
      'the image, pooled by attention over all its tokens, and the end token of the caption. On a sixteenth of the batch a ' +
      'copy of the image with 40% of its patches masked goes through the encoder as well, and a cosine loss makes its ' +
      'tokens at the masked places match those of the pass that saw the whole image. Second, the pair ' +
      'of encoders is distilled from the larger PE-Core G, by matching which images and captions of a batch the teacher ' +
      'finds alike. Third, it is fine-tuned on video: 8 frames are encoded one by one, their summaries averaged and ' +
      'matched to the caption of the clip.',
  });

  c.stage(ROW.heading, 1, 'Matching images to their captions');
  pair(c, { label: 'an image and its alt-text' });
  c.net('image', 34, PAIR.nets, 128, 46, {
    role: 'trained',
    label: 'image encoder',
    sub: 'ViT-L/14',
    kept: true,
  });
  c.net('text', 198, PAIR.nets, 128, 46, {
    role: 'trained',
    label: 'text encoder',
    sub: '24 blocks',
  });
  c.link('img.b', 'image.t');
  c.link('cap.b', 'text.t');

  c.strip('i', LEFT, PAIR.strips, 'c p p p p p p');
  c.strip('w', 308, PAIR.strips, 'w w w w w W');
  c.link('image.b', 'i#0.t', { head: false });
  c.link('text.b@0.86', 'w#0.t', { head: false });
  const mid = PAIR.strips + 26.5;
  c.strip('ip', 120, mid, 'C', { dir: 'h' });
  c.link(
    c.comb('i', [0, 1, 2, 3, 4, 5, 6], 'r', { kind: 'flow', at: mid }),
    'ip.l',
    { head: false },
  );
  c.text(130, mid - 13, 'pooled', { anchor: 'middle', kind: 'sub' });
  c.loss('con', 200, mid, 'contrastive', 'softmax over batch', { w: 112 });
  c.link('ip.r', 'con.l', { kind: 'loss' });
  c.link('w#5.l', 'con.b@0.9', { kind: 'loss', route: 'hv' });

  // The mask regulariser: a second pass over a few images of the batch.
  const copy = PAIR.strips + 132;
  const plain = copy + 44;
  c.text(34, copy - 18, 'and, on a sixteenth of the batch:', {});
  c.strip('mk', 150, copy, 'c p M p M M p', { dir: 'h' });
  c.strip('pl', 150, plain, 'c p p p p p p', { dir: 'h' });
  c.text(140, copy + 3.6, 'a copy, 40% masked', { anchor: 'end' });
  c.text(140, plain + 3.6, 'the image as it is', { anchor: 'end' });
  for (const k of [2, 4, 5]) {
    c.link(`mk#${k}.b`, `pl#${k}.t`, { kind: 'aim', head: false });
  }
  c.loss('reg', 296, copy + 22, 'cosine', null, { w: 62 });
  c.link('mk.r', 'reg.t@0.3', { kind: 'loss', route: 'hv' });
  c.link('pl.r', 'reg.b@0.3', { kind: 'aim', route: 'hv' });

  const two = PAIR.strips + 198;
  c.stage(two, 2, 'Distilled from the larger PE-Core G');
  const top = two + 40;
  c.net('s2', 18, top, 104, 46, {
    role: 'trained',
    label: 'both encoders',
    sub: 'from step 1',
  });
  c.net('t2', 238, top, 104, 46, {
    role: 'frozen',
    label: 'PE-Core G',
    sub: 'both encoders',
  });
  c.loss('l2', 180, top + 23, 'KL', ['which pairs', 'are alike'], { w: 88 });
  c.link('s2.r', 'l2.l', { kind: 'loss' });
  c.link('t2.l', 'l2.r', { kind: 'aim' });

  const three = top + 62;
  c.stage(three, 3, 'Fine-tuned on video');
  c.text(
    180,
    three + 46,
    [
      '8 frames of a clip are encoded one by one. Their',
      'summaries are averaged and matched to the caption',
      'of the clip, with the contrastive loss of step 1.',
    ],
    { anchor: 'middle' },
  );

  c.facts([
    [
      'data',
      [
        '5.4B image–text pairs, then 22M videos',
        'with captions written by a model',
      ],
    ],
    ['input', '98 px growing to 336 px; 14 px patches'],
    [
      'encoder',
      ['24 blocks, width 1024, learned and rotary', 'positions, 1 class token'],
    ],
  ]);
  return c;
}
