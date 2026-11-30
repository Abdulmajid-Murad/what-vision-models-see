import { Card } from '../kit.mjs';
import { LEFT, RIGHT, PAIR, ROW, pair } from './shared.mjs';

export default function siglip2() {
  const c = new Card({
    id: 'siglip2',
    title: 'SigLIP 2',
    meta: 'So400m/16, NaFlex · Google DeepMind, 2025',
    h: 818,
    alt:
      'Three stages. First, an image encoder and a text encoder are trained with a sigmoid loss that decides, for every ' +
      'pair of image and text in a batch, whether they belong together; the image is summarized by attention pooling over ' +
      'its patch tokens and the text by its last token. ' +
      'A decoder that attends to the patch tokens is trained to write the caption, the box of a phrase ' +
      'and the phrase of a box. Second, from 80% of training, a moving-average copy of the image encoder is added as a ' +
      'teacher: the summary of small crops must match the teacher’s summary of the whole image, and masked patch tokens ' +
      'must match the teacher’s patches. Third, the NaFlex checkpoint used here continues from 90% with images in their ' +
      'own aspect ratio and with the first two losses only.',
  });

  c.stage(ROW.heading, 1, 'Matching images to captions, and describing them');
  pair(c, { label: 'an image and its alt-text' });
  c.net('image', 34, PAIR.nets, 128, 46, {
    role: 'trained',
    label: 'image encoder',
    sub: 'So400m/16',
    kept: true,
  });
  c.net('text', 198, PAIR.nets, 128, 46, {
    role: 'trained',
    label: 'text encoder',
    sub: 'So400m',
  });
  c.link('img.b', 'image.t');
  c.link('cap.b', 'text.t');

  c.strip('i', 52, PAIR.strips, 'p p p p p p');
  c.strip('w', 308, PAIR.strips, 'w w w w w W');
  c.link('image.b@0.14', 'i#0.t', { head: false });
  c.link('text.b@0.86', 'w#0.t', { head: false });
  const mid = PAIR.strips + 40.5;
  const every = [0, 1, 2, 3, 4, 5];
  c.strip('ip', 76, mid, 'C', { dir: 'h' });
  c.link(c.comb('i', every, 'r', { kind: 'flow', at: mid }), 'ip.l', {
    head: false,
  });
  c.loss('sig', 180, mid, 'sigmoid', 'pair by pair');
  c.link('ip.r', 'sig.l', { kind: 'loss' });
  c.link('w#5.l', 'sig.b@0.86', { kind: 'loss', route: 'hv' });
  c.text(86, mid - 13, 'pooled', { anchor: 'middle', kind: 'sub' });

  const dec = PAIR.strips + 102;
  c.net('dec', 34, dec, 128, 42, {
    role: 'trained',
    label: 'decoder',
    sub: 'attends to patches',
  });
  c.link('i.b', 'dec.t@0.14');
  c.loss('cap2', 240, dec + 21, 'captioning', 'cross-entropy', { w: 92 });
  c.link('dec.r', 'cap2.l', { kind: 'loss' });
  c.link('w.b', 'cap2.r', { kind: 'aim', route: 'vh' });
  c.text(
    180,
    dec + 62,
    ['It writes the caption, the box of a phrase,', 'and the phrase of a box.'],
    { anchor: 'middle' },
  );

  const two = dec + 86;
  c.stage(two, 2, 'From 80% of training, a slow copy teaches too');
  c.text(
    LEFT,
    two + 44,
    ['8 small crops, and a view', 'with half its patches masked'],
    { anchor: 'middle' },
  );
  c.text(RIGHT, two + 44, ['the whole image'], { anchor: 'middle' });
  const nets = two + 68;
  c.net('stu', 34, nets, 128, 40, {
    role: 'trained',
    label: 'image encoder',
    sub: 'the same one',
  });
  c.net('tea', 198, nets, 128, 40, { role: 'ema', label: 'its slow copy' });
  c.link([RIGHT, nets - 23], 'tea.t', { kind: 'target' });
  c.link('stu.r', 'tea.l', { kind: 'ema' });
  const strips = nets + 58;
  c.strip('s', LEFT, strips, 'C M p M p');
  c.strip('t', RIGHT, strips, 'c p p p p');
  c.link('stu.b', 's#0.t', { head: false });
  c.link('tea.b', 't#0.t', { head: false, kind: 'target' });
  c.loss('l2g', 180, strips + 5.5, 'crop to whole', null, { w: 96 });
  c.link('s#0.r', 'l2g.l', { kind: 'loss' });
  c.link('t#0.l', 'l2g.r', { kind: 'aim' });
  const low = strips + 40.5;
  c.loss('mim', 180, low, 'masked', 'cross-entropy', { w: 96 });
  c.link(c.comb('s', [1, 3], 'r', { at: low }), 'mim.l', { kind: 'loss' });
  c.link(c.comb('t', [1, 3], 'l', { kind: 'aim', at: low }), 'mim.r', {
    kind: 'aim',
  });

  const three = strips + 86;
  c.stage(three, 3, 'The NaFlex checkpoint: from 90%, without the copy');
  c.text(
    180,
    three + 46,
    [
      'Images keep their own shape, at 128 to 1,024 patches.',
      'Only the sigmoid and captioning losses go on.',
    ],
    {
      anchor: 'middle',
    },
  );

  c.facts([
    ['data', '10B web images with alt-text in 109 languages'],
    ['input', '256 px, then other sizes and shapes; 16 px patches'],
    [
      'encoder',
      [
        '27 blocks, width 1152, learned positions,',
        'no class token: attention pooling',
      ],
    ],
  ]);
  return c;
}
