import { Card } from '../kit.mjs';
import { LEFT, RIGHT, PAIR, ROW } from './shared.mjs';

export default function deit3() {
  const c = new Card({
    id: 'deit3',
    title: 'DeiT III',
    meta: 'ViT-L/16 · Meta, 2022',
    h: 534,
    alt:
      'Two stages with the same wiring. An image goes through the encoder, a linear layer turns its class token into one ' +
      'score per class, and a cross-entropy loss compares the scores with the label of the image. No loss lands on the ' +
      'patch tokens. The first stage uses the roughly 14 million labeled images of ImageNet-21k at 224 pixels, the second the ' +
      '1.3 million images of ImageNet-1k at 384 pixels with a new linear layer.',
  });

  c.stage(ROW.heading, 1, 'Naming what is in the image');
  c.text(180, PAIR.label, 'an image and its label', { anchor: 'middle' });
  c.grid('img', LEFT - 14.1, PAIR.pictos, { cell: 6, gap: 1.4 });
  c.chip('label', 222, PAIR.pictos + 4, 80, 'retriever');

  c.net('enc', 34, PAIR.nets, 128, 46, {
    role: 'trained',
    label: 'encoder',
    sub: 'ViT-L/16',
    kept: true,
  });
  c.link('img.b', 'enc.t');
  c.strip('i', LEFT, PAIR.strips, 'C p p p p p p');
  c.link('enc.b', 'i#0.t', { head: false });

  const first = PAIR.strips + 5.5;
  c.op('lin', 144, first, 'linear', { w: 52 });
  c.link('i#0.r', 'lin.l', { kind: 'loss' });
  c.loss('ce', 240, first, 'cross-entropy', null, { w: 100 });
  c.link('lin.r', 'ce.l', { kind: 'loss' });
  c.link('label.b', 'ce.t@0.22', { kind: 'aim' });
  c.text(
    LEFT + 18,
    PAIR.strips + 50,
    ['no loss lands', 'on the patch tokens'],
    { tone: 'bright' },
  );
  c.text(RIGHT + 10, PAIR.strips + 36, ['one score', 'per class'], {
    anchor: 'middle',
  });

  const two = PAIR.strips + 112;
  c.stage(two, 2, 'Again, on a smaller set at a larger size');
  c.text(
    180,
    two + 46,
    [
      'The same encoder and loss with a new linear layer,',
      'on ImageNet-1k at 384 px.',
    ],
    { anchor: 'middle' },
  );

  c.facts([
    [
      'data',
      ['about 14M labeled images (ImageNet-21k),', 'then 1.3M (ImageNet-1k)'],
    ],
    ['input', '224 px, then 384 px; 16 px patches'],
    ['encoder', ['24 blocks, width 1024, learned positions,', '1 class token']],
  ]);
  return c;
}
