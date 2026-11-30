import { Card } from '../kit.mjs';
import { LEFT, RIGHT, PAIR, ROW, pair } from './shared.mjs';

export default function aimv2() {
  const c = new Card({
    id: 'aimv2',
    title: 'AIMv2',
    meta: 'ViT-L/14, native resolution · Apple, 2024',
    h: 644,
    alt:
      'One stage. An image encoder turns the image into patch tokens. A decoder reads those tokens and then the words of ' +
      'the caption, from left to right, each position seeing only what came before. At the image positions past a random ' +
      'first stretch it predicts the pixels of the next patch, normalized patch by patch, with a squared error, and at ' +
      'every text position the next word, with cross-entropy. During training the encoder, too, lets a patch past that ' +
      'stretch see only the patches before it. ' +
      'There is no contrastive loss and no loss directly on the encoder. The encoder is the released model; the decoder is ' +
      'dropped.',
  });

  c.stage(ROW.heading, null, 'Predicting the next patch, then the next word');
  pair(c);
  c.net('image', 34, PAIR.nets, 128, 46, {
    role: 'trained',
    label: 'image encoder',
    sub: 'ViT-L/14',
    kept: true,
  });
  c.link('img.b', 'image.t');
  c.strip('i', LEFT, PAIR.strips, 'p p p p p p');
  c.link('image.b', 'i#0.t', { head: false });
  c.text(
    LEFT + 18,
    PAIR.strips + 30,
    [
      'no loss here. In training,',
      'patches after a random',
      'first stretch see only',
      'the patches before them',
    ],
    { tone: 'bright' },
  );

  const dec = PAIR.strips + 100;
  c.net('dec', 34, dec, 292, 52, {
    role: 'trained',
    label: 'decoder',
    sub: [
      'reads the patches, then the words;',
      'each position sees only what came before',
    ],
  });
  c.link('i.b', 'dec.t@0.219');
  c.link('cap.b', 'dec.t@0.781', { route: 'v' });
  c.text(RIGHT + 8, PAIR.strips + 30, ['the words of', 'the caption'], {});

  // Outputs, and under each row the input one step further on.
  const out = dec + 74;
  const next = out + 34;
  c.strip('op', 50, out, 'i I I I I', { dir: 'h' });
  c.strip('tp', 64, next, 'i i i i i', { dir: 'h' });
  c.strip('ow', 214, out, 'W W W W W', { dir: 'h' });
  c.strip('tw', 228, next, 'w w w w w', { dir: 'h' });
  c.link('dec.b@0.219', [LEFT, out - 6.5], { head: false });
  c.link('dec.b@0.781', [RIGHT, out - 6.5], { head: false });
  for (let k = 0; k < 5; k += 1) {
    c.link(`op#${k}.b`, `tp#${k}.t`, { kind: 'aim', route: 'v', head: false });
    c.link(`ow#${k}.b`, `tw#${k}.t`, { kind: 'aim', route: 'v', head: false });
  }
  c.loss('pix', LEFT + 7, next + 32, 'L2', null, { w: 40 });
  c.loss('txt', RIGHT + 7, next + 32, 'cross-entropy', null, { w: 100 });
  c.link('tp.b', 'pix.t', { kind: 'aim', head: false });
  c.link('tw.b', 'txt.t', { kind: 'aim', head: false });
  c.text(
    LEFT + 7,
    next + 60,
    ['to the pixels of the next patch,', 'past that first stretch'],
    { anchor: 'middle' },
  );
  c.text(RIGHT + 7, next + 60, 'to the next word', { anchor: 'middle' });

  c.facts([
    [
      'data',
      ['image–text pairs, a third of the captions', 'written by a model'],
    ],
    ['input', '224 px, then any shape up to 4,096 patches of 14 px'],
    [
      'encoder',
      ['24 blocks, width 1024, sine-cosine positions,', 'no class token'],
    ],
  ]);
  return c;
}
