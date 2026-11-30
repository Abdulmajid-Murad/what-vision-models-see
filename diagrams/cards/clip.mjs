import { Card } from '../kit.mjs';
import { LEFT, RIGHT, PAIR, ROW, pair } from './shared.mjs';

export default function clip() {
  const c = new Card({
    id: 'clip',
    title: 'CLIP',
    meta: 'ViT-L/14 · OpenAI, 2021',
    h: 452,
    alt:
      'One stage. An image goes through an image encoder and its caption through a text encoder, both trained from ' +
      'scratch. The class token of the image and the end token of the caption are compared with a contrastive loss: among ' +
      'all images and captions of a batch, the ones that belong together should be the most alike. No loss lands on the ' +
      'patch tokens. The image encoder is the model used here.',
  });

  c.stage(ROW.heading, null, 'Matching images to their captions');
  pair(c);
  c.net('image', 34, PAIR.nets, 128, 46, {
    role: 'trained',
    label: 'image encoder',
    sub: 'ViT-L/14',
    kept: true,
  });
  c.net('text', 198, PAIR.nets, 128, 46, {
    role: 'trained',
    label: 'text encoder',
    sub: '12 blocks',
  });
  c.link('img.b', 'image.t');
  c.link('cap.b', 'text.t');

  c.strip('i', LEFT, PAIR.strips, 'C p p p p p p');
  c.strip('w', RIGHT, PAIR.strips, 'w w w w w W');
  c.link('image.b', 'i#0.t', { head: false });
  c.link('text.b', 'w#0.t', { head: false });

  c.loss('con', 180, PAIR.strips + 5.5, 'contrastive', 'softmax over batch');
  c.link('i#0.r', 'con.l', { kind: 'loss' });
  c.link('w#5.l', 'con.b@0.86', { kind: 'loss', route: 'hv' });
  c.text(
    LEFT + 18,
    PAIR.strips + 50,
    ['no loss lands', 'on the patch tokens'],
    { tone: 'bright' },
  );
  c.text(
    RIGHT - 16,
    PAIR.strips + 92,
    ['the end token', 'stands for the caption'],
    { anchor: 'end' },
  );

  c.facts([
    ['data', '400M image–text pairs from the web'],
    ['input', '224 px, then one pass at 336 px; 14 px patches'],
    ['encoder', ['24 blocks, width 1024, learned positions,', '1 class token']],
  ]);
  return c;
}
