import { Card } from '../kit.mjs';
import { ROW } from './shared.mjs';
import { eyes } from './mimo.mjs';

export default function inkling2() {
  const c = new Card({
    id: 'inkling2',
    title: 'Inkling 2 Small',
    meta: 'vision encoder · Thinking Machines, 2026',
    h: 960,
    alt:
      'Three stages. First, Meta trains PE-Core L: an image encoder and a text encoder, with a contrastive loss between ' +
      'images and their captions. Second, Meta drops the last of its 24 blocks, connects the rest to the language model ' +
      'Llama 3.2 3B and trains both to predict the next word of text about the image, on 70 million images, documents ' +
      'and videos. The result is PE-Lang L. Third, Thinking Machines gives that encoder patches of 20 pixels instead of ' +
      '14, merges every 2 by 2 of its patch tokens into one, and makes it the vision encoder of Inkling 2 Small, a ' +
      'language model of 594 billion parameters, which reads the image tokens and then the text. The loss drawn is the ' +
      'cross-entropy on the next word, the usual one for such a model; none lands on the image tokens. Thinking Machines ' +
      'says only that the encoder is based on Perception Encoder. Its weights are close to those of PE-Lang L but not ' +
      'the same, so it was trained further; when, and with which loss, is not published.',
  });

  c.stage(ROW.heading, 1, 'Meta: PE-Core L, images matched to captions');
  const top = ROW.heading + 40;
  c.net('pi', 18, top, 104, 46, {
    role: 'trained',
    label: 'image encoder',
    sub: 'ViT-L/14',
  });
  c.net('pt', 238, top, 104, 46, { role: 'trained', label: 'text encoder' });
  c.loss('pc', 180, top + 23, 'contrastive', ['images and', 'captions'], {
    w: 88,
  });
  c.link('pi.r', 'pc.l', { kind: 'loss' });
  c.link('pt.l', 'pc.r', { kind: 'loss' });

  const two = top + 62;
  c.stage(two, 2, 'Meta: PE-Lang L, the eyes of a small model');
  const row = two + 40;
  c.net('le', 18, row, 100, 46, {
    role: 'trained',
    label: 'image encoder',
    sub: '23 of 24 blocks',
  });
  c.net('ll', 136, row, 100, 46, {
    role: 'trained',
    label: 'Llama 3.2 3B',
    sub: 'language model',
  });
  c.loss('lw', 292, row + 23, 'cross-entropy', ['next word'], { w: 100 });
  c.link('le.r', 'll.l');
  c.link('ll.r', 'lw.l', { kind: 'loss' });

  const three = row + 62;
  c.stage(three, 3, 'Thinking Machines: the eyes of Inkling 2');
  const end = eyes(c, {
    dy: three - ROW.heading,
    tower: { label: 'vision encoder', sub: 'from step 2' },
    tokens: 'p p p p . p p p p',
    merge: 'merge 2 × 2',
    model: {
      sub: [
        '594B parameters; reads the image tokens, then the',
        'text, each position seeing only what came before',
      ],
    },
    beside: ['one token for every', '20 px patch'],
  });
  c.text(
    180,
    end + 16,
    [
      'Thinking Machines says only that the encoder is based',
      'on Perception Encoder. Its weights are close to PE-Lang',
      'L’s and not the same, so it was trained further. When,',
      'and with which loss, is not published.',
    ],
    { anchor: 'middle' },
  );

  c.facts([
    [
      'data',
      [
        'PE: 5.4B image–text pairs, then 70M samples;',
        'Inkling 2: 12T tokens of text, code and images',
      ],
    ],
    ['input', '20 px patches, any image size'],
    [
      'encoder',
      [
        '23 blocks, width 1024, learned and rotary',
        'positions, 1 class token, no final norm',
      ],
    ],
  ]);
  return c;
}
