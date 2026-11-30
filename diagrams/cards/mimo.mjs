import { Card } from '../kit.mjs';
import { LEFT, RIGHT, PAIR, ROW, pair } from './shared.mjs';

/**
 * The part MiMo-V2.5 and Inkling 2 Small share: a vision encoder turns the
 * image into tokens, a language model reads them and then the text, and the
 * only loss is on the next word. `merge` adds the step that folds four tokens
 * into one. `dy` moves the block down, for a card that has a stage above it.
 * Returns the y at which the block ends.
 */
export function eyes(c, { tower, tokens, merge, model, beside, dy = 0 }) {
  pair(c, {
    label: 'an image and text about it',
    quote: '“the sign says stop”',
    dy,
  });
  const strips = PAIR.strips + dy;
  c.net('tower', 34, PAIR.nets + dy, 128, 46, {
    role: 'trained',
    kept: true,
    ...tower,
  });
  c.link('img.b', 'tower.t');
  c.strip('i', LEFT, strips, tokens);
  c.link('tower.b', 'i#0.t', { head: false });
  c.text(LEFT + 18, strips + 30, beside, { tone: 'bright' });

  const llm = strips + 158;
  c.net('llm', 34, llm, 292, 52, {
    role: 'trained',
    label: 'language model',
    sub: [
      'reads the image tokens, then the text;',
      'each position sees only what came before',
    ],
    ...model,
  });
  if (merge) {
    c.op('merge', LEFT, llm - 24, merge, { w: 96 });
    c.link('i.b', 'merge.t');
    c.link('merge.b', 'llm.t@0.219', { head: false });
  } else {
    c.link('i.b', 'llm.t@0.219');
  }
  c.link('cap.b', 'llm.t@0.781', { route: 'v' });
  c.text(RIGHT + 8, strips + 30, ['the words'], {});

  const out = llm + 74;
  const next = out + 34;
  c.strip('ow', 214, out, 'W W W W W', { dir: 'h' });
  c.strip('tw', 228, next, 'w w w w w', { dir: 'h' });
  c.link('llm.b@0.781', [RIGHT, out - 6.5], { head: false });
  for (let k = 0; k < 5; k += 1)
    c.link(`ow#${k}.b`, `tw#${k}.t`, { kind: 'aim', route: 'v', head: false });
  c.loss('txt', RIGHT + 7, next + 32, 'cross-entropy', null, { w: 100 });
  c.link('tw.b', 'txt.t', { kind: 'aim', head: false });
  c.text(RIGHT + 7, next + 60, 'to the next word', { anchor: 'middle' });
  c.text(LEFT, out + 20, ['no loss at the', 'image tokens'], {
    anchor: 'middle',
    tone: 'bright',
  });
  return next + 68;
}

export default function mimo() {
  const c = new Card({
    id: 'mimo',
    title: 'MiMo-V2.5',
    meta: 'vision tower · Xiaomi, 2026',
    h: 786,
    alt:
      'Two stages. First the vision tower is trained from scratch as the eyes of a small language model: the tower turns ' +
      'an image into patch tokens, every 2 by 2 of them are merged into one, and the language model reads the merged ' +
      'tokens and then the text and predicts the next word. The only loss is the cross-entropy on that word; none lands on ' +
      'the image tokens. Xiaomi describes this step for the successor of the model. Second, the tower is joined to the ' +
      'full 310-billion-parameter model, which is trained on images, video and sound, then fine-tuned and ' +
      'trained further by reinforcement learning.',
  });

  c.stage(ROW.heading, 1, 'Learning as the eyes of a small language model');
  const end = eyes(c, {
    tower: { label: 'vision tower', sub: '28 blocks, windowed' },
    tokens: 'p p p p . p p p p',
    merge: 'merge 2 × 2',
    model: {
      sub: [
        'a small one; reads the image tokens, then the',
        'text, each position seeing only what came before',
      ],
    },
    beside: ['one token for every', '16 px patch'],
  });

  c.stage(end + 6, 2, 'Then it joins the full model');
  c.text(
    180,
    end + 50,
    [
      'The projector is warmed up and the 310B-parameter model is',
      'trained on images, video and sound, then fine-tuned and',
      'trained by reinforcement learning. Step 1 is as Xiaomi',
      'describes it for the successor, V2.6.',
    ],
    { anchor: 'middle' },
  );

  c.facts([
    ['data', 'captions, documents, screens, video; sizes not given'],
    ['input', '16 px patches over 2 frames, any image size'],
    [
      'encoder',
      [
        '28 blocks, width 1280, rotary positions; all but',
        '4 blocks attend within a sliding window',
      ],
    ],
  ]);
  return c;
}
