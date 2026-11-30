import { Card } from '../kit.mjs';
import { LEFT, RIGHT, ROW } from './shared.mjs';

export default function sam3() {
  const c = new Card({
    id: 'sam3',
    title: 'SAM 3',
    meta: 'image encoder · Meta, 2025',
    h: 878,
    alt:
      'Four stages, the middle two drawn as one. First, the image encoder and a text encoder are trained as a Perception Encoder, with a contrastive ' +
      'loss between images and their captions. Second, a detector is added and everything is trained together: the patch ' +
      'tokens of the image pass through a small convolutional neck, the detector mixes in the tokens of a phrase, and ' +
      'object queries read the result. For every query the model predicts whether it matches the phrase, a box and a mask, ' +
      'and a separate token predicts whether the phrase is present at all. These are compared with the masks and boxes ' +
      'annotated for that phrase. Last, a tracker for video is trained with the image encoder frozen.',
  });

  c.stage(ROW.heading, 1, 'First, a Perception Encoder');
  const top = ROW.heading + 40;
  c.net('pi', 18, top, 104, 46, {
    role: 'trained',
    label: 'image encoder',
    sub: 'ViT-L+/14',
  });
  c.net('pt', 238, top, 104, 46, { role: 'trained', label: 'text encoder' });
  c.loss('pc', 180, top + 23, 'contrastive', ['images and', 'captions'], {
    w: 88,
  });
  c.link('pi.r', 'pc.l', { kind: 'loss' });
  c.link('pt.l', 'pc.r', { kind: 'loss' });

  const two = top + 62;
  c.stage(two, 2, 'Then: find everything a phrase names');
  c.text(180, two + 44, 'an image, a phrase, and the masks it names', {
    anchor: 'middle',
  });
  c.grid('img', LEFT - 14.1, two + 58, { cell: 6, gap: 1.4 });
  c.caption('cap', 198, two + 61, 128, '“a yellow bus”');

  const nets = two + 110;
  c.net('image', 34, nets, 128, 46, {
    role: 'trained',
    label: 'image encoder',
    sub: 'from step 1',
    kept: true,
  });
  c.net('text', 198, nets, 128, 46, {
    role: 'trained',
    label: 'text encoder',
    sub: 'from step 1',
  });
  c.link('img.b', 'image.t');
  c.link('cap.b', 'text.t');

  const strips = nets + 64;
  c.strip('i', LEFT, strips, 'p p p p p');
  c.link('image.b', 'i#0.t', { head: false });
  c.text(LEFT + 18, strips + 28, ['I read here,', 'and after the neck'], {
    tone: 'bright',
  });
  const neck = strips + 90;
  c.op('neck', LEFT, neck, 'neck: convolutions', { w: 122 });
  c.link('i.b', 'neck.t');

  const det = neck + 26;
  c.net('det', 34, det, 292, 52, {
    role: 'trained',
    label: 'detector',
    sub: [
      'mixes the phrase into the image tokens;',
      '200 object queries then read them',
    ],
  });
  c.link('neck.b', 'det.t@0.219', { head: false });
  c.link('text.b', 'det.t@0.781');

  const out = det + 74;
  c.strip('q', 153, out, 'Q Q Q Q', { dir: 'h' });
  c.link('det.b', [180, out - 7], { head: false });
  c.text(214, out + 3.5, 'one query per object', {});
  const pills = out + 38;
  c.loss('cls', 68, pills, 'match?', 'yes or no', { w: 92 });
  c.loss('box', 180, pills, 'box', 'L1 and overlap', { w: 104 });
  c.loss('mask', 292, pills, 'mask', 'focal and Dice', { w: 100 });
  c.link('q.b', 'cls.t', { kind: 'loss', route: 'vhv', mid: out + 13 });
  c.link('q.b', 'box.t', { kind: 'loss' });
  c.link('q.b', 'mask.t', { kind: 'loss', route: 'vhv', mid: out + 13 });
  c.chip(
    'gt',
    60,
    pills + 34,
    240,
    'the masks and boxes drawn for that phrase',
  );
  c.link('gt.t@0.033', 'cls.b', { kind: 'aim', route: 'v' });
  c.link('gt.t', 'box.b', { kind: 'aim' });
  c.link('gt.t@0.967', 'mask.b', { kind: 'aim', route: 'v' });

  c.text(
    180,
    pills + 74,
    [
      'A second pass on the best data adds a token that says',
      'whether the phrase is there at all. Clicks and boxes',
      'are trained as prompts too.',
    ],
    { anchor: 'middle' },
  );

  const three = pills + 118;
  c.stage(three, 3, 'Last, a tracker for video');
  c.text(
    180,
    three + 46,
    [
      'It is trained on top of the image encoder,',
      'which is frozen from here on.',
    ],
    { anchor: 'middle' },
  );

  c.facts([
    [
      'data',
      [
        '5.4B image–text pairs; then 4M phrases with 52M',
        'checked masks, and 1.4B masks made by models',
      ],
    ],
    ['input', '1008 px, 14 px patches'],
    [
      'encoder',
      [
        '32 blocks, width 1024, learned and rotary',
        'positions; all but 4 blocks attend within',
        'windows of 24 × 24 patches',
      ],
    ],
  ]);
  return c;
}
