import { Card } from '../kit.mjs';
import { ROW, distil } from './shared.mjs';

// Three lanes: the text encoder, the encoder on the whole image, and the same
// encoder on the masked view and the small crops.
const TEXT = 66;
const WHOLE = 180;
const VIEWS = 294;

export default function tipsv2() {
  const c = new Card({
    id: 'tipsv2',
    title: 'TIPSv2',
    meta: 'ViT-L/14 · Google DeepMind, 2026',
    h: 692,
    alt:
      'Two stages. First a ViT-g is trained with three losses. The encoder sees the whole image, and a contrastive loss ' +
      'matches its two class tokens to two captions, one to the alt-text of the image and one to a caption written by a ' +
      'model; each caption is summarized by the average of its word tokens. The same encoder also sees small crops and a ' +
      'view with most patches masked. A DINO loss matches the class token on the small crops to the class token on the ' +
      'whole image, and the iBOT++ loss matches every patch token of the masked view, visible patches included, to the ' +
      'patch tokens of the whole image. For these two losses the whole-image pass is a target without gradient, and only ' +
      'the heads behind it are a moving average. Second, a ViT-L student is trained with the same losses against the ' +
      'frozen ViT-g, with nothing masked. That student is the released model.',
  });

  c.stage(ROW.heading, 1, 'A ViT-g learns from captions and from itself');
  c.text(180, ROW.viewsLabel, 'an image and two captions of it', {
    kind: 'note',
    anchor: 'middle',
  });
  c.caption('cap', 18, ROW.pictos + 1, 96, '“a panda naps”');
  c.pictos('wv', WHOLE, ROW.pictos, [{}]);
  c.pictos('sv', VIEWS, ROW.pictos, [
    { cells: 'mm.m' + 'mmmm' + '.mmm' + 'mm.m' },
    { cols: 2, times: '×6' },
  ]);
  c.text(
    TEXT,
    ROW.viewsText,
    ['its alt-text, and', 'a caption written', 'by a model'],
    { anchor: 'middle' },
  );
  c.text(WHOLE, ROW.viewsText, ['the large crop', '(224 px) as it is'], {
    anchor: 'middle',
  });
  c.text(
    VIEWS,
    ROW.viewsText,
    ['the same crop, most', 'patches masked;', '6 small (98 px)'],
    { anchor: 'middle' },
  );

  c.net('text', 18, ROW.nets, 96, 46, {
    role: 'trained',
    label: 'text encoder',
  });
  c.net('enc', 132, ROW.nets, 96, 46, {
    role: 'trained',
    label: 'encoder',
    sub: 'ViT-g/14',
  });
  c.net('again', 246, ROW.nets, 96, 46, {
    role: 'trained',
    label: 'same encoder',
    sub: 'other views',
  });
  c.link([TEXT, ROW.nets - 9], 'text.t', { head: false });
  c.link([WHOLE, ROW.nets - 21], 'enc.t');
  c.link([VIEWS, ROW.nets - 9], 'again.t', { head: false });
  c.link('enc.r', 'again.l', { kind: 'init' });

  c.strip('w', 44, ROW.strips, 'W W W W W');
  c.strip('g', WHOLE, ROW.strips, 'C C p p p p p p');
  c.strip('s', 316, ROW.strips, 'C c P M M P M M');
  c.link('text.b@0.27', 'w#0.t', { head: false });
  c.link('enc.b', 'g#0.t', { head: false });
  c.link('again.b@0.73', 's#0.t', { head: false });

  const first = ROW.strips + 5.5;
  c.loss('con', 112, first + 7, 'contrastive', '×2, one each', { w: 86 });
  c.link(c.comb('g', [0, 1], 'l', { at: first + 7 }), 'con.r', {
    kind: 'loss',
  });
  c.link(c.comb('w', [0, 1, 2, 3, 4], 'r', { at: first + 7 }), 'con.l', {
    kind: 'loss',
  });
  c.text(56, ROW.strips + 84, ['every word,', 'averaged'], { kind: 'note' });

  c.loss('dino', 248, first, 'DINO', null, { w: 84 });
  c.link('s#0.l', 'dino.r', { kind: 'loss' });
  c.link('g#0.r', 'dino.l', { kind: 'aim' });
  const mid = first + 4.5 * 14;
  const patches = [2, 3, 4, 5, 6, 7];
  c.loss('ibot', 248, mid, 'iBOT++', 'cross-entropy', { w: 84 });
  c.link(c.comb('s', patches, 'l', { at: mid }), 'ibot.r', { kind: 'loss' });
  c.link(c.comb('g', patches, 'r', { kind: 'aim', at: mid }), 'ibot.l', {
    kind: 'aim',
  });

  c.text(
    180,
    ROW.strips + 134,
    [
      'DINO and iBOT++ take their targets from the whole-image',
      'pass, without gradient, through heads that are a slow copy.',
      'iBOT++ counts the visible patches too.',
    ],
    { anchor: 'middle' },
  );

  distil(c, ROW.strips + 172, 2, 'The ViT-L is distilled from it', {
    student: 'ViT-L/14',
    teacher: 'ViT-g/14',
    loss: ['same losses', 'nothing', 'masked'],
    kept: 'student',
  });

  c.facts([
    [
      'data',
      ['116M web images with alt-text and', 'captions written by two models'],
    ],
    ['input', '224 px crops, later 448 px; 14 px patches'],
    [
      'encoder',
      ['24 blocks, width 1024, learned positions,', '2 class tokens'],
    ],
  ]);
  return c;
}
