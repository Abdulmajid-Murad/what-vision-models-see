import { Card } from '../kit.mjs';
import { ROW, distil } from './shared.mjs';
import { jepa } from './vjepa2.mjs';

export default function vjepa21() {
  const c = new Card({
    id: 'vjepa21',
    title: 'V-JEPA 2.1',
    meta: 'ViT-L/16 · Meta, 2026',
    h: 850,
    alt:
      'Two stages. First a ViT-G is trained like V-JEPA 2: an encoder sees a few patches of a clip or of an image, a ' +
      'predictor predicts features for the rest, and the targets come from a moving-average target encoder that sees ' +
      'everything. The difference is that the loss now lands on every output of the predictor, at the visible places as ' +
      'well as the hidden ones, with more weight on visible patches close to a hidden one, and that it is applied at ' +
      'four depths of the encoder. Second, a ViT-L student is trained with the same loss on its last layer against the ' +
      'frozen ViT-G, and a moving average of that student is the released model.',
  });

  c.stage(ROW.heading, 1, 'A ViT-G predicts every part of a clip, as features');
  const end = jepa(c, {
    sample: 'one clip, or a single image',
    seen: ['a few patches, the same', 'ones in every frame'],
    encoder: 'ViT-G/16',
    target: 'ViT-G/16',
    kept: false,
    predictor: '24 blocks, width 384',
    scored: 'P P P P P P',
  });
  c.text(
    180,
    end + 22,
    [
      'The loss lands on every token, more lightly on visible',
      'ones far from a hidden one, and at four depths of the encoder.',
    ],
    { anchor: 'middle' },
  );

  distil(c, end + 50, 2, 'The ViT-L is distilled from it', {
    student: 'ViT-L/16',
    teacher: 'ViT-G/16',
    loss: ['same loss', 'last layer', 'only'],
  });

  c.facts([
    ['data', '163M images and videos'],
    [
      'input',
      [
        '16 frames at 256 px, later 64 at 384 px;',
        'images have an embedding of their own',
      ],
    ],
    ['encoder', ['24 blocks, width 1024, rotary positions,', 'no class token']],
  ]);
  return c;
}
