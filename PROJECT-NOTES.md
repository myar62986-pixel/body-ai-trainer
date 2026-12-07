# BODY AI TRAINER - notes that must not be lost

## Training recipe is load-bearing (measured)
Teach one pair with **32 steps, lr 0.01, one replay anchor per step** (anchors.json,
12 lines). Do not raise the step count without re-measuring.

Measured on 2026-12-07 in Node with the app's own model.js/trainer.js and the
bundled phase-1 weights (103,936 params, int8 + per-tensor scale):

- 8 pairs x 32 steps + 1 anchor each: 6,951 ms, the base corpus survived, taught
  questions scored a positive contrastive margin (+1.12 to +4.96 bits/token).
- 8 pairs x 200 steps, no replay: 19,144 ms, and the model was **destroyed**.
  Greedy output became noise ("هت", "تفففات"), taught answers stopped coming out,
  and every margin from that run was meaningless.

So: more training on this model is not free. Without the replay anchor a longer
run silently wrecks the corpus, which is exactly the failure that looks like a
bad model rather than a bad recipe.

## Taught answers do not come out word for word
Even with the correct recipe the model does not reproduce a taught answer
verbatim ("القمر" comes out "الججة الكبير.."). Say this plainly to the user when
abstention ships: the answer comes from the weights, not from a lookup table.

## Abstention is a rule, not self-knowledge (measured)
Two signals were measured on real questions before building anything:

1. First-token confidence. Taught: القمر 0.3907, صباح الخير 0.9933, كيف حالك
   0.8490. Untaught: ما هي عاصمة فرنسا 0.9976, من هو أينشتاين 0.5508, كيف أطبخ
   الملوخية 0.6285. The **most confident** answer in the set was to a question the
   model had never seen, and a taught phrase was the least confident. Inverted.
2. Contrastive margin (mean bits/token of the model's own continuation under the
   real question vs an unrelated one), 8 pairs x 32 steps + replay:
   taught +1.12..+4.96 (8/8 positive), untaught -0.29..+2.17, corpus -4.07..+5.43.
   Best threshold 1.0 bits/token: taught 8/8 answered, untaught only 2/5 abstain
   correctly, corpus useless. The classes overlap, so no threshold separates them.

Therefore: the app says "مش عارف" by a **rule** (no taught pair for the question
and nothing found by search), the screen states that it is a rule, and no
confidence number is ever displayed. The margin stays as a silent guard only in
the clearly negative band (below 0).

## Weights wire format
The pool stores int8 base64 with the model's meta (offsets + per-tensor scales),
the same format as meta.json + w*.b64 (103,936 bytes). Publishing float32
(415,744 bytes) as version 1 is what produced blank/NUL answers on the phone;
version 1 was withdrawn. A device must refuse any buffer whose length does not
match the model shape, and must fall back to the bundled phase-1 weights.
