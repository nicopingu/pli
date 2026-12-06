# Acceptable use

PLI is free software under the Apache License 2.0 (see [LICENSE](LICENSE)). This page states how its author means it
to be used. It does not change the license.

## Never

- **No sexual or sexualized content involving minors.** PLI must never be used to create, edit or spread images,
  videos, voices or text that sexualize a child or a person presented as under 18, real or fictional, whatever the
  model, LoRA or prompt. This is the one rule with no exception.
- **No imitation of real people without their consent.** Generating images, videos or voices that depict or imitate
  an identifiable real person in a sexual, defamatory or misleading way is not an intended use. In many countries it
  is also illegal.

## Built in

The image and video routes refuse prompts that mention minors or name a real person (`src/pli/gen/guard.py`). The
refusal says neither the word nor the reason; its log keeps a time, a generic reason and a hash, never the text. This
guard is a word filter and can be bypassed: it supports the rules above, it does not replace them. Removing or
weakening the minors check is not supported.

## Everything else

Adult content between consenting, fictional adults is the user's own responsibility, under the law where they live.
