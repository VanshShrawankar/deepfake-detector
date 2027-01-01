# Release rule for version 3.1

Fixed on 1 January 2027, before any new test set was built and before version 3.1 was trained. It is never changed afterwards.
The git history shows when it was written.

**Version 3.1 replaces version 2 on the website only if every check below passes.**

| | Check | Compared with version 2 |
|---|---|---|
| a1 | Indian Voices overall | lower EER |
| a2 | The held-out collection (leave one collection out) | lower EER |
| b1 | Adaptive attack, fake passed as real | succeeds less often |
| b2 | Adaptive attack, real made to look fake | succeeds less often |
| c1 | ASVspoof 2019 LA, eval part | at most 0.5 EER points worse |
| c2 | In-the-Wild, the 16 held-out speakers | at most 0.5 EER points worse |
| c3 | My 2026 fakes, test speakers | at most 0.5 EER points worse |
| c4 | The new outside benchmark | at most 0.5 EER points worse |

## What the words mean

- **EER** is the equal error rate on all test clips of that set, for both versions on exactly the same clips. The check uses the
  number itself. 95% intervals are reported next to it but do not change the outcome.
- **Indian Voices overall** is every test clip of the extended Indian set: the test clips of December 2026 plus the new Indian
  English speakers and the new text-to-speech fakes, pooled.
- **The held-out collection is Google FLEURS,** with every clone made from a FLEURS voice. Version 3.1 may use no FLEURS clip for
  training, for choosing an epoch or for its cutoff. It was the one collection that version 3 had never heard either.
- **Adaptive attack** is the EOT attack that averages over MP3, Opus and noise, on the plain model, as a share of the clips with a
  correct, firm verdict before. It is averaged over 60, 50, 40 and 30 dB, with the same starting clips and steps for both
  versions. If an input defence is switched on for the website, both versions are also attacked through it, and that has to be
  better too.
- **The new outside benchmark** has never been used for training, for an epoch or for a cutoff by any version. Its name and clip list are
  committed before any version is scored on it.
- **Test speakers and test-only tools** are never used for training, for an epoch or for the cutoff. Each version keeps
  the cutoff chosen on its own validation clips.
- **Anything that was not measured counts as failed.**
- **One run, one decision.** If version 3.1 fails, a further attempt is a new version with a new name, and the results of
  version 3.1 are still published.
