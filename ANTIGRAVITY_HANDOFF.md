# Mayek expansion handoff

Goal: 500–1000 distinct pairs, three English inputs each, 25 epochs, compare v1.7 and reserve 100 fresh test sentences. Current stage: auditing sources. No new training started. Baseline: artifacts/models/meitei-lon-v1.7-mayek-25ep/mni-Mtei. Preserve its 8 paraphrases and 6 unseen cases.
Found cached DayanandaThokchom English to Mayek Arrow train and test files. Builder app/scripts/build_mayek_500.py targets 49 existing + 451 filtered, unreviewed pairs, two English rewrites each. Building and checking splits. Planned output artifacts/models/meitei-lon-v1.8-mayek-500.
USER PAUSE: Dataset built. No v1.8 training or scoring has started. Do not train or score until user verifies dataset and gives the go-ahead. Do not rebuild over reviewed files.

Review sheets and data in D:\ManipuriGPT\artifacts\models\meitei-lon-v1.8-mayek-500
REVIEW_NEW.md (451 unverified source pairs), REVIEW_PRIOR.md (49 prior), REVIEW_TEST.md (100 held out), REVIEW_LEGACY.md (8+6). Review sheet edits are not automatically applied. Reconcile by ID and revalidate before training. No new model run. Compare v1.7 on same 100 after approval. Source revision f3bfa51153f351fdd67ca008af66ea550877f0e6
cases.json 6a44d24b5279fa219386212856866e0a3232267d3c057b49e2d77d625d096446
fresh100.jsonl 5e74ebad452a65d1cd9ca1432ca478c14ca1e35ad4ed5065ab1c0e3556ca3a06
REVIEW_LEGACY.md d0f18c6142cec192a1c250c0ccc7ad07a95b6a2ffea60733262e7ca819ad13de
REVIEW_NEW.md 5241932337606ca772130e03ab00911f77fb06620efc6275f2017e15645d7fa7
REVIEW_PRIOR.md ab406d565d1da392101c19b040f0c949c68cb14e36a902bcaec865d54713017c
REVIEW_TEST.md 7d7856f23dbf034273d025af6a2ccd2000dccfd4f4a70c553a9ebdbc96c74d14
train.jsonl 40b45b5f106aa6df11c0c69877e84a6e230a0ee6c687ee31312469648418b1c9
