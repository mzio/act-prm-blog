"""
Act-PRM on ARC-AGI-3 with Inkling-2-Mini on Tinker: human playthroughs as action-only logs

The environment is `act_prm.environments.arc_agi3` (from show-dont-tell-arc's `strl.environments`,
commit b52e4a6, on act-prm's `Environment` base), with its frame rendering, prompts and `game_action`
tool. This package holds the rest:
- `chat_context.py`: the policy's conversation (from `strl.generator.chat_context`): the newest
  `keep_images` observations keep their images; thinking is dropped unless `keep_thinking`
"""
