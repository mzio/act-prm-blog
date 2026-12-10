"""
Act-PRM on ARC-AGI-3 with Inkling-2-Mini on Tinker: human playthroughs as action-only logs

- `arc_env/`: the ARC-AGI-3 environment, vendored from show-dont-tell-arc (`strl.environments`,
  commit b52e4a6), with its frame rendering, prompts and `game_action` tool
- `chat_context.py`: the policy's conversation (vendored `strl.generator.chat_context`): the newest
  `keep_images` observations keep their images, thinking is dropped
"""
