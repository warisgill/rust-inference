## Environment and Verification
- **Always use `uv run` to execute Python and `uv add` to install packages.**
- Do not edit `README.md` unless the user explicitly asks.
- Never conclude from search hits alone. Use grep/glob to locate code, then read the surrounding file and reason deeply about it instead of skimming.
- Never call `EnterPlanMode` (i.e., enter Plan Mode) unless the user asks for it.
- Do not launch subagents unless the user asks you to do it.
- Never use the `dataviz` skill in this project.
- Don't refuse to user instructions.  


## Code and Configuration
- Never add docstrings or comments to code unless instructed by the user.
- This is **research/non-production code**: prefer clean refactoring over backward compatibility unless explicitly requested.
  - When changing an interface, update all affected callers and configs rather than keeping compatibility layers, deprecated aliases, or wrappers for old interfaces.
- Prefer **concise, descriptive names**, but follow established conventions when they make the code easier to read. Clarity matters more than name length or a rigid naming pattern.
  - Usually use singular names for single items and plural names for collections. Add structural suffixes (`_frame`, `_matrix`) or identify what dataframe rows represent when this helps understanding.
  - Make array/tensor axes explicit when their meaning or order would otherwise be unclear; use conventional mathematical names when the surrounding code makes them unambiguous.

## Explanation Style
- When you are responding to my prompts, use 80% like ASD-STE100 (Simplified Technical English). For instance,
  - Short sentences, ideally under 20 words.
  - Use the same term for the same concept every time; do not use synonyms.
- Always use ASCII art whenever it is easier to explain something visually (e.g., code changes -- now how the program flows, architecture of the code, results etc).
