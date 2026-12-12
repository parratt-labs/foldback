/**
 * The default token counter: one token per four characters. It is a rough
 * guide. Pass `countTokens` to `compact` to use your model's own tokenizer.
 */
export function estimateTokens(text: string): number {
  return Math.ceil(text.length / 4);
}
