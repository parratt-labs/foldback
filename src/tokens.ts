/**
 * The default token counter: one token per four characters. It is a rough
 * guide. Pass `countTokens` to `compact` to use your model's own tokenizer.
 */
export function estimateTokens(text: string): number {
  return Math.ceil(text.length / 4);
}

/**
 * fold()'s default token counter: one token per three characters. Code, paths
 * and JSON come to about three characters a token with current tokenizers (a
 * 1.8M-token public coding chat measured 3.1 on DeepSeek), where prose comes to
 * about four. Erring this way keeps a folded chat inside the real window.
 */
export function estimateFoldTokens(text: string): number {
  return Math.ceil(text.length / 3);
}
