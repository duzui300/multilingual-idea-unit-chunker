const WORD_PATTERN =
  /(?:https?:\/\/|www\.)[^\s,;!?)\]}]+|(?:[A-Za-z]\.){2,}[A-Za-z]?|\d+(?:[.,]\d+)+|[A-Za-z0-9]+(?:['’/-][A-Za-z0-9]+)*/g;

/**
 * Counts English-like reading units (contractions, hyphenated compounds,
 * decimals/comma numbers, dotted acronyms, and URLs each count as one unit).
 */
export function countWords(text: string): number {
  const matches = text.match(WORD_PATTERN);
  return matches ? matches.length : 0;
}

/**
 * Extends a chunk end offset over trailing punctuation so a highlight also
 * covers the comma/period/quote that visually belongs to the phrase.
 */
export function extendEndOverTrailingPunctuation(text: string, end: number): number {
  let cursor = Math.min(end, text.length);
  while (cursor < text.length) {
    const char = text[cursor];
    if (!/[.,;:!?'"”’»)\]}…—–]/.test(char)) break;
    cursor += 1;
  }
  return cursor;
}

const CJK_OR_HANGUL_PATTERN = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/gu;
const MIN_CJK_CHARS = 12;
const MIN_LATIN_LETTERS = 20;

/**
 * Cheap heuristic: only process blocks that are predominantly Latin-alphabet
 * English text. Kept for compatibility.
 */
export function looksEnglish(text: string): boolean {
  const letters = text.match(/\p{L}/gu);
  if (!letters || letters.length < MIN_LATIN_LETTERS) return false;
  const asciiLetters = text.match(/[A-Za-z]/g);
  const asciiCount = asciiLetters ? asciiLetters.length : 0;
  return asciiCount / letters.length >= 0.6;
}

/**
 * Multilingual readable-block heuristic covering English, accented European
 * Latin scripts (es/fr/de/it/pt), and CJK/Hangul scripts (zh/ja/ko) while
 * skipping short UI labels and non-prose symbols.
 */
export function looksReadableBlock(text: string): boolean {
  const cjkChars = text.match(CJK_OR_HANGUL_PATTERN);
  if (cjkChars && cjkChars.length >= MIN_CJK_CHARS) return true;

  const letters = text.match(/\p{L}/gu);
  if (!letters || letters.length < MIN_LATIN_LETTERS) return false;

  const latinLetters = text.match(/\p{Script=Latin}/gu);
  const latinCount = latinLetters ? latinLetters.length : 0;
  return latinCount / letters.length >= 0.6;
}

export function truncate(text: string, maxLength: number): string {
  const normalized = text.replace(/\s+/g, ' ').trim();
  if (normalized.length <= maxLength) return normalized;
  return `${normalized.slice(0, Math.max(0, maxLength - 1)).trimEnd()}…`;
}

export function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

export function toErrorMessage(error: unknown): string {
  if (error instanceof Error) return error.message;
  if (typeof error === 'string') return error;
  return 'Unknown error';
}

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}
