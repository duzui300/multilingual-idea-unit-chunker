import nlp from 'compromise/two';
import type { IChunkerEngine } from '../base';
import type { ChunkOptions, Granularity, TextChunk } from '../types';
import { countWords, extendEndOverTrailingPunctuation } from '../utils/text';

interface Profile {
  min: number;
  max: number;
  ideal: number;
  commaBreakBonus: number;
  strongPunctBonus: number;
}

const PROFILES: Record<Granularity, Profile> = {
  short: { min: 2, max: 4, ideal: 3, commaBreakBonus: 24, strongPunctBonus: 42 },
  standard: { min: 4, max: 7, ideal: 5.5, commaBreakBonus: 20, strongPunctBonus: 36 },
  long: { min: 7, max: 12, ideal: 9.5, commaBreakBonus: 12, strongPunctBonus: 26 }
};

type Role =
  | 'det'
  | 'pronoun'
  | 'prep'
  | 'inf-to'
  | 'subord'
  | 'coord'
  | 'aux'
  | 'neg'
  | 'verb'
  | 'participle'
  | 'adj'
  | 'adv'
  | 'noun'
  | 'particle'
  | 'other';

interface Token {
  text: string;
  lower: string;
  start: number;
  end: number;
  post: string;
  tags: string[];
  wordCount: number;
  role: Role;
  hasContractionVerb: boolean;
  opensParen: boolean;
  closesParen: boolean;
  parenGroupId: number;
  mwuJoinNext: boolean;
}

interface CompromiseOffset {
  start?: unknown;
  length?: unknown;
}

interface CompromiseTerm {
  text?: unknown;
  normal?: unknown;
  post?: unknown;
  tags?: unknown;
  offset?: CompromiseOffset;
}

interface CompromiseSentence {
  text?: unknown;
  terms?: unknown;
  offset?: CompromiseOffset;
}

const DETERMINERS = new Set([
  'a',
  'an',
  'the',
  'this',
  'these',
  'those',
  'my',
  'your',
  'his',
  'her',
  'its',
  'our',
  'their',
  'some',
  'any',
  'each',
  'every',
  'no',
  'another',
  'such',
  'several',
  'many',
  'few',
  'most',
  'all',
  'both',
  'either',
  'neither'
]);

const PRONOUNS = new Set([
  'i',
  'you',
  'he',
  'she',
  'it',
  'we',
  'they',
  'me',
  'him',
  'her',
  'us',
  'them',
  'myself',
  'yourself',
  'himself',
  'herself',
  'itself',
  'ourselves',
  'themselves',
  'this',
  'these',
  'those',
  'who',
  'whom',
  'whose',
  'which',
  'what',
  'someone',
  'somebody',
  'something',
  'anyone',
  'anybody',
  'anything',
  'everyone',
  'everybody',
  'everything',
  'nobody',
  'nothing',
  'there'
]);

const SUBJECT_PRONOUNS = new Set([
  'i',
  'you',
  'he',
  'she',
  'it',
  'we',
  'they',
  'who',
  'there'
]);

const SUBORDINATORS = new Set([
  'although',
  'though',
  'because',
  'since',
  'unless',
  'until',
  'while',
  'whereas',
  'whether',
  'if',
  'once',
  'whenever',
  'wherever',
  'where',
  'when',
  'why',
  'how',
  'before',
  'after',
  'provided',
  'assuming'
]);

const COORDINATORS = new Set(['and', 'but', 'or', 'so', 'yet', 'nor']);

const CORE_PREPOSITIONS = new Set([
  'in',
  'on',
  'at',
  'of',
  'for',
  'with',
  'without',
  'by',
  'from',
  'about',
  'into',
  'onto',
  'over',
  'under',
  'during',
  'between',
  'among',
  'through',
  'throughout',
  'against',
  'within',
  'across',
  'behind',
  'beyond',
  'upon',
  'despite',
  'except',
  'toward',
  'towards',
  'inside',
  'outside',
  'beneath',
  'underneath',
  'beside',
  'besides',
  'alongside',
  'regarding',
  'concerning',
  'including',
  'excluding',
  'via',
  'per',
  'above',
  'below',
  'around',
  'amid',
  'unlike'
]);

const AUXILIARIES = new Set([
  'am',
  'is',
  'are',
  'was',
  'were',
  'be',
  'been',
  'being',
  'have',
  'has',
  'had',
  'having',
  'do',
  'does',
  'did',
  'will',
  'would',
  'shall',
  'should',
  'can',
  'could',
  'may',
  'might',
  'must',
  'ought'
]);

const NEGATIONS = new Set(['not', 'never']);

const PARTICLES = new Set([
  'up',
  'down',
  'out',
  'in',
  'off',
  'on',
  'away',
  'back',
  'over',
  'through',
  'along',
  'around',
  'forward',
  'aside',
  'apart'
]);

const BASE_VERBS_AFTER_TO = new Set([
  'be',
  'have',
  'do',
  'go',
  'get',
  'make',
  'take',
  'see',
  'come',
  'think',
  'look',
  'want',
  'give',
  'use',
  'find',
  'tell',
  'ask',
  'work',
  'seem',
  'feel',
  'try',
  'leave',
  'call',
  'keep',
  'let',
  'begin',
  'start',
  'stop',
  'run',
  'read',
  'write',
  'buy',
  'sell',
  'pay',
  'build',
  'create',
  'learn',
  'study',
  'help',
  'show',
  'solve',
  'widen',
  'skim',
  'guess',
  'open',
  'close',
  'move',
  'stay',
  'live',
  'hold',
  'bring',
  'follow',
  'understand',
  'improve',
  'handle',
  'produce',
  'check',
  'test',
  'break',
  'grow'
]);

const CLAUSE_TAKING_VERBS = new Set([
  'say',
  'says',
  'said',
  'tell',
  'tells',
  'told',
  'think',
  'thinks',
  'thought',
  'know',
  'knows',
  'knew',
  'believe',
  'believes',
  'believed',
  'hope',
  'hopes',
  'hoped',
  'feel',
  'feels',
  'felt',
  'find',
  'finds',
  'found',
  'show',
  'shows',
  'showed',
  'shown',
  'mean',
  'means',
  'meant',
  'suggest',
  'suggests',
  'suggested',
  'argue',
  'argues',
  'argued',
  'claim',
  'claims',
  'claimed',
  'assume',
  'assumes',
  'assumed',
  'notice',
  'notices',
  'noticed',
  'realize',
  'realizes',
  'realized',
  'ensure',
  'ensures',
  'ensured',
  'indicate',
  'indicates',
  'indicated',
  'prove',
  'proves',
  'proved',
  'explain',
  'explains',
  'explained',
  'note',
  'notes',
  'noted'
]);

const COMMON_AMBIGUOUS_FINITE_VERBS = new Set([
  'handles',
  'handle',
  'produces',
  'produced',
  'requires',
  'required',
  'contains',
  'contained',
  'follows',
  'followed',
  'improves',
  'improved',
  'includes',
  'included',
  'supports',
  'supported',
  'creates',
  'created',
  'runs',
  'works',
  'worked',
  'takes',
  'makes',
  'gives',
  'comes',
  'goes',
  'sees',
  'uses',
  'used',
  'shows',
  'showed',
  'needs',
  'needed',
  'wants',
  'wanted',
  'seems',
  'seemed',
  'feels',
  'becomes',
  'starts',
  'started',
  'stops',
  'stopped',
  'remains',
  'remained',
  'stays',
  'stayed',
  'leads',
  'means',
  'helps',
  'helped',
  'keeps',
  'holds',
  'moves',
  'moved',
  'allows',
  'allowed',
  'provides',
  'provided',
  'offers',
  'offered',
  'builds',
  'built',
  'depends',
  'depended',
  'affects',
  'affected',
  'changes',
  'changed',
  'causes',
  'caused',
  'lets',
  'sets'
]);

const MULTIWORD_CONNECTORS: string[][] = [
  ['in', 'order', 'to'],
  ['as', 'well', 'as'],
  ['in', 'spite', 'of'],
  ['on', 'behalf', 'of'],
  ['in', 'front', 'of'],
  ['by', 'means', 'of'],
  ['as', 'long', 'as'],
  ['as', 'soon', 'as'],
  ['as', 'far', 'as'],
  ['even', 'though'],
  ['even', 'if'],
  ['so', 'that'],
  ['such', 'as'],
  ['instead', 'of'],
  ['rather', 'than'],
  ['because', 'of'],
  ['due', 'to'],
  ['according', 'to'],
  ['prior', 'to'],
  ['regardless', 'of'],
  ['apart', 'from'],
  ['except', 'for'],
  ['out', 'of'],
  ['not', 'only'],
  ['but', 'also']
];

const LEADING_ATTACHABLE = /[“‘"(\[{«$€£¥#@]/;
const COMMA_PUNCT = /,/;
const STRONG_PUNCT = /[;:—–]/;

function hasTag(token: Token, tag: string): boolean {
  return token.tags.includes(tag);
}

function cleanLower(raw: string): string {
  return raw
    .replace(/^[“‘"(\[{«$€£¥#@']+/, '')
    .replace(/[”’"\)\]}».,;:!?]+$/, '')
    .toLowerCase();
}

function adjustLeadingStart(source: string, rawStart: number, floor: number): number {
  let cursor = rawStart;
  while (cursor > floor) {
    const ch = source[cursor - 1];
    if (ch === "'") {
      const beforeQuote = cursor - 2;
      if (
        beforeQuote < floor ||
        /\s|[“‘"(\[{«—–]/.test(source[beforeQuote])
      ) {
        cursor -= 1;
        continue;
      }
      break;
    }
    if (!LEADING_ATTACHABLE.test(ch)) break;
    cursor -= 1;
  }
  return cursor;
}

function makeToken(
  source: string,
  start: number,
  end: number,
  post: string,
  tags: string[],
  normal?: string
): Token {
  const raw = source.slice(start, end);
  const lower = normal && !/[“‘"(\[{«)\]}»]/.test(normal)
    ? cleanLower(normal)
    : cleanLower(raw);

  return {
    text: raw,
    lower: lower || cleanLower(raw),
    start,
    end,
    post,
    tags: [...new Set(tags)],
    wordCount: Math.max(1, countWords(raw)),
    role: 'other',
    hasContractionVerb: false,
    opensParen: /^[(\[{]/.test(raw),
    closesParen: /[)\]}]$/.test(raw) || /[)\]}]/.test(post),
    parenGroupId: -1,
    mwuJoinNext: false
  };
}

function manualTokenize(text: string, offsetBase: number, fullSource: string): Token[] {
  const pattern =
    /(?:https?:\/\/|www\.)[^\s,;!?)\]}]+|(?:[A-Za-z]\.){2,}[A-Za-z]?|\d+(?:[.,]\d+)+|[A-Za-z0-9]+(?:['’/-][A-Za-z0-9]+)*/g;
  const tokens: Token[] = [];
  let match = pattern.exec(text);

  while (match !== null) {
    const rawStart = offsetBase + match.index;
    const floor = tokens.length > 0 ? tokens[tokens.length - 1].end : offsetBase;
    const start = adjustLeadingStart(fullSource, rawStart, floor);
    const end = offsetBase + match.index + match[0].length;
    tokens.push(makeToken(fullSource, start, end, '', []));
    match = pattern.exec(text);
  }

  for (let index = 0; index < tokens.length - 1; index += 1) {
    tokens[index].post = fullSource.slice(tokens[index].end, tokens[index + 1].start);
  }
  if (tokens.length > 0) {
    const last = tokens[tokens.length - 1];
    const trailingEnd = extendEndOverTrailingPunctuation(fullSource, last.end);
    last.post = fullSource.slice(last.end, trailingEnd);
  }

  return tokens;
}

function mergeHyphenatedTokens(tokens: Token[], source: string): Token[] {
  if (tokens.length < 2) return tokens;

  const merged: Token[] = [tokens[0]];
  for (let index = 1; index < tokens.length; index += 1) {
    const prev = merged[merged.length - 1];
    const curr = tokens[index];

    if (curr.start === prev.end + 1 && source[prev.end] === '-') {
      const combined = makeToken(source, prev.start, curr.end, curr.post, curr.tags);
      combined.hasContractionVerb = prev.hasContractionVerb || curr.hasContractionVerb;
      combined.opensParen = prev.opensParen;
      combined.closesParen = curr.closesParen;
      merged[merged.length - 1] = combined;
      continue;
    }

    merged.push(curr);
  }
  return merged;
}

function dedupeTokens(tokens: Token[]): Token[] {
  const ordered = [...tokens].sort((left, right) => left.start - right.start);
  const cleaned: Token[] = [];

  for (const token of ordered) {
    const previous = cleaned[cleaned.length - 1];
    if (previous && token.start < previous.end) continue;
    cleaned.push(token);
  }

  return cleaned;
}

function tokenizeSentences(text: string): Token[][] {
  let documentData: unknown;
  try {
    documentData = nlp(text).json({
      terms: { text: true, normal: true, tags: true, offset: true, whitespace: true },
      offset: true
    });
  } catch {
    documentData = null;
  }

  const sentences: Token[][] = [];
  const rawSentences = Array.isArray(documentData) ? (documentData as CompromiseSentence[]) : [];

  for (const sentence of rawSentences) {
    const terms = Array.isArray(sentence.terms)
      ? (sentence.terms as CompromiseTerm[])
      : [];
    const tokens: Token[] = [];

    for (const term of terms) {
      const termText = typeof term.text === 'string' ? term.text : '';
      const termPost = typeof term.post === 'string' ? term.post : '';
      const termTags = Array.isArray(term.tags)
        ? term.tags.filter((tag): tag is string => typeof tag === 'string')
        : [];

      // Compromise emits zero-length phantom terms for contractions ("It's" -> "It's" + "").
      // Merge their verb/negation tags and trailing punctuation back onto the previous token.
      if (termText.length === 0) {
        const prev = tokens[tokens.length - 1];
        if (prev) {
          for (const tag of termTags) {
            if (!prev.tags.includes(tag)) prev.tags.push(tag);
          }
          if (termTags.some((t) => t === 'Verb' || t === 'Auxiliary' || t === 'Copula')) {
            prev.hasContractionVerb = true;
          }
          if (termPost) prev.post += termPost;
        }
        continue;
      }

      const rawStart = typeof term.offset?.start === 'number' ? term.offset.start : -1;
      const length = typeof term.offset?.length === 'number' ? term.offset.length : -1;
      if (rawStart < 0 || length <= 0 || rawStart >= text.length) continue;

      const end = Math.min(text.length, rawStart + length);
      if (end <= rawStart) continue;

      const rawSlice = text.slice(rawStart, end);
      if (!/[A-Za-z0-9]/.test(rawSlice)) continue;

      const floor = tokens.length > 0 ? tokens[tokens.length - 1].end : 0;
      const start = adjustLeadingStart(text, rawStart, floor);
      const normal = typeof term.normal === 'string' && term.normal ? term.normal : undefined;

      tokens.push(makeToken(text, start, end, termPost, termTags, normal));
    }

    if (tokens.length > 0) {
      sentences.push(mergeHyphenatedTokens(dedupeTokens(tokens), text));
      continue;
    }

    if (typeof sentence.text === 'string' && sentence.text.trim().length > 0) {
      const base = typeof sentence.offset?.start === 'number' ? sentence.offset.start : 0;
      const manual = manualTokenize(sentence.text, base, text);
      if (manual.length > 0) sentences.push(manual);
    }
  }

  if (sentences.length === 0) {
    const manual = manualTokenize(text, 0, text);
    if (manual.length > 0) sentences.push(manual);
  }

  return sentences;
}

function classifyBaseRole(token: Token): Role {
  const lower = token.lower;

  if (NEGATIONS.has(lower)) return 'neg';
  if (AUXILIARIES.has(lower)) return 'aux';
  if (DETERMINERS.has(lower)) return 'det';
  if (PRONOUNS.has(lower)) return 'pronoun';
  if (COORDINATORS.has(lower)) return 'coord';
  if (SUBORDINATORS.has(lower)) return 'subord';
  if (CORE_PREPOSITIONS.has(lower)) return 'prep';

  if (hasTag(token, 'Auxiliary') || hasTag(token, 'Copula')) return 'aux';
  if (hasTag(token, 'Determiner')) return 'det';
  if (hasTag(token, 'Pronoun')) return 'pronoun';
  if (hasTag(token, 'Preposition')) return 'prep';
  if (hasTag(token, 'Particle')) return 'particle';
  if (hasTag(token, 'Adverb')) return 'adv';
  if (hasTag(token, 'Gerund') || hasTag(token, 'Participle')) return 'participle';
  if (hasTag(token, 'Verb')) return 'verb';
  if (hasTag(token, 'Adjective')) return 'adj';
  if (hasTag(token, 'Noun') || hasTag(token, 'Value')) return 'noun';

  return 'other';
}

function enrichTokens(tokens: Token[]): void {
  for (const token of tokens) {
    token.role = classifyBaseRole(token);
  }

  // Pass 1: Contextual disambiguation.
  for (let i = 0; i < tokens.length; i += 1) {
    const curr = tokens[i];
    const prev = tokens[i - 1];
    const next = tokens[i + 1];

    // Disambiguate "to": infinitive marker vs preposition.
    if (curr.lower === 'to') {
      const nextIsBaseVerb =
        next !== undefined &&
        (BASE_VERBS_AFTER_TO.has(next.lower) ||
          hasTag(next, 'Infinitive') ||
          (hasTag(next, 'Verb') &&
            !hasTag(next, 'Gerund') &&
            !hasTag(next, 'PastTense') &&
            !DETERMINERS.has(next.lower) &&
            !PRONOUNS.has(next.lower)));
      curr.role = nextIsBaseVerb ? 'inf-to' : 'prep';
      continue;
    }

    // Disambiguate "that": determiner ("that book") vs relative/complementizer ("results that surprised").
    if (curr.lower === 'that') {
      if (
        !prev ||
        prev.role === 'prep' ||
        COMMA_PUNCT.test(prev.post) ||
        STRONG_PUNCT.test(prev.post)
      ) {
        if (next && (next.role === 'noun' || next.role === 'adj' || next.role === 'aux')) {
          curr.role = 'det';
        } else {
          curr.role = 'subord';
        }
      } else if (
        prev.role === 'noun' ||
        prev.role === 'pronoun' ||
        prev.role === 'verb' ||
        CLAUSE_TAKING_VERBS.has(prev.lower)
      ) {
        if (
          next &&
          (next.role === 'pronoun' ||
            next.role === 'verb' ||
            next.role === 'aux' ||
            next.role === 'det' ||
            next.role === 'adv' ||
            hasTag(next, 'Value') ||
            hasTag(next, 'ProperNoun'))
        ) {
          curr.role = 'subord';
        } else {
          curr.role = 'det';
        }
      } else {
        curr.role = 'det';
      }
      continue;
    }

    // "as" and "like" act as prepositions/subordinators in reading phrases ("as one unit", "like a sequence").
    if (curr.lower === 'as') {
      curr.role = next && (SUBJECT_PRONOUNS.has(next.lower) || next.role === 'det') ? 'subord' : 'prep';
      continue;
    }
    if (curr.lower === 'like' && prev && (prev.role === 'verb' || prev.role === 'noun' || COMMA_PUNCT.test(prev.post))) {
      curr.role = 'prep';
      continue;
    }

    // Phrasal verb particles ("give up", "look forward", "carry out").
    if (
      PARTICLES.has(curr.lower) &&
      prev &&
      (prev.role === 'verb' || prev.role === 'participle' || hasTag(prev, 'PhrasalVerb'))
    ) {
      if (
        !next ||
        next.role === 'det' ||
        next.role === 'pronoun' ||
        next.role === 'prep' ||
        next.role === 'inf-to' ||
        next.role === 'coord' ||
        next.role === 'subord' ||
        COMMA_PUNCT.test(curr.post) ||
        STRONG_PUNCT.test(curr.post)
      ) {
        curr.role = 'particle';
        continue;
      }
    }

    // Fix common compromise verb mis-taggings ("still produced results", "server ... handles millions").
    if (curr.role !== 'verb' && curr.role !== 'aux') {
      const looksMisTaggedVerb =
        COMMON_AMBIGUOUS_FINITE_VERBS.has(curr.lower) ||
        (hasTag(curr, 'Adjective') && /ed$/.test(curr.lower) && prev?.role === 'adv');

      const blockedByNounLead =
        prev !== undefined &&
        (prev.role === 'det' ||
          prev.role === 'prep' ||
          prev.role === 'inf-to' ||
          hasTag(prev, 'Possessive'));

      const precededBySubjectCue =
        prev !== undefined &&
        (prev.role === 'adv' ||
          prev.role === 'noun' ||
          prev.role === 'pronoun' ||
          prev.closesParen);

      const followedByObjectOrComplement =
        next !== undefined &&
        (next.role === 'det' ||
          next.role === 'noun' ||
          next.role === 'pronoun' ||
          next.role === 'adj' ||
          next.role === 'prep' ||
          next.role === 'inf-to' ||
          next.role === 'adv');

      if (looksMisTaggedVerb && !blockedByNounLead && precededBySubjectCue && followedByObjectOrComplement) {
        curr.role = 'verb';
      }
    }

    // Prevent false finite-verb triggers when a token is after a determiner/preposition/possessive.
    if (
      curr.role === 'verb' &&
      prev &&
      (prev.role === 'det' || prev.role === 'prep' || hasTag(prev, 'Possessive')) &&
      !curr.hasContractionVerb
    ) {
      curr.role = 'noun';
    }

    // Prevent adverb + noun-like word after copula ("is approximately pi") from looking like a finite verb.
    if (
      curr.role === 'verb' &&
      prev?.role === 'adv' &&
      tokens[i - 2]?.role === 'aux' &&
      !hasTag(curr, 'PastTense') &&
      !hasTag(curr, 'Gerund') &&
      !hasTag(curr, 'Participle')
    ) {
      curr.role = 'noun';
    }
  }

  // Pass 2: Mark balanced parenthetical groups.
  const parenStack: number[] = [];
  let nextParenId = 1;
  for (const token of tokens) {
    if (token.opensParen) {
      parenStack.push(nextParenId);
      nextParenId += 1;
    }
    if (parenStack.length > 0) {
      token.parenGroupId = parenStack[parenStack.length - 1];
    }
    if (token.closesParen && parenStack.length > 0) {
      parenStack.pop();
    }
  }

  // Pass 3: Mark cohesive multi-word connectors ("in order to", "instead of", "rather than", ...).
  for (let i = 0; i < tokens.length; i += 1) {
    for (const phrase of MULTIWORD_CONNECTORS) {
      if (i + phrase.length > tokens.length) continue;
      let matches = true;
      for (let offset = 0; offset < phrase.length; offset += 1) {
        const tok = tokens[i + offset];
        if (tok.lower !== phrase[offset]) {
          matches = false;
          break;
        }
        if (offset < phrase.length - 1 && (COMMA_PUNCT.test(tok.post) || STRONG_PUNCT.test(tok.post))) {
          matches = false;
          break;
        }
      }
      if (matches) {
        for (let offset = 0; offset < phrase.length - 1; offset += 1) {
          tokens[i + offset].mwuJoinNext = true;
        }
        if (phrase[phrase.length - 1] === 'to' && tokens[i + phrase.length]?.role === 'verb') {
          tokens[i + phrase.length - 1].role = 'inf-to';
        }
        break;
      }
    }
  }
}

function isSimplePairedCoordination(tokens: Token[], index: number): boolean {
  const prev = tokens[index - 1];
  const next = tokens[index + 1];
  if (!prev || !next) return false;
  if (COMMA_PUNCT.test(prev.post) || STRONG_PUNCT.test(prev.post)) return false;

  const sameShortNp =
    (prev.role === 'noun' || prev.role === 'adj') &&
    (next.role === 'noun' || next.role === 'adj' || next.role === 'det');
  if (!sameShortNp) return false;

  const afterNext = tokens[index + 2];
  // "John and Mary bought..." -> paired subject NP;
  // "...list and becomes a shape" -> VP coordination (next is verb, handled above).
  return !afterNext || afterNext.role !== 'prep';
}

function isSubstantialSubjectBeforeVerb(tokens: Token[], breakIndex: number): boolean {
  if (breakIndex < 2) return false;
  const prev = tokens[breakIndex - 1];
  const next = tokens[breakIndex];

  if (next.role !== 'verb' && next.role !== 'aux') return false;
  if (prev.role === 'aux' || prev.role === 'neg' || prev.role === 'inf-to' || prev.role === 'adv') {
    return false;
  }

  // Look back inside the local clause since last punctuation/subordinator/coordinator.
  let spanStart = breakIndex - 1;
  let wordsInSpan = 0;
  let containsVerb = false;
  while (spanStart >= 0) {
    const tok = tokens[spanStart];
    if (
      spanStart < breakIndex - 1 &&
      (COMMA_PUNCT.test(tok.post) ||
        STRONG_PUNCT.test(tok.post) ||
        tok.role === 'subord' ||
        tok.role === 'coord')
    ) {
      spanStart += 1;
      break;
    }
    wordsInSpan += tok.wordCount;
    if (tok.role === 'verb' || tok.role === 'aux' || tok.hasContractionVerb) {
      containsVerb = true;
    }
    if (spanStart === 0) break;
    spanStart -= 1;
  }

  // Example: "The system (running on port 8080) | handles..." or
  // "The system built by the team last year | handles..."
  if (prev.closesParen && wordsInSpan >= 2) return true;

  // Example: "The quick brown fox | jumps...", "The researchers | published..."
  if (!containsVerb && wordsInSpan >= 2) {
    // Keep 1-2 word pronoun subjects ("he", "she", "it", "Because it", "that I") glued to their verb.
    const first = tokens[spanStart];
    if (
      prev.role === 'pronoun' ||
      (first?.role === 'subord' && wordsInSpan <= 2)
    ) {
      return false;
    }
    return prev.role === 'noun' || prev.role === 'other';
  }

  // Embedded relative/participle clause ended on a noun right before the main verb.
  if (containsVerb && wordsInSpan >= 5 && prev.role === 'noun') {
    return true;
  }

  return false;
}

/**
 * Computes the cost of placing a chunk break right BEFORE `tokens[index]`.
 * Negative cost means a natural syntactic boundary; positive cost means splitting
 * here would sever a tight grammatical dependency.
 */
function boundaryBreakCost(tokens: Token[], index: number, profile: Profile): number {
  const prev = tokens[index - 1];
  const next = tokens[index];
  let cost = 0;

  // 1. Hard multi-word connectors ("in order to", "rather than").
  if (prev.mwuJoinNext) return 90;

  // 2. Strong punctuation always wants to close the phrase.
  if (STRONG_PUNCT.test(prev.post)) cost -= profile.strongPunctBonus;
  else if (COMMA_PUNCT.test(prev.post)) cost -= profile.commaBreakBonus;

  // 3. Parenthetical cohesion: keep short parentheticals intact and break around them.
  if (prev.parenGroupId > 0 && prev.parenGroupId === next.parenGroupId) {
    cost += 26;
  } else if (prev.parenGroupId !== next.parenGroupId) {
    if (next.opensParen || prev.closesParen) cost -= 14;
  }

  // 4. Strong penalties for breaking tight intra-phrase dependencies.
  if (prev.role === 'det' || hasTag(prev, 'Possessive')) cost += 30;
  if (prev.role === 'prep') cost += 26;
  if (prev.role === 'inf-to') cost += 28;
  if (prev.role === 'subord') cost += 26;
  if (prev.role === 'coord') cost += 24;

  if (
    (prev.role === 'aux' || prev.role === 'neg') &&
    (next.role === 'verb' || next.role === 'aux' || next.role === 'participle' || next.role === 'neg' || next.role === 'adv')
  ) {
    cost += 24;
  }

  if ((prev.role === 'verb' || prev.role === 'participle') && next.role === 'particle') {
    cost += 28;
  }

  if (
    prev.role === 'adv' &&
    (next.role === 'adj' || next.role === 'adv' || next.role === 'verb' || next.role === 'participle' || next.role === 'neg')
  ) {
    cost += 16;
  }

  if (prev.role === 'adj' && (next.role === 'noun' || next.role === 'adj')) {
    cost += 20;
  }

  // Compound nouns ("research team", "eye movements", "word boundaries").
  if (prev.role === 'noun' && next.role === 'noun' && !COMMA_PUNCT.test(prev.post) && !STRONG_PUNCT.test(prev.post)) {
    cost += 14;
  }

  // Keep short pronoun subjects attached to their predicate ("it rained", "that I bought").
  if (
    prev.role === 'pronoun' &&
    (next.role === 'verb' || next.role === 'aux') &&
    !COMMA_PUNCT.test(prev.post)
  ) {
    cost += 18;
  }

  // Keep "John and Mary" together when not coordinating clauses or long lists.
  if (next.role === 'coord' && isSimplePairedCoordination(tokens, index)) {
    cost += 12;
  }

  // 5. Natural phrase-opening rewards.
  if (next.role === 'subord') {
    cost -= next.lower === 'that' ? 11 : 16;
  }

  if (next.role === 'coord' && !isSimplePairedCoordination(tokens, index)) {
    cost -= 12;
  }

  if (next.role === 'prep' && !prev.mwuJoinNext && prev.role !== 'prep') {
    // Slightly smaller reward immediately after a verb ("jumps over") than after NP/noun.
    cost -= prev.role === 'verb' ? 7 : 11;
  }

  if (next.role === 'inf-to' && prev.role !== 'aux') {
    cost -= 10;
  }

  if (isSubstantialSubjectBeforeVerb(tokens, index)) {
    cost -= 12;
  }

  if (next.role === 'participle' && prev.role === 'noun' && !COMMA_PUNCT.test(prev.post)) {
    const afterNext = tokens[index + 1];
    cost -= afterNext && (afterNext.role === 'prep' || afterNext.role === 'inf-to') ? 14 : 7;
  }

  // Slight preference against stranding a single function word at the very start of a sentence.
  if (index === 1 && (prev.role === 'det' || prev.role === 'prep' || prev.role === 'subord')) {
    cost += 12;
  }

  return cost;
}

function lengthCost(words: number, profile: Profile, isSingleToken: boolean, singleTokenBoundary: boolean): number {
  if (words > profile.max) {
    return isSingleToken ? 40 : Number.POSITIVE_INFINITY;
  }

  if (words === 1) {
    // Allow isolated 1-word clauses ("Nothing!", "Wait—") bounded by sentence/strong punctuation,
    // while discouraging lone 1-word list items separated only by commas ("apples, | oranges, | and bananas").
    return singleTokenBoundary ? 10 : 30;
  }

  if (words < profile.min) {
    return (profile.min - words) * 6.5;
  }

  const diff = words - profile.ideal;
  return diff * diff * 0.45;
}

function segmentWithDP(tokens: Token[], profile: Profile): Token[][] {
  const n = tokens.length;
  if (n === 0) return [];
  if (n === 1) return [tokens];

  const prefixWords = new Array<number>(n + 1).fill(0);
  const prefixCommas = new Array<number>(n + 1).fill(0);
  const prefixStrongPunct = new Array<number>(n + 1).fill(0);
  for (let i = 0; i < n; i += 1) {
    prefixWords[i + 1] = prefixWords[i] + tokens[i].wordCount;
    const isStrong = STRONG_PUNCT.test(tokens[i].post);
    const isComma = !isStrong && COMMA_PUNCT.test(tokens[i].post);
    prefixStrongPunct[i + 1] = prefixStrongPunct[i] + (isStrong ? 1 : 0);
    prefixCommas[i + 1] = prefixCommas[i] + (isComma ? 1 : 0);
  }

  const breakCosts = new Array<number>(n + 1).fill(0);
  for (let i = 1; i < n; i += 1) {
    breakCosts[i] = boundaryBreakCost(tokens, i, profile);
  }

  const dp = new Array<number>(n + 1).fill(Number.POSITIVE_INFINITY);
  const back = new Array<number>(n + 1).fill(0);
  dp[0] = 0;

  for (let end = 1; end <= n; end += 1) {
    for (let start = end - 1; start >= 0; start -= 1) {
      const words = prefixWords[end] - prefixWords[start];
      const isSingleToken = end - start === 1;
      if (words > profile.max && !isSingleToken) break;

      const singleBoundary =
        isSingleToken &&
        ((start === 0 || STRONG_PUNCT.test(tokens[start - 1].post)) &&
          (end === n || STRONG_PUNCT.test(tokens[end - 1].post)));

      const spanCost = lengthCost(words, profile, isSingleToken, singleBoundary);
      if (!Number.isFinite(spanCost)) continue;

      // Penalize bridging across internal clause punctuation inside a single chunk,
      // while still allowing compact short phrases like `"Wait," she whispered,`
      // or short list pairs like `clarity, speed,`.
      let internalPunctCost = 0;
      if (end - start > 1) {
        const internalStrong = prefixStrongPunct[end - 1] - prefixStrongPunct[start];
        const internalCommas = prefixCommas[end - 1] - prefixCommas[start];
        if (internalStrong > 0) {
          internalPunctCost += internalStrong * 18;
        }
        if (internalCommas > 0 && words >= 4) {
          const commaPenalty = profile.max <= 7 ? 12 : 6;
          internalPunctCost += internalCommas * commaPenalty;
        }
      }

      const splitCost = start > 0 ? breakCosts[start] : 0;
      const total = dp[start] + splitCost + spanCost + internalPunctCost;

      if (total < dp[end]) {
        dp[end] = total;
        back[end] = start;
      }
    }
  }

  // Defensive fallback if no path was finite (should not happen because single-token spans are finite).
  if (!Number.isFinite(dp[n])) {
    return tokens.map((token) => [token]);
  }

  const groups: Token[][] = [];
  let cursor = n;
  while (cursor > 0) {
    const prev = back[cursor];
    groups.push(tokens.slice(prev, cursor));
    cursor = prev;
  }
  groups.reverse();
  return groups;
}

function toTextChunks(source: string, groups: Token[][]): TextChunk[] {
  const result: TextChunk[] = [];

  for (const group of groups) {
    if (group.length === 0) continue;

    const start = group[0].start;
    const rawEnd = group[group.length - 1].end;
    const end = extendEndOverTrailingPunctuation(source, rawEnd);
    if (end <= start) continue;

    const text = source.slice(start, end);
    if (!/[A-Za-z0-9]/.test(text)) continue;

    result.push({
      text,
      startOffset: start,
      endOffset: end,
      wordCount: countWords(text)
    });
  }

  result.sort((left, right) => left.startOffset - right.startOffset);
  return result;
}

/**
 * Offline syntactic chunker powered by compromise's POS tagger/lexicon,
 * contextual disambiguation rules, and 1D dynamic-programming phrase segmentation.
 */
export class LocalRuleChunker implements IChunkerEngine {
  readonly id = 'local-rule';
  readonly name = 'Local rule engine';
  readonly description =
    'Offline compromise.js syntactic chunking with boundary scoring. Fast, private, and always available.';

  async chunk(text: string, options: ChunkOptions): Promise<TextChunk[]> {
    if (!text || text.trim().length === 0) return [];

    const profile = PROFILES[options.granularity] ?? PROFILES.standard;
    const sentences = tokenizeSentences(text);
    const output: TextChunk[] = [];

    for (const tokens of sentences) {
      enrichTokens(tokens);
      const groups = segmentWithDP(tokens, profile);
      output.push(...toTextChunks(text, groups));
    }

    return output;
  }
}
