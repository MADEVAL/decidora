<?php
declare(strict_types=1);

require_once __DIR__ . '/Blas.php';

/**
 * Pure-PHP inference engine for exported Decidora q4/int8/f32 bundles.
 *
 * One state plus several isolated questions are encoded in a single pass with
 * block-aware attention. Required extensions: mbstring. intl is used for NFD
 * accent stripping when available; a small fallback map keeps the engine
 * working without it. ext-ffi + OpenBLAS is optional and only speeds up the
 * linear layers.
 *
 * Reference implementation: src/decidora/numpy_runtime.py,
 * data.py and model.py.
 */
final class Decidora
{
    private const BLOCK = 32;
    private const TASKS = ['choice', 'noul', 'score', 'span'];
    private const TASK_MARKERS = [
        'choice' => '<choice>',
        'noul' => '<noul>',
        'score' => '<score>',
        'span' => '<span>',
    ];

    private string $raw;
    /** @var array<string, array{shape: list<int>, dtype: string, offset: int, scale_offset?: int}> */
    private array $tensors = [];
    /** @var array<string, mixed> */
    private array $cfg;
    /** @var array<string, int> */
    private array $vocab = [];
    /** @var array<int, string> */
    private array $idToToken = [];
    /** @var array<string, int> */
    private array $specialIds = [];
    /** @var array<int, true> */
    private array $skipIds = [];
    /** @var array<string, int> */
    private array $addedTokens = [];
    /** @var array<string, float> */
    private array $temperatures = [];
    private int $unkId = 0;

    private string $prefix = '##';
    private int $maxChars = 100;
    private bool $decoderCleanup = true;
    private bool $lowercase = true;
    private bool $stripAccents = true;
    private bool $cleanText = true;
    private bool $handleCjk = true;

    /** @var array<string, array{0: list<float>, 1: int, 2: int}> */
    private array $matrices = [];
    private ?DecidoraBlas $accel = null;
    private ?DecidoraKernel $kernel = null;

    private function __construct()
    {
    }

    public static function load(string $dir, ?string $blasPath = null, ?string $kernelPath = null): self
    {
        $root = rtrim($dir, "/\\");
        $metaPath = $root . DIRECTORY_SEPARATOR . 'meta.json';
        $binPath = $root . DIRECTORY_SEPARATOR . 'model.bin';
        $tokenizerPath = $root . DIRECTORY_SEPARATOR . 'tokenizer.json';
        $temperaturesPath = $root . DIRECTORY_SEPARATOR . 'temperatures.json';

        $meta = json_decode((string) file_get_contents($metaPath), true, 512, JSON_THROW_ON_ERROR);
        if (!is_array($meta) || ($meta['format'] ?? '') !== 'decidora') {
            throw new RuntimeException('Not a Decidora bundle: ' . $metaPath);
        }
        $model = new self();
        $model->raw = (string) file_get_contents($binPath);
        $model->cfg = $meta['config'];
        foreach ($meta['tensors'] as $entry) {
            $model->tensors[$entry['name']] = $entry;
        }
        $tokenizer = json_decode((string) file_get_contents($tokenizerPath), true, 512, JSON_THROW_ON_ERROR);
        $model->loadTokenizer($tokenizer);
        $model->temperatures = is_file($temperaturesPath)
            ? array_map('floatval', json_decode((string) file_get_contents($temperaturesPath), true, 512, JSON_THROW_ON_ERROR))
            : [];
        try {
            $model->accel = DecidoraBlas::create($blasPath);
        } catch (Throwable) {
            $model->accel = null;
        }
        $blas = $blasPath ?? DecidoraBlas::find();
        if ($kernelPath === null && is_file(__DIR__ . DIRECTORY_SEPARATOR . 'Kernel.php')) {
            require_once __DIR__ . DIRECTORY_SEPARATOR . 'Kernel.php';
            $kernelPath = DecidoraKernel::find();
        }
        if ($kernelPath !== null) {
            require_once __DIR__ . DIRECTORY_SEPARATOR . 'Kernel.php';
            try {
                $model->kernel = new DecidoraKernel($meta, $model->raw, $blas, $kernelPath);
            } catch (Throwable) {
                $model->kernel = null;
            }
        }
        return $model;
    }

    /** @return array<string, mixed> */
    public function config(): array
    {
        return $this->cfg;
    }

    public function blas(): ?DecidoraBlas
    {
        return $this->accel;
    }

    public function kernel(): ?DecidoraKernel
    {
        return $this->kernel;
    }

    /**
     * Answer several isolated questions about one state in one encoder pass.
     *
     * Each question is ['type' => choice|noul|score|span, 'text' => string,
     * 'options' => list<string>]. The 'task' and 'question' keys are accepted
     * as aliases.
     *
     * @param list<array<string, mixed>> $questions
     * @return list<array<string, mixed>>
     */
    public function answer(string $state, array $questions): array
    {
        $hasSpan = false;
        foreach ($questions as $question) {
            if ($this->questionType($question) === 'span') {
                $hasSpan = true;
                break;
            }
        }
        if (!empty($this->cfg['span_joint']) && $hasSpan) {
            return $this->answerJoint($state, $questions);
        }

        $encoded = $this->encodeMulti($state, $questions);
        $x = $this->forward($encoded['ids'], $encoded['positions'], $encoded['blocks']);
        $hq = $this->layerNorm(
            $x,
            'head_norm.weight',
            'head_norm.bias',
            (float) $this->cfg['head_norm_eps'],
        );
        $hidden = (int) $this->cfg['hidden_size'];
        $stateRows = [];
        foreach ($encoded['state_indices'] as $index) {
            $stateRows[] = array_slice($hq, $index * $hidden, $hidden);
        }

        $answers = [];
        foreach ($encoded['questions'] as $slotIndex => $slot) {
            $hAnswer = array_slice($hq, $slot['answer'] * $hidden, $hidden);
            $temperature = $this->temperature($slot['type']);
            if ($slot['type'] === 'choice' || $slot['type'] === 'score') {
                $answers[] = $this->choiceAnswer($hq, $hAnswer, $slot, $temperature);
            } elseif ($slot['type'] === 'noul') {
                $answers[] = $this->noulAnswer($hAnswer, $temperature);
            } else {
                $answers[] = $this->spanAnswer(
                    $hq,
                    $hAnswer,
                    $stateRows,
                    $encoded['state_ids'],
                    $temperature,
                    $slotIndex + 1,
                    $encoded['blocks'],
                );
            }
        }
        return $answers;
    }

    /**
     * One joint pass per span question, matching Python answer() fallback.
     *
     * @param list<array<string, mixed>> $questions
     * @return list<array<string, mixed>>
     */
    private function answerJoint(string $state, array $questions): array
    {
        $answers = [];
        $hidden = (int) $this->cfg['hidden_size'];
        foreach ($questions as $question) {
            $type = $this->questionType($question);
            $encoded = $this->encodeMulti($state, [$question]);
            $jointBlock = $type === 'span' ? 1 : null;
            $x = $this->forward(
                $encoded['ids'],
                $encoded['positions'],
                $encoded['blocks'],
                $jointBlock,
            );
            $hq = $this->layerNorm(
                $x,
                'head_norm.weight',
                'head_norm.bias',
                (float) $this->cfg['head_norm_eps'],
            );
            $slot = $encoded['questions'][0];
            $hAnswer = array_slice($hq, $slot['answer'] * $hidden, $hidden);
            $temperature = $this->temperature($type);
            if ($type === 'choice' || $type === 'score') {
                $answers[] = $this->choiceAnswer($hq, $hAnswer, $slot, $temperature);
            } elseif ($type === 'noul') {
                $answers[] = $this->noulAnswer($hAnswer, $temperature);
            } else {
                $stateRows = [];
                foreach ($encoded['state_indices'] as $index) {
                    $stateRows[] = array_slice($hq, $index * $hidden, $hidden);
                }
                $answers[] = $this->spanAnswer(
                    $hq,
                    $hAnswer,
                    $stateRows,
                    $encoded['state_ids'],
                    $temperature,
                    $jointBlock,
                    $encoded['blocks'],
                );
            }
        }
        return $answers;
    }

    /**
     * Convenience wrapper for one question.
     *
     * @param array<string, mixed> $question
     * @return array<string, mixed>
     */
    public function predict(string $state, array $question): array
    {
        $answers = $this->answer($state, [$question]);
        return $answers[0];
    }

    /** @return list<int> */
    public function tokenize(string $text): array
    {
        $specials = array_keys($this->addedTokens);
        if ($specials === []) {
            return $this->tokenizePlain($text);
        }
        usort($specials, static fn (string $a, string $b): int => mb_strlen($b, 'UTF-8') <=> mb_strlen($a, 'UTF-8'));
        $pattern = '/(' . implode('|', array_map(
            static fn (string $token): string => preg_quote($token, '/'),
            $specials,
        )) . ')/u';
        $parts = preg_split($pattern, $text, -1, PREG_SPLIT_DELIM_CAPTURE);
        if ($parts === false) {
            return $this->tokenizePlain($text);
        }
        $ids = [];
        foreach ($parts as $part) {
            if ($part === '') {
                continue;
            }
            if (isset($this->addedTokens[$part])) {
                $ids[] = $this->addedTokens[$part];
            } else {
                foreach ($this->tokenizePlain($part) as $id) {
                    $ids[] = $id;
                }
            }
        }
        return $ids;
    }

    /** @param list<int> $ids */
    public function decode(array $ids): string
    {
        $words = [];
        foreach ($ids as $id) {
            if (isset($this->skipIds[$id])) {
                continue;
            }
            $token = $this->idToToken[$id] ?? '[UNK]';
            if (str_starts_with($token, $this->prefix) && $words !== []) {
                $words[count($words) - 1] .= substr($token, strlen($this->prefix));
            } else {
                $words[] = $token;
            }
        }
        $text = implode(' ', $words);
        if ($this->decoderCleanup) {
            $text = preg_replace('/\s+([.,!?])/u', '$1', $text) ?? $text;
        }
        return trim($text);
    }

    // ------------------------------------------------------------- tokenizer

    /** @param array<string, mixed> $tokenizer */
    private function loadTokenizer(array $tokenizer): void
    {
        $model = $tokenizer['model'] ?? [];
        if (($model['type'] ?? '') !== 'WordPiece') {
            throw new RuntimeException('Only the WordPiece tokenizer is supported.');
        }
        foreach ($model['vocab'] as $piece => $id) {
            $this->vocab[(string) $piece] = (int) $id;
            $this->idToToken[(int) $id] = (string) $piece;
        }
        foreach ($tokenizer['added_tokens'] ?? [] as $added) {
            $content = (string) $added['content'];
            $id = (int) $added['id'];
            $this->vocab[$content] = $id;
            $this->idToToken[$id] = $content;
            $this->addedTokens[$content] = $id;
            if (($added['special'] ?? false) === true) {
                $this->skipIds[$id] = true;
            }
        }
        $this->prefix = (string) ($model['continuing_subword_prefix'] ?? '##');
        $this->maxChars = (int) ($model['max_input_chars_per_word'] ?? 100);
        $this->decoderCleanup = (bool) ($tokenizer['decoder']['cleanup'] ?? true);
        $unknown = (string) ($model['unk_token'] ?? '[UNK]');
        $this->unkId = $this->vocab[$unknown] ?? throw new RuntimeException('Tokenizer has no [UNK].');

        $normalizer = $tokenizer['normalizer'] ?? [];
        if (($normalizer['type'] ?? '') !== 'BertNormalizer') {
            throw new RuntimeException('Only the BertNormalizer is supported.');
        }
        $this->cleanText = (bool) ($normalizer['clean_text'] ?? true);
        $this->handleCjk = (bool) ($normalizer['handle_chinese_chars'] ?? true);
        $this->lowercase = (bool) ($normalizer['lowercase'] ?? true);
        $this->stripAccents = (bool) ($normalizer['strip_accents'] ?? $this->lowercase);

        $pre = $tokenizer['pre_tokenizer'] ?? [];
        if (($pre['type'] ?? '') !== 'BertPreTokenizer') {
            throw new RuntimeException('Only the BertPreTokenizer is supported.');
        }

        foreach (['[PAD]', '[UNK]', '<state>', '<choice>', '<noul>', '<score>', '<span>', '<sep>', '<opt>', '<level>', '<ans>'] as $name) {
            $id = $this->vocab[$name] ?? null;
            if ($id === null) {
                throw new RuntimeException("Tokenizer is missing special token $name.");
            }
            $this->specialIds[$name] = $id;
        }
    }

    /** @return list<int> */
    private function tokenizePlain(string $text): array
    {
        $normalized = $this->normalize($text);
        $chars = mb_str_split($normalized, 1, 'UTF-8');
        $ids = [];
        $word = [];
        foreach ($chars as $ch) {
            if ($this->isWhitespace($ch)) {
                $this->flushWord($word, $ids);
                continue;
            }
            if ($this->isPunct($ch) || $this->isCjk(mb_ord($ch, 'UTF-8'))) {
                $this->flushWord($word, $ids);
                $single = [$ch];
                $this->flushWord($single, $ids);
                continue;
            }
            $word[] = $ch;
        }
        $this->flushWord($word, $ids);
        return $ids;
    }

    /** @param list<string> $word @param list<int> $ids */
    private function flushWord(array &$word, array &$ids): void
    {
        if ($word === []) {
            return;
        }
        $text = implode('', $word);
        $word = [];
        $n = mb_strlen($text, 'UTF-8');
        if ($n > $this->maxChars) {
            $ids[] = $this->unkId;
            return;
        }
        $chars = mb_str_split($text, 1, 'UTF-8');
        $start = 0;
        while ($start < $n) {
            $end = $n;
            $found = null;
            while ($start < $end) {
                $piece = implode('', array_slice($chars, $start, $end - $start));
                if ($start > 0) {
                    $piece = $this->prefix . $piece;
                }
                if (isset($this->vocab[$piece])) {
                    $found = $this->vocab[$piece];
                    break;
                }
                $end--;
            }
            if ($found === null) {
                $ids[] = $this->unkId;
                return;
            }
            $ids[] = $found;
            $start = $end;
        }
    }

    private function normalize(string $text): string
    {
        $out = '';
        foreach (mb_str_split($text, 1, 'UTF-8') as $ch) {
            $cp = mb_ord($ch, 'UTF-8');
            if ($cp === 0 || $cp === 0xFFFD) {
                continue;
            }
            if ($this->cleanText) {
                if ($ch === "\t" || $ch === "\n" || $ch === "\r") {
                    $out .= ' ';
                    continue;
                }
                if (preg_match('/^[\p{Cc}\p{Cf}]$/u', $ch) === 1) {
                    continue;
                }
                if ($this->isWhitespace($ch)) {
                    $out .= ' ';
                    continue;
                }
            }
            if ($this->handleCjk && $this->isCjk($cp)) {
                $out .= ' ' . $ch . ' ';
                continue;
            }
            if ($this->stripAccents) {
                foreach ($this->decompose($ch) as $part) {
                    if (preg_match('/^\p{Mn}$/u', $part) === 1) {
                        continue;
                    }
                    $out .= $this->lowercase ? mb_strtolower($part, 'UTF-8') : $part;
                }
            } else {
                $out .= $this->lowercase ? mb_strtolower($ch, 'UTF-8') : $ch;
            }
        }
        return $out;
    }

    /** @return list<string> */
    private function decompose(string $ch): array
    {
        if (class_exists('Normalizer')) {
            $nfd = Normalizer::normalize($ch, Normalizer::FORM_D);
            if (is_string($nfd) && $nfd !== '') {
                return mb_str_split($nfd, 1, 'UTF-8');
            }
        }
        $fallback = self::ACCENT_FALLBACK[$ch] ?? null;
        if ($fallback !== null) {
            return mb_str_split($fallback, 1, 'UTF-8');
        }
        if (function_exists('iconv')) {
            $ascii = @iconv('UTF-8', 'ASCII//TRANSLIT//IGNORE', $ch);
            if (is_string($ascii) && $ascii !== '' && $ascii !== $ch) {
                return [$ascii];
            }
        }
        return [$ch];
    }

    private const ACCENT_FALLBACK = [
        'À' => 'A', 'Á' => 'A', 'Â' => 'A', 'Ã' => 'A', 'Ä' => 'A', 'Å' => 'A',
        'Æ' => 'AE', 'Ç' => 'C', 'È' => 'E', 'É' => 'E', 'Ê' => 'E', 'Ë' => 'E',
        'Ì' => 'I', 'Í' => 'I', 'Î' => 'I', 'Ï' => 'I', 'Ð' => 'D', 'Ñ' => 'N',
        'Ò' => 'O', 'Ó' => 'O', 'Ô' => 'O', 'Õ' => 'O', 'Ö' => 'O', 'Ø' => 'O',
        'Ù' => 'U', 'Ú' => 'U', 'Û' => 'U', 'Ü' => 'U', 'Ý' => 'Y', 'Þ' => 'TH',
        'ß' => 'ss', 'à' => 'a', 'á' => 'a', 'â' => 'a', 'ã' => 'a', 'ä' => 'a',
        'å' => 'a', 'æ' => 'ae', 'ç' => 'c', 'è' => 'e', 'é' => 'e', 'ê' => 'e',
        'ë' => 'e', 'ì' => 'i', 'í' => 'i', 'î' => 'i', 'ï' => 'i', 'ð' => 'd',
        'ñ' => 'n', 'ò' => 'o', 'ó' => 'o', 'ô' => 'o', 'õ' => 'o', 'ö' => 'o',
        'ø' => 'o', 'ù' => 'u', 'ú' => 'u', 'û' => 'u', 'ü' => 'u', 'ý' => 'y',
        'þ' => 'th', 'ÿ' => 'y', 'Ā' => 'A', 'ā' => 'a', 'Ă' => 'A', 'ă' => 'a',
        'Ą' => 'A', 'ą' => 'a', 'Ć' => 'C', 'ć' => 'c', 'Č' => 'C', 'č' => 'c',
        'Ď' => 'D', 'ď' => 'd', 'Ē' => 'E', 'ē' => 'e', 'Ė' => 'E', 'ė' => 'e',
        'Ę' => 'E', 'ę' => 'e', 'Ě' => 'E', 'ě' => 'e', 'Ğ' => 'G', 'ğ' => 'g',
        'Ī' => 'I', 'ī' => 'i', 'Į' => 'I', 'į' => 'i', 'İ' => 'I', 'ı' => 'i',
        'Ł' => 'L', 'ł' => 'l', 'Ń' => 'N', 'ń' => 'n', 'Ņ' => 'N', 'ņ' => 'n',
        'Ň' => 'N', 'ň' => 'n', 'Ō' => 'O', 'ō' => 'o', 'Ő' => 'O', 'ő' => 'o',
        'Œ' => 'OE', 'œ' => 'oe', 'Ř' => 'R', 'ř' => 'r', 'Ś' => 'S', 'ś' => 's',
        'Ş' => 'S', 'ş' => 's', 'Š' => 'S', 'š' => 's', 'Ţ' => 'T', 'ţ' => 't',
        'Ť' => 'T', 'ť' => 't', 'Ū' => 'U', 'ū' => 'u', 'Ů' => 'U', 'ů' => 'u',
        'Ű' => 'U', 'ű' => 'u', 'Ų' => 'U', 'ų' => 'u', 'Ÿ' => 'Y', 'Ź' => 'Z',
        'ź' => 'z', 'Ż' => 'Z', 'ż' => 'z', 'Ž' => 'Z', 'ž' => 'z',
    ];

    private function isWhitespace(string $ch): bool
    {
        return $ch === ' '
            || preg_match('/^[\p{Zs}\p{Zl}\p{Zp}]$/u', $ch) === 1;
    }

    private function isPunct(string $ch): bool
    {
        $cp = mb_ord($ch, 'UTF-8');
        if (($cp >= 33 && $cp <= 47) || ($cp >= 58 && $cp <= 64)
            || ($cp >= 91 && $cp <= 96) || ($cp >= 123 && $cp <= 126)) {
            return true;
        }
        return preg_match('/^\p{P}$/u', $ch) === 1;
    }

    private function isCjk(int $cp): bool
    {
        return ($cp >= 0x4E00 && $cp <= 0x9FFF) || ($cp >= 0x3400 && $cp <= 0x4DBF)
            || ($cp >= 0x20000 && $cp <= 0x2A6DF) || ($cp >= 0x2A700 && $cp <= 0x2B73F)
            || ($cp >= 0x2B740 && $cp <= 0x2B81F) || ($cp >= 0x2B820 && $cp <= 0x2CEAF)
            || ($cp >= 0xF900 && $cp <= 0xFAFF) || ($cp >= 0x2F800 && $cp <= 0x2FA1F);
    }

    // --------------------------------------------------------------- request

    /**
     * @param list<array<string, mixed>> $questions
     * @return array{ids: list<int>, positions: list<int>, blocks: list<int>, state_indices: list<int>, state_ids: list<int>, questions: list<array<string, mixed>>}
     */
    private function encodeMulti(string $state, array $questions): array
    {
        if ($questions === []) {
            throw new InvalidArgumentException('At least one question is required.');
        }
        $stateIds = array_slice($this->tokenize($state), 0, (int) $this->cfg['state_max'] - 1);
        $ids = [$this->specialIds['<state>']];
        $positions = [0];
        $blocks = [0];
        $stateIndices = [];
        foreach ($stateIds as $offset => $stateId) {
            $stateIndices[] = count($ids);
            $ids[] = $stateId;
            $positions[] = $offset + 1;
            $blocks[] = 0;
        }

        $slots = [];
        $questionBase = !empty($this->cfg['separate_positions']) ? 0 : (int) $this->cfg['p_q'];
        foreach (array_values($questions) as $index => $question) {
            [$tokens, $optionOffsets, $answerOffset] = $this->questionTokens($question, $index + 1);
            $start = count($ids);
            foreach ($tokens as $offset => $token) {
                $ids[] = $token;
                $positions[] = $questionBase + $offset;
                $blocks[] = $index + 1;
            }
            if ($questionBase + count($tokens) > (int) $this->cfg['max_positions']) {
                throw new InvalidArgumentException('Question positions exceed max_positions.');
            }
            $type = $this->questionType($question);
            $slots[] = [
                'type' => $type,
                'block' => $index + 1,
                'answer' => $start + $answerOffset,
                'options' => array_map(static fn (int $value): int => $start + $value, $optionOffsets),
            ];
        }

        return [
            'ids' => $ids,
            'positions' => $positions,
            'blocks' => $blocks,
            'state_indices' => $stateIndices,
            'state_ids' => $stateIds,
            'questions' => $slots,
        ];
    }

    /** @param array<string, mixed> $question */
    private function questionType(array $question): string
    {
        $type = (string) ($question['type'] ?? $question['task'] ?? '');
        if (!in_array($type, self::TASKS, true)) {
            throw new InvalidArgumentException("Unknown question type '$type'.");
        }
        return $type;
    }

    /**
     * @param array<string, mixed> $question
     * @return array{0: list<int>, 1: list<int>, 2: int}
     */
    private function questionTokens(array $question, int $index): array
    {
        $type = $this->questionType($question);
        $text = (string) ($question['text'] ?? $question['question'] ?? '');
        $options = $question['options'] ?? [];
        if (!is_array($options)) {
            throw new InvalidArgumentException("Question $index options must be a list.");
        }
        $count = count($options);
        if (($type === 'choice' || $type === 'score') && ($count < 2 || $count > (int) $this->cfg['option_max'])) {
            throw new InvalidArgumentException(
                "Question $index needs 2 to {$this->cfg['option_max']} options, not $count.",
            );
        }
        if (($type === 'noul' || $type === 'span') && $count !== 0) {
            throw new InvalidArgumentException("Question $index is a $type question and takes no options.");
        }

        $questionIds = $this->tokenize($text);
        $optionIds = [];
        foreach ($options as $option) {
            if (!is_string($option)) {
                throw new InvalidArgumentException("Question $index options must be strings.");
            }
            $optionIds[] = $this->tokenize($option);
        }
        $fixed = 1 + ($count > 0 ? 1 : 0) + 1;
        foreach ($optionIds as $ids) {
            $fixed += count($ids) + 1;
        }
        if ($fixed + count($questionIds) > (int) $this->cfg['question_max']) {
            throw new InvalidArgumentException(
                "Question $index is too long (" . ($fixed + count($questionIds))
                . " tokens, max {$this->cfg['question_max']}).",
            );
        }

        $tokens = [$this->specialIds[self::TASK_MARKERS[$type]]];
        foreach ($questionIds as $id) {
            $tokens[] = $id;
        }
        $optionOffsets = [];
        if ($count > 0) {
            $tokens[] = $this->specialIds['<sep>'];
            $marker = $type === 'score' ? '<level>' : '<opt>';
            foreach ($optionIds as $ids) {
                foreach ($ids as $id) {
                    $tokens[] = $id;
                }
                $optionOffsets[] = count($tokens);
                $tokens[] = $this->specialIds[$marker];
            }
        }
        $answerOffset = count($tokens);
        $tokens[] = $this->specialIds['<ans>'];
        return [$tokens, $optionOffsets, $answerOffset];
    }

    // ---------------------------------------------------------------- forward

    /**
     * @param list<int> $ids
     * @param list<int> $positions
     * @param list<int> $blocks
     * @return list<float>
     */
    private function forward(
        array $ids,
        array $positions,
        array $blocks,
        ?int $jointBlock = null,
    ): array
    {
        if ($this->kernel !== null && $jointBlock === null) {
            return $this->kernel->forward($ids, $positions, $blocks);
        }
        $hidden = (int) $this->cfg['hidden_size'];
        $embDim = (int) $this->cfg['emb_dim'];
        $length = count($ids);
        $word = $this->embeddingRows('word.weight', $ids);
        if (!empty($this->cfg['separate_positions'])) {
            $statePosition = $this->embeddingRows('state_position.weight', $positions);
            $questionPosition = $this->embeddingRows('question_position.weight', $positions);
        } else {
            $position = $this->embeddingRows('position.weight', $positions);
        }
        $type0 = $this->vector('type0');

        $x = array_fill(0, $length * $embDim, 0.0);
        for ($t = 0; $t < $length; $t++) {
            $base = $t * $embDim;
            $row = !empty($this->cfg['separate_positions'])
                ? (($blocks[$t] === 0) ? $statePosition : $questionPosition)
                : $position;
            for ($i = 0; $i < $embDim; $i++) {
                $x[$base + $i] = $word[$base + $i] + $row[$base + $i] + $type0[$i];
            }
        }
        $x = $this->layerNorm($x, 'emb_norm.weight', 'emb_norm.bias', (float) $this->cfg['layer_norm_eps']);
        $x = $this->linear($x, $length, 'proj.weight', 'proj.bias');

        $heads = (int) $this->cfg['num_heads'];
        $headDim = intdiv($hidden, $heads);
        $scale = 1.0 / sqrt((float) $headDim);
        for ($layer = 0; $layer < (int) $this->cfg['num_layers']; $layer++) {
            $prefix = "blocks.$layer.";
            $q = $this->linear($x, $length, $prefix . 'q.weight', $prefix . 'q.bias');
            $k = $this->linear($x, $length, $prefix . 'k.weight', $prefix . 'k.bias');
            $v = $this->linear($x, $length, $prefix . 'v.weight', $prefix . 'v.bias');
            $context = $this->attention(
                $q, $k, $v, $blocks, $heads, $headDim, $hidden, $scale, $jointBlock,
            );
            $x = $this->layerNorm(
                $this->addFlat($x, $this->linear($context, $length, $prefix . 'o.weight', $prefix . 'o.bias')),
                $prefix . 'ln1.weight',
                $prefix . 'ln1.bias',
                (float) $this->cfg['layer_norm_eps'],
            );
            $feed = $this->gelu($this->linear($x, $length, $prefix . 'fc.weight', $prefix . 'fc.bias'));
            $x = $this->layerNorm(
                $this->addFlat($x, $this->linear($feed, $length, $prefix . 'fc2.weight', $prefix . 'fc2.bias')),
                $prefix . 'ln2.weight',
                $prefix . 'ln2.bias',
                (float) $this->cfg['layer_norm_eps'],
            );
        }
        return $x;
    }

    /**
     * @param list<float> $q
     * @param list<float> $k
     * @param list<float> $v
     * @param list<int> $blocks
     * @return list<float>
     */
    private function attention(
        array $q,
        array $k,
        array $v,
        array $blocks,
        int $heads,
        int $headDim,
        int $hidden,
        float $scale,
        ?int $jointBlock = null,
    ): array {
        $length = count($blocks);
        $context = array_fill(0, $length * $hidden, 0.0);

        for ($head = 0; $head < $heads; $head++) {
            $offset = $head * $headDim;
            $scores = [];
            for ($i = 0; $i < $length; $i++) {
                $block = $blocks[$i];
                $qBase = $i * $hidden + $offset;
                for ($j = 0; $j < $length; $j++) {
                    $allowed = $block === $blocks[$j]
                        || ($block !== 0 && $blocks[$j] === 0);
                    if (!$allowed && $jointBlock !== null) {
                        $allowed = ($block === 0 && $blocks[$j] === $jointBlock)
                            || ($block === $jointBlock && $blocks[$j] === 0);
                    }
                    if (!$allowed) {
                        $scores[] = -1.0e9;
                        continue;
                    }
                    $kBase = $j * $hidden + $offset;
                    $dot = 0.0;
                    for ($t = 0; $t < $headDim; $t++) {
                        $dot += $q[$qBase + $t] * $k[$kBase + $t];
                    }
                    $scores[] = $dot * $scale;
                }
            }

            for ($i = 0; $i < $length; $i++) {
                $rowBase = $i * $length;
                $max = $scores[$rowBase];
                for ($j = 1; $j < $length; $j++) {
                    if ($scores[$rowBase + $j] > $max) {
                        $max = $scores[$rowBase + $j];
                    }
                }
                $sum = 0.0;
                for ($j = 0; $j < $length; $j++) {
                    $value = exp($scores[$rowBase + $j] - $max);
                    $scores[$rowBase + $j] = $value;
                    $sum += $value;
                }
                if ($sum > 0.0) {
                    $inv = 1.0 / $sum;
                    $outBase = $i * $hidden + $offset;
                    for ($j = 0; $j < $length; $j++) {
                        $probability = $scores[$rowBase + $j] * $inv;
                        if ($probability === 0.0) {
                            continue;
                        }
                        $vBase = $j * $hidden + $offset;
                        for ($t = 0; $t < $headDim; $t++) {
                            $context[$outBase + $t] += $probability * $v[$vBase + $t];
                        }
                    }
                }
            }
        }
        return $context;
    }

    /**
     * @param list<float> $x M x K flat
     * @return list<float> M x N flat
     */
    private function linear(array $x, int $m, string $name, ?string $biasName = null): array
    {
        [$weight, $n, $k] = $this->matrix($name);
        $bias = $biasName !== null ? $this->vector($biasName) : null;
        if ($this->accel !== null) {
            $result = $this->accel->linear($x, $m, $k, $name, $weight, $n, $bias);
            if ($n * $k > 16384) {
                unset($this->matrices[$name]);
            }
            return $result;
        }
        $out = array_fill(0, $m * $n, 0.0);
        for ($row = 0; $row < $m; $row++) {
            $xBase = $row * $k;
            $oBase = $row * $n;
            for ($o = 0; $o < $n; $o++) {
                $sum = $bias !== null ? $bias[$o] : 0.0;
                $wBase = $o * $k;
                for ($i = 0; $i < $k; $i++) {
                    $sum += $x[$xBase + $i] * $weight[$wBase + $i];
                }
                $out[$oBase + $o] = $sum;
            }
        }
        if ($n * $k > 16384) {
            unset($this->matrices[$name]);
        }
        return $out;
    }

    /**
     * @param list<float> $x flat rows
     * @return list<float>
     */
    private function layerNorm(array $x, string $weightName, string $biasName, float $eps): array
    {
        $weight = $this->vector($weightName);
        $bias = $this->vector($biasName);
        $width = count($weight);
        $rows = intdiv(count($x), $width);
        $out = array_fill(0, count($x), 0.0);
        for ($row = 0; $row < $rows; $row++) {
            $base = $row * $width;
            $mean = 0.0;
            for ($i = 0; $i < $width; $i++) {
                $mean += $x[$base + $i];
            }
            $mean /= $width;
            $variance = 0.0;
            for ($i = 0; $i < $width; $i++) {
                $delta = $x[$base + $i] - $mean;
                $variance += $delta * $delta;
            }
            $variance /= $width;
            $scale = 1.0 / sqrt($variance + $eps);
            for ($i = 0; $i < $width; $i++) {
                $out[$base + $i] = ($x[$base + $i] - $mean) * $scale * $weight[$i] + $bias[$i];
            }
        }
        return $out;
    }

    /** @param list<float> $x @return list<float> */
    private function gelu(array $x): array
    {
        $out = [];
        foreach ($x as $value) {
            $out[] = 0.5 * $value * (1.0 + $this->erf($value * M_SQRT1_2));
        }
        return $out;
    }

    /** Abramowitz-Stegun 7.1.26, max error about 1.5e-7. */
    private function erf(float $x): float
    {
        $sign = $x < 0.0 ? -1.0 : 1.0;
        $absolute = abs($x);
        $t = 1.0 / (1.0 + 0.3275911 * $absolute);
        $poly = (((((1.061405429 * $t - 1.453152027) * $t) + 1.421413741) * $t
            - 0.284496736) * $t + 0.254829592) * $t;
        return $sign * (1.0 - $poly * exp(-$absolute * $absolute));
    }

    // ------------------------------------------------------------------ heads

    /**
     * @param list<float> $hq
     * @param list<float> $hAnswer
     * @param array<string, mixed> $slot
     * @return array<string, mixed>
     */
    private function choiceAnswer(array $hq, array $hAnswer, array $slot, float $temperature): array
    {
        $task = $slot['type'];
        $hidden = (int) $this->cfg['hidden_size'];
        $headDim = (int) $this->cfg['head_dim'];
        $query = $this->matVec($hAnswer, $task . '.question.weight');
        $scale = exp($this->scalar($task . '.scale'));
        $logits = [];
        foreach ($slot['options'] as $index) {
            $option = $this->matVec(array_slice($hq, $index * $hidden, $hidden), $task . '.option.weight');
            $logits[] = $scale * $this->dot($query, $option) / sqrt((float) $headDim);
        }
        $probabilities = $this->softmax($logits, $temperature);
        $count = count($probabilities);
        $entropy = 0.0;
        foreach ($probabilities as $probability) {
            if ($probability > 0.0) {
                $entropy -= $probability * log($probability);
            }
        }
        $result = [
            'type' => $task,
            'probabilities' => $probabilities,
            'pick' => $this->argmax($probabilities),
            'confidence' => $count > 1 ? 1.0 - $entropy / log((float) $count) : 1.0,
        ];
        if ($task === 'score' && $count > 1) {
            $score = 0.0;
            foreach ($probabilities as $index => $probability) {
                $score += $probability * $index / ($count - 1);
            }
            $result['score'] = $score;
        }
        return $result;
    }

    /** @param list<float> $hAnswer @return array<string, mixed> */
    private function noulAnswer(array $hAnswer, float $temperature): array
    {
        [$weight, , $width] = $this->matrix('noul.proj.weight');
        $bias = $this->vector('noul.proj.bias');
        $logit = 0.0;
        for ($i = 0; $i < $width; $i++) {
            $logit += $hAnswer[$i] * $weight[$i];
        }
        $logit += $bias[0];
        return ['type' => 'noul', 'p' => 1.0 / (1.0 + exp(-$logit / $temperature))];
    }

    /**
     * @param list<float> $hq
     * @param list<float> $hAnswer
     * @param list<list<float>> $stateRows
     * @param list<int> $stateIds
     * @return array<string, mixed>
     */
    private function spanAnswer(
        array $hq,
        array $hAnswer,
        array $stateRows,
        array $stateIds,
        float $temperature,
        ?int $jointBlock = null,
        ?array $blocks = null,
    ): array {
        $stateLength = count($stateRows);
        if ($stateLength === 0) {
            return ['type' => 'span', 'tok' => [0, -1], 'text' => '', 'p_present' => 0.0, 'p_span' => 0.0];
        }
        $hidden = (int) $this->cfg['hidden_size'];
        $headDim = (int) $this->cfg['head_dim'];
        $scale = 1.0 / sqrt((float) $headDim);

        if (!empty($this->cfg['span_v2']) && $jointBlock !== null && $blocks !== null) {
            $T = count($blocks);
            $stateFlat = $this->flattenRows($stateRows);
            $crossQuery = $this->linear(
                $stateFlat, $stateLength, 'span.cross_query.weight',
            );
            $crossKey = $this->linear($hq, $T, 'span.cross_key.weight');
            $crossValue = $this->linear($hq, $T, 'span.cross_value.weight');
            $questionPositions = [];
            for ($j = 0; $j < $T; $j++) {
                if ($blocks[$j] === $jointBlock) $questionPositions[] = $j;
            }
            $context = array_fill(0, $stateLength * $hidden, 0.0);
            $crossScale = 1.0 / sqrt((float) $hidden);
            for ($row = 0; $row < $stateLength; $row++) {
                $scores = [];
                $max = -INF;
                foreach ($questionPositions as $j) {
                    $dot = 0.0;
                    $qBase = $row * $hidden;
                    $kBase = $j * $hidden;
                    for ($i = 0; $i < $hidden; $i++) {
                        $dot += $crossQuery[$qBase + $i] * $crossKey[$kBase + $i];
                    }
                    $score = $dot * $crossScale;
                    $scores[] = $score;
                    if ($score > $max) $max = $score;
                }
                $sum = 0.0;
                foreach ($scores as $index => $score) {
                    $value = exp($score - $max);
                    $scores[$index] = $value;
                    $sum += $value;
                }
                foreach ($questionPositions as $index => $j) {
                    $probability = $scores[$index] / $sum;
                    $vBase = $j * $hidden;
                    $outBase = $row * $hidden;
                    for ($i = 0; $i < $hidden; $i++) {
                        $context[$outBase + $i] += $probability * $crossValue[$vBase + $i];
                    }
                }
            }
            $cross = $this->linear($context, $stateLength, 'span.cross_out.weight');
            for ($i = 0; $i < $stateLength * $hidden; $i++) {
                $cross[$i] += $stateFlat[$i];
            }
            $conditioned = $this->layerNorm(
                $cross,
                'span.cross_norm.weight',
                'span.cross_norm.bias',
                (float) $this->cfg['layer_norm_eps'],
            );
            $stateRows = [];
            for ($row = 0; $row < $stateLength; $row++) {
                $stateRows[] = array_slice($conditioned, $row * $hidden, $hidden);
            }
        }

        $startQuestion = $this->matVec($hAnswer, 'span.start_question.weight');
        $startKeys = $this->linear($this->flattenRows($stateRows), $stateLength, 'span.start_key.weight');
        [$nullWeight, , $nullWidth] = $this->matrix('span.start_null.weight');
        $nullBias = $this->vector('span.start_null.bias');
        $null = $nullBias[0];
        for ($i = 0; $i < $nullWidth; $i++) {
            $null += $hAnswer[$i] * $nullWeight[$i];
        }

        $startLogits = [$null];
        for ($row = 0; $row < $stateLength; $row++) {
            $base = $row * $headDim;
            $dot = 0.0;
            for ($i = 0; $i < $headDim; $i++) {
                $dot += $startKeys[$base + $i] * $startQuestion[$i];
            }
            $startLogits[] = $dot * $scale;
        }
        $start = $this->argmax(array_slice($startLogits, 1));
        $logStart = $this->logSoftmax($startLogits, $temperature);
        if (!empty($this->cfg['span_joint']) || !empty($this->cfg['span_null'])) {
            $best = -INF;
            for ($row = 0; $row < $stateLength; $row++) {
                if ($startLogits[1 + $row] > $best) $best = $startLogits[1 + $row];
            }
            if ($startLogits[0] >= $best) {
                return [
                    'type' => 'span',
                    'tok' => [0, -1],
                    'text' => '',
                    'p_present' => 1.0 - exp($logStart[0]),
                    'p_span' => 0.0,
                ];
            }
        }

        $endQuestion = $this->matVec($hAnswer, 'span.end_question.weight');
        $endStart = $this->matVec($stateRows[$start], 'span.end_start.weight');
        $endQuery = [];
        for ($i = 0; $i < $headDim; $i++) {
            $endQuery[] = $endQuestion[$i] + $endStart[$i];
        }
        $endKeys = $this->linear($this->flattenRows($stateRows), $stateLength, 'span.end_key.weight');
        $spanMax = (int) $this->cfg['span_max'];
        $endLogits = array_fill(0, $stateLength, -1.0e9);
        for ($row = $start; $row < min($stateLength, $start + $spanMax); $row++) {
            $base = $row * $headDim;
            $dot = 0.0;
            for ($i = 0; $i < $headDim; $i++) {
                $dot += $endKeys[$base + $i] * $endQuery[$i];
            }
            $endLogits[$row] = $dot * $scale;
        }
        $end = $this->argmax($endLogits);
        $logEnd = $this->logSoftmax($endLogits, $temperature);

        $text = $this->decode(array_slice($stateIds, $start, $end - $start + 1));
        return [
            'type' => 'span',
            'tok' => [$start, $end],
            'text' => $text,
            'p_present' => 1.0 - exp($logStart[0]),
            'p_span' => exp($logStart[1 + $start] + $logEnd[$end]),
        ];
    }

    /** @param list<float> $hAnswer @return list<float> */
    private function matVec(array $hAnswer, string $name): array
    {
        [$weight, $rows, $width] = $this->matrix($name);
        $out = [];
        for ($row = 0; $row < $rows; $row++) {
            $base = $row * $width;
            $sum = 0.0;
            for ($i = 0; $i < $width; $i++) {
                $sum += $hAnswer[$i] * $weight[$base + $i];
            }
            $out[] = $sum;
        }
        return $out;
    }

    // ------------------------------------------------------------- arithmetic

    /** @param list<float> $values @return list<float> */
    private function softmax(array $values, float $temperature): array
    {
        $max = max($values);
        $exponents = [];
        $sum = 0.0;
        foreach ($values as $value) {
            $exponent = exp(($value - $max) / $temperature);
            $exponents[] = $exponent;
            $sum += $exponent;
        }
        return array_map(static fn (float $value): float => $value / $sum, $exponents);
    }

    /** @param list<float> $values @return list<float> */
    private function logSoftmax(array $values, float $temperature): array
    {
        $max = max($values);
        $sum = 0.0;
        foreach ($values as $value) {
            $sum += exp(($value - $max) / $temperature);
        }
        $logSum = log($sum);
        return array_map(
            static fn (float $value): float => ($value - $max) / $temperature - $logSum,
            $values,
        );
    }

    /** @param list<float> $values */
    private function argmax(array $values): int
    {
        $best = 0;
        $bestValue = $values[0];
        $count = count($values);
        for ($i = 1; $i < $count; $i++) {
            if ($values[$i] > $bestValue) {
                $bestValue = $values[$i];
                $best = $i;
            }
        }
        return $best;
    }

    /** @param list<float> $a @param list<float> $b */
    private function dot(array $a, array $b): float
    {
        $sum = 0.0;
        $count = count($a);
        for ($i = 0; $i < $count; $i++) {
            $sum += $a[$i] * $b[$i];
        }
        return $sum;
    }

    /** @param list<float> $a @param list<float> $b @return list<float> */
    private function addFlat(array $a, array $b): array
    {
        $out = [];
        $count = count($a);
        for ($i = 0; $i < $count; $i++) {
            $out[] = $a[$i] + $b[$i];
        }
        return $out;
    }

    /** @param list<list<float>> $rows @return list<float> */
    private function flattenRows(array $rows): array
    {
        $out = [];
        foreach ($rows as $row) {
            foreach ($row as $value) {
                $out[] = $value;
            }
        }
        return $out;
    }

    private function temperature(string $task): float
    {
        $value = (float) ($this->temperatures[$task] ?? 1.0);
        return $value > 0.0 ? $value : 1.0;
    }

    // ---------------------------------------------------------------- tensors

    /**
     * @return array{0: list<float>, 1: int, 2: int}
     */
    private function matrix(string $name): array
    {
        if (isset($this->matrices[$name])) {
            return $this->matrices[$name];
        }
        $entry = $this->tensors[$name] ?? throw new RuntimeException("Missing tensor $name");
        $shape = $entry['shape'];
        $dtype = $entry['dtype'];
        $rows = count($shape) >= 2 ? (int) $shape[0] : 1;
        $cols = count($shape) >= 2 ? (int) $shape[1] : (int) ($shape[0] ?? 1);
        if ($dtype === 'f32') {
            $count = $rows * $cols;
            /** @var list<float> $data */
            $data = array_values(unpack('g' . $count, substr($this->raw, (int) $entry['offset'], $count * 4)));
        } elseif ($dtype === 'q4') {
            $data = [];
            for ($row = 0; $row < $rows; $row++) {
                foreach ($this->q4Row($entry, $row) as $value) {
                    $data[] = $value;
                }
            }
        } elseif ($dtype === 'int8') {
            $data = [];
            for ($row = 0; $row < $rows; $row++) {
                foreach ($this->int8Row($entry, $row) as $value) {
                    $data[] = $value;
                }
            }
        } else {
            throw new RuntimeException("Unsupported dtype $dtype for $name");
        }
        return $this->matrices[$name] = [$data, $rows, $cols];
    }

    /** @return list<float> */
    private function vector(string $name): array
    {
        $entry = $this->tensors[$name] ?? throw new RuntimeException("Missing tensor $name");
        $count = (int) array_product($entry['shape']);
        if ($entry['dtype'] === 'f32') {
            return array_values(unpack('g' . $count, substr($this->raw, (int) $entry['offset'], $count * 4)));
        }
        [$data, , $cols] = $this->matrix($name);
        return array_slice($data, 0, $cols);
    }

    private function scalar(string $name): float
    {
        return $this->vector($name)[0];
    }

    /**
     * @param list<int> $ids
     * @return list<float> count(ids) x cols flat
     */
    private function embeddingRows(string $name, array $ids): array
    {
        $entry = $this->tensors[$name] ?? throw new RuntimeException("Missing tensor $name");
        $cols = (int) $entry['shape'][1];
        $out = [];
        foreach ($ids as $id) {
            if ($id < 0 || $id >= (int) $entry['shape'][0]) {
                throw new RuntimeException("Embedding id $id is outside $name");
            }
            if ($entry['dtype'] === 'q4') {
                foreach ($this->q4Row($entry, $id) as $value) {
                    $out[] = $value;
                }
            } elseif ($entry['dtype'] === 'int8') {
                foreach ($this->int8Row($entry, $id) as $value) {
                    $out[] = $value;
                }
            } else {
                $offset = (int) $entry['offset'] + $id * $cols * 4;
                foreach (array_values(unpack('g' . $cols, substr($this->raw, $offset, $cols * 4))) as $value) {
                    $out[] = $value;
                }
            }
        }
        return $out;
    }

    /** @param array<string, mixed> $entry @return list<float> */
    private function q4Row(array $entry, int $row): array
    {
        $cols = (int) $entry['shape'][1];
        $blocks = intdiv($cols, self::BLOCK);
        $rowBytes = $blocks * intdiv(self::BLOCK, 2);
        $dataOffset = (int) $entry['offset'] + $row * $rowBytes;
        $scaleOffset = (int) $entry['scale_offset'] + $row * $blocks * 2;
        $out = [];
        for ($block = 0; $block < $blocks; $block++) {
            $bits = unpack('v', $this->raw, $scaleOffset + $block * 2)[1];
            $scale = unpack('g', pack('V', ($bits << 16) & 0xFFFFFFFF))[1];
            $bytes = unpack('C16', $this->raw, $dataOffset + $block * 16);
            for ($k = 1; $k <= 16; $k++) {
                $out[] = (($bytes[$k] & 15) - 8) * $scale;
            }
            for ($k = 1; $k <= 16; $k++) {
                $out[] = (($bytes[$k] >> 4) - 8) * $scale;
            }
        }
        return $out;
    }

    /** @param array<string, mixed> $entry @return list<float> */
    private function int8Row(array $entry, int $row): array
    {
        $cols = (int) $entry['shape'][1];
        $values = unpack('c' . $cols, $this->raw, (int) $entry['offset'] + $row * $cols);
        $scale = unpack('g', $this->raw, (int) $entry['scale_offset'] + $row * 4)[1];
        $out = [];
        for ($i = 1; $i <= $cols; $i++) {
            $out[] = $values[$i] * $scale;
        }
        return $out;
    }
}
