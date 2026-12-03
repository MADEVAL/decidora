<?php
declare(strict_types=1);

/**
 * Decidora Guard: pure-PHP port of the hashed n-gram spam model.
 *
 * Reference: src/decidora/guard.py and ports/js/guard.mjs.
 * The model is a single float32 weight per FNV-1a bucket, mean-pooled, plus a
 * scalar bias. No C kernel, no BLAS, no torch.
 *
 * Requires ext-intl for NFKC normalization and ext-mbstring for Unicode.
 */
final class DecidoraGuard
{
    private const FORMAT = 'decidora-guard';
    private const MAX_INPUT_CHARS = 200000;
    private const FNV_OFFSET_HI = 0xcbf29ce4;
    private const FNV_OFFSET_LO = 0x84222325;
    private const WS = '[\s\p{Z}\x{001C}-\x{001F}\x{0085}]';
    private const SHORTENERS = [
        'bit.ly', 'tinyurl.com', 't.co', 'goo.gl', 'ow.ly',
        'is.gd', 'buff.ly', 'cutt.ly', 'rb.gy', 'shorturl.at',
    ];
    private const SCRIPT_NAMES = ['latin', 'cyrillic', 'cjk', 'arabic', 'devanagari', 'other'];

    private string $bin;
    private int $buckets;
    private int $maxChars;
    private int $chunkChars;
    private int $chunkStride;
    private float $bias;
    /** @var array<string, mixed> */
    private array $calibration;
    /** @var array<string, mixed> */
    private array $policy;

    private function __construct()
    {
    }

    public static function load(string $dir): self
    {
        if (!class_exists('Normalizer')) {
            throw new RuntimeException('Guard needs ext-intl for NFKC normalization.');
        }
        $root = rtrim($dir, '/\\');
        $metaPath = $root . DIRECTORY_SEPARATOR . 'meta.json';
        $binPath = $root . DIRECTORY_SEPARATOR . 'model.bin';
        $meta = json_decode((string) file_get_contents($metaPath), true, 512, JSON_THROW_ON_ERROR);
        if (!is_array($meta) || ($meta['format'] ?? '') !== self::FORMAT) {
            throw new RuntimeException('Not a Guard bundle: ' . $metaPath);
        }
        if (($meta['dtype'] ?? '') !== 'float32') {
            throw new RuntimeException('Guard meta: unsupported dtype.');
        }
        if (isset($meta['byte_order']) && $meta['byte_order'] !== 'little') {
            throw new RuntimeException('Guard meta: unsupported byte order.');
        }

        $model = new self();
        $model->buckets = (int) $meta['buckets'];
        if ($model->buckets <= 0 || ($model->buckets & ($model->buckets - 1)) !== 0) {
            throw new RuntimeException('Guard meta: buckets must be a positive power of two.');
        }
        $model->maxChars = (int) ($meta['max_chars'] ?? 1536);
        $model->bias = (float) ($meta['bias'] ?? 0.0);
        $model->bin = (string) file_get_contents($binPath);
        if (strlen($model->bin) !== $model->buckets * 4) {
            throw new RuntimeException('Guard model.bin has the wrong size.');
        }

        $calibrationPath = $root . DIRECTORY_SEPARATOR . 'calibration.json';
        $policyPath = $root . DIRECTORY_SEPARATOR . 'policy.json';
        $model->calibration = is_file($calibrationPath)
            ? (array) json_decode((string) file_get_contents($calibrationPath), true, 512, JSON_THROW_ON_ERROR)
            : ['global' => ['temperature' => 1.0, 'threshold_05' => 0.5], 'languages' => []];
        $model->policy = is_file($policyPath)
            ? (array) json_decode((string) file_get_contents($policyPath), true, 512, JSON_THROW_ON_ERROR)
            : [];

        $model->chunkChars = (int) ($model->policy['chunk_chars'] ?? $meta['chunk_chars'] ?? 1536);
        $model->chunkStride = (int) ($model->policy['chunk_stride'] ?? $meta['chunk_stride'] ?? 768);
        if ($model->chunkChars <= 0) {
            $model->chunkChars = 1536;
        }
        if ($model->chunkStride <= 0) {
            $model->chunkStride = 768;
        }
        return $model;
    }

    /**
     * @return array<string, mixed>
     */
    public function predict(string $text, string $language = 'auto'): array
    {
        $value = mb_substr($text, 0, self::MAX_INPUT_CHARS, 'UTF-8');
        $logit = $this->logitChunked($value);
        $chars = mb_strlen($value, 'UTF-8');
        $calibration = $this->calibrationFor($language);

        $temperature = (float) $calibration['temperature'];
        if ($temperature <= 0) {
            $temperature = 1.0;
        }
        $p = $this->sigmoid($logit / $temperature);
        $pRaw = $this->sigmoid($logit);

        $threshold = (float) $calibration['threshold'];
        $source = (string) $calibration['source'];
        $longThreshold = null;
        $minimum = (int) ($this->policy['long_payload_min_chars']
            ?? $this->policy['chunk_chars']
            ?? PHP_INT_MAX);
        $candidate = $this->policy['long_payload_threshold'] ?? null;
        if ($candidate !== null && $chars > $minimum) {
            $longThreshold = (float) $candidate;
            $threshold = $longThreshold;
            $source = 'long_payload';
        }

        return [
            'p' => $p,
            'p_raw' => $pRaw,
            'logit' => $logit,
            'threshold' => $threshold,
            'long_threshold' => $longThreshold,
            'temperature' => $temperature,
            'lang' => (string) $calibration['lang'],
            'source' => $source,
            'decision' => $p >= $threshold ? 'spam' : 'ham',
            'chars' => $chars,
            'words' => $this->wordCount($value),
            'windows' => count($this->splitChunks($value, $this->chunkChars, $this->chunkStride)),
        ];
    }

    /**
     * @return array{temperature: float, threshold: float, source: string, lang: string}
     */
    private function calibrationFor(string $language): array
    {
        $lang = mb_strtolower(trim($language), 'UTF-8');
        $key = $lang === 'auto' ? '' : $lang;
        $entry = null;
        if ($key !== '') {
            $languages = $this->calibration['languages'] ?? [];
            if (is_array($languages) && isset($languages[$key]) && is_array($languages[$key])) {
                $entry = $languages[$key];
            }
        }
        if ($entry !== null) {
            return [
                'temperature' => (float) ($entry['temperature'] ?? 1.0),
                'threshold' => (float) ($entry['threshold_05'] ?? 0.5),
                'source' => 'language',
                'lang' => $key,
            ];
        }
        $global = is_array($this->calibration['global'] ?? null) ? $this->calibration['global'] : [];
        return [
            'temperature' => (float) ($global['temperature'] ?? 1.0),
            'threshold' => (float) ($global['threshold_05'] ?? 0.5),
            'source' => 'global',
            'lang' => $key !== '' ? $key : 'auto',
        ];
    }

    private function logitChunked(string $text): float
    {
        $best = -INF;
        foreach ($this->splitChunks($text, $this->chunkChars, $this->chunkStride) as $chunk) {
            $value = $this->logit($chunk);
            if ($value > $best) {
                $best = $value;
            }
        }
        return $best;
    }

    private function logit(string $text): float
    {
        $features = $this->textFeatures($text);
        $total = 0.0;
        foreach ($features as $feature) {
            $total += $this->weight($this->bucketOf($feature));
        }
        return $total / count($features) + $this->bias;
    }

    /**
     * @return list<string>
     */
    private function splitChunks(string $text, int $chunkChars, int $stride): array
    {
        $length = mb_strlen($text, 'UTF-8');
        if ($chunkChars <= 0 || $length <= $chunkChars) {
            return [$text];
        }
        if ($stride <= 0) {
            throw new RuntimeException('stride must be positive');
        }
        $chunks = [];
        $limit = max(1, $length - $chunkChars + 1);
        $last = 0;
        for ($start = 0; $start < $limit; $start += $stride) {
            $chunks[] = mb_substr($text, $start, $chunkChars, 'UTF-8');
            $last = $start;
        }
        if ($last + $chunkChars < $length) {
            $chunks[] = mb_substr($text, $length - $chunkChars, $chunkChars, 'UTF-8');
        }
        return $chunks;
    }

    /**
     * @return list<string>
     */
    private function textFeatures(string $text): array
    {
        $normalized = $this->normalize($text);
        $length = mb_strlen($normalized, 'UTF-8');
        if ($length > $this->maxChars) {
            $half = max(1, intdiv($this->maxChars, 2));
            $normalized = mb_substr($normalized, 0, $half, 'UTF-8')
                . ' ' . mb_substr($normalized, -$half, null, 'UTF-8');
            $length = mb_strlen($normalized, 'UTF-8');
        }
        if ($normalized === '') {
            return ['empty'];
        }

        $features = [];
        $padded = mb_str_split("\x02" . $normalized . "\x03", 1, 'UTF-8');
        $count = count($padded);
        for ($n = 2; $n <= 5; $n++) {
            $limit = $count - $n + 1;
            for ($index = 0; $index < $limit; $index++) {
                $part = '';
                for ($offset = 0; $offset < $n; $offset++) {
                    $part .= $padded[$index + $offset];
                }
                $features[] = $part;
            }
        }
        $tokens = preg_split('/' . self::WS . '+/u', $normalized, -1, PREG_SPLIT_NO_EMPTY) ?: [];
        foreach (array_slice($tokens, 0, 256) as $token) {
            $features[] = 'w:' . mb_substr($token, 0, 40, 'UTF-8');
        }
        foreach ($this->messageFeatures($text, $normalized) as $feature) {
            $features[] = $feature;
        }
        return $features;
    }

    /**
     * @return list<string>
     */
    private function messageFeatures(string $text, string $normalized): array
    {
        $letters = preg_match_all('/\p{L}/u', $normalized) ?: 0;
        $digits = preg_match_all('/\p{Nd}/u', $normalized) ?: 0;
        $upper = preg_match_all('/\p{Uppercase}/u', $text) ?: 0;
        $chars = mb_strlen($normalized, 'UTF-8');

        preg_match_all('/(?:https?:\/\/|www\.)[^\s\p{Z}<>]+/iu', $normalized, $urlMatches);
        preg_match_all('/[\p{L}\p{N}_.+-]+@[\p{L}\p{N}_.-]+\.[A-Za-z]{2,}/u', $normalized, $emailMatches);
        $urls = $urlMatches[0] ?? [];
        $emails = $emailMatches[0] ?? [];
        $scripts = $this->scriptCounts($normalized);
        $totalLetters = max($letters, 1);

        $features = [
            'len:' . min(intdiv($chars, 80), 31),
            'words:' . min(intdiv($this->wordCount($normalized), 10), 31),
            'digit:' . min(intdiv(intdiv(100 * $digits, max($chars, 1)), 10), 10),
            'upper:' . min(intdiv(intdiv(100 * $upper, $totalLetters), 10), 10),
            'urls:' . min(count($urls), 5),
            'emails:' . min(count($emails), 3),
            'has_at:' . (str_contains($normalized, '@') ? 1 : 0),
            'has_ip:' . (preg_match('/\b(?:\d{1,3}\.){3}\d{1,3}\b/', $normalized) ? 1 : 0),
            'has_short:' . ($this->hasShortener($normalized) ? 1 : 0),
            'has_crypto:' . (preg_match('/\b(?:bc1|[13])[a-zA-HJ-NP-Z0-9]{25,62}\b|\b0x[a-fA-F0-9]{40}\b/', $text) ? 1 : 0),
            'html:' . (str_contains($text, '<') && str_contains($text, '>') ? 1 : 0),
            'nonlatin:' . ((array_sum($scripts) - $scripts['latin'] > intdiv($totalLetters, 2)) ? 1 : 0),
        ];
        foreach (self::SCRIPT_NAMES as $name) {
            $features[] = 'script_' . $name . ':' . min(intdiv($scripts[$name], 20), 20);
        }
        foreach (array_slice($urls, 0, 4) as $url) {
            $host = preg_replace('/^[a-z]+:\/\//i', '', $url) ?? $url;
            $host = explode('/', $host)[0];
            $features[] = 'host:' . mb_substr($host, 0, 60, 'UTF-8');
            $dot = mb_strrpos($host, '.', 0, 'UTF-8');
            $tld = $dot === false ? $host : mb_substr($host, $dot + 1, null, 'UTF-8');
            $features[] = 'tld:' . mb_substr($tld, 0, 10, 'UTF-8');
        }
        foreach (array_slice($emails, 0, 2) as $email) {
            $at = mb_strrpos($email, '@', 0, 'UTF-8');
            $domain = $at === false ? $email : mb_substr($email, $at + 1, null, 'UTF-8');
            $features[] = 'email_domain:' . mb_substr($domain, 0, 40, 'UTF-8');
        }
        return $features;
    }

    /**
     * @return array<string, int>
     */
    private function scriptCounts(string $text): array
    {
        $counts = array_fill_keys(self::SCRIPT_NAMES, 0);
        foreach (mb_str_split($text, 1, 'UTF-8') as $char) {
            $code = mb_ord($char, 'UTF-8');
            if ($code >= 0x0041 && $code <= 0x024f) {
                $counts['latin']++;
            } elseif ($code >= 0x0400 && $code <= 0x04ff) {
                $counts['cyrillic']++;
            } elseif (($code >= 0x3040 && $code <= 0x9fff) || ($code >= 0xac00 && $code <= 0xd7af)) {
                $counts['cjk']++;
            } elseif ($code >= 0x0600 && $code <= 0x06ff) {
                $counts['arabic']++;
            } elseif ($code >= 0x0900 && $code <= 0x097f) {
                $counts['devanagari']++;
            }
        }
        return $counts;
    }

    private function hasShortener(string $text): bool
    {
        foreach (self::SHORTENERS as $host) {
            if (str_contains($text, $host)) {
                return true;
            }
        }
        return false;
    }

    private function normalize(string $text): string
    {
        $value = Normalizer::normalize($text, Normalizer::FORM_KC);
        if ($value === false) {
            $value = $text;
        }
        $value = preg_replace('/[\x{200B}\x{200C}\x{200D}\x{2060}\x{FEFF}]/u', '', $value) ?? $value;
        $value = preg_replace('/\p{Cf}/u', '', $value) ?? $value;
        $value = mb_strtolower($value, 'UTF-8');
        $value = preg_replace('/' . self::WS . '+/u', ' ', $value) ?? $value;
        $value = preg_replace('/^' . self::WS . '+|' . self::WS . '+$/u', '', $value) ?? $value;
        return $value;
    }

    private function wordCount(string $text): int
    {
        $parts = preg_split('/' . self::WS . '+/u', $text, -1, PREG_SPLIT_NO_EMPTY) ?: [];
        return count($parts);
    }

    private function bucketOf(string $feature): int
    {
        [$hi, $lo] = $this->fnv1a64($feature);
        // Release bucket counts are powers of two. 2^32 mod buckets is zero,
        // so the low word alone is enough.
        return $lo % $this->buckets;
    }

    /**
     * @return array{0: int, 1: int}
     */
    private function fnv1a64(string $value): array
    {
        $hi = self::FNV_OFFSET_HI;
        $lo = self::FNV_OFFSET_LO;
        $length = strlen($value);
        for ($index = 0; $index < $length; $index++) {
            $lo = ($lo ^ ord($value[$index])) & 0xffffffff;
            $low = $lo * 435;
            $nextLo = $low % 4294967296;
            $carry = intdiv($low - $nextLo, 4294967296);
            $hi = ($hi * 435 + $carry + ($lo & 0xffffff) * 256) % 4294967296;
            $lo = $nextLo;
        }
        return [$hi, $lo];
    }

    private function weight(int $bucket): float
    {
        $value = unpack('g', $this->bin, $bucket * 4);
        return $value === false ? 0.0 : (float) $value[1];
    }

    private function sigmoid(float $value): float
    {
        if ($value >= 0) {
            return 1.0 / (1.0 + exp(-$value));
        }
        $exponent = exp($value);
        return $exponent / (1.0 + $exponent);
    }
}
