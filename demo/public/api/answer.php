<?php
declare(strict_types=1);

/**
 * Server-side Decidora inference for demo.
 *
 * The bundle stays on the server: the browser only receives typed answers.
 * This endpoint is intentionally limited to the pure-PHP engine, with the C
 * kernel and OpenBLAS both forced off.
 */

ini_set('display_errors', '0');
ini_set('log_errors', '1');

header('Content-Type: application/json; charset=utf-8');
header('Cache-Control: no-store');
header('X-Content-Type-Options: nosniff');

/**
 * @param array<string, mixed> $payload
 */
function respond(int $status, array $payload): void
{
    http_response_code($status);
    echo json_encode($payload, JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES);
    exit;
}

function fail(int $status, string $message): void
{
    respond($status, ['error' => $message]);
}

function demoCacheKey(string $state, array $questions, int $modelBytes): string
{
    return hash('sha256', $modelBytes . "\0" . $state . "\0" . json_encode(
        $questions,
        JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES,
    ));
}

/**
 * Apply the optional operating point, same shape as demo/app.js reads.
 *
 * @param list<array<string, mixed>> $answers
 * @return list<array<string, mixed>>
 */
function demoApplyPolicy(array $answers, string $bundle): array
{
    $policyPath = $bundle . DIRECTORY_SEPARATOR . 'operating_point.json';
    if (!is_file($policyPath)) {
        return $answers;
    }
    $policy = json_decode((string) file_get_contents($policyPath), true);
    if (!is_array($policy)) {
        return $answers;
    }
    foreach ($answers as $index => $answer) {
        if (($answer['type'] ?? '') !== 'noul') {
            continue;
        }
        $threshold = (float) ($policy['threshold'] ?? $policy['noul']['threshold'] ?? 0.5);
        $margin = (float) ($policy['noul']['abstain_margin'] ?? 0.0);
        $p = (float) ($answer['p'] ?? 0.0);
        $abstain = $margin > 0 && abs($p - $threshold) <= $margin;
        $answers[$index]['threshold'] = $threshold;
        $answers[$index]['abstain'] = $abstain;
        $answers[$index]['decision'] = $abstain ? 'abstain' : ($p >= $threshold ? 'spam' : 'ham');
    }
    return $answers;
}

/**
 * @param list<array<string, mixed>> $answers
 */
function demoCachedResponse(array $answers, string $source, float $ms): void
{
    respond(200, [
        'answer' => $answers[0],
        'answers' => $answers,
        'ms' => round(max(0.1, $ms), 1),
        'load_ms' => 0.0,
        'total_ms' => round(max(0.1, $ms), 1),
        'cached' => true,
        'cache' => $source,
        'engine' => [
            'runtime' => 'php',
            'version' => PHP_VERSION,
            'kernel' => false,
            'blas' => false,
        ],
    ]);
}

$config = require __DIR__ . DIRECTORY_SEPARATOR . 'config.php';

if (($_SERVER['REQUEST_METHOD'] ?? 'GET') !== 'POST') {
    header('Allow: POST');
    fail(405, 'Use POST with a JSON body.');
}

$limitBytes = 262144;
$declared = (int) ($_SERVER['CONTENT_LENGTH'] ?? 0);
if ($declared > $limitBytes) {
    fail(413, 'Request body is too large.');
}

$raw = file_get_contents('php://input', false, null, 0, $limitBytes + 1);
if ($raw === false || $raw === '') {
    fail(400, 'Empty request body.');
}
if (strlen($raw) > $limitBytes) {
    fail(413, 'Request body is too large.');
}

try {
    $payload = json_decode($raw, true, 64, JSON_THROW_ON_ERROR);
} catch (JsonException) {
    fail(400, 'Body is not valid JSON.');
}
if (!is_array($payload)) {
    fail(400, 'Body must be a JSON object.');
}

$state = $payload['state'] ?? null;
if (!is_string($state) || trim($state) === '') {
    fail(400, 'Field "state" must be a non-empty string.');
}
if (strlen($state) > 8000) {
    fail(400, 'Field "state" is longer than 8000 bytes.');
}

$incoming = $payload['questions'] ?? null;
if ($incoming === null && isset($payload['question'])) {
    $incoming = [$payload['question']];
}
if (!is_array($incoming) || $incoming === [] || !array_is_list($incoming)) {
    fail(400, 'Field "questions" must be a non-empty array.');
}
if (count($incoming) > 4) {
    fail(400, 'At most 4 questions per request.');
}

$allowed = ['noul', 'choice', 'score', 'span'];
$questions = [];
foreach ($incoming as $index => $item) {
    if (!is_array($item)) {
        fail(400, sprintf('Question %d must be an object.', $index));
    }
    $type = strtolower(trim((string) ($item['type'] ?? $item['task'] ?? '')));
    if (!in_array($type, $allowed, true)) {
        fail(400, sprintf('Question %d has an unknown type.', $index));
    }
    $text = $item['text'] ?? $item['question'] ?? '';
    if (!is_string($text) || trim($text) === '') {
        fail(400, sprintf('Question %d needs a non-empty "text".', $index));
    }
    if (strlen($text) > 2000) {
        fail(400, sprintf('Question %d is longer than 2000 bytes.', $index));
    }
    $options = $item['options'] ?? [];
    if ($options === null) {
        $options = [];
    }
    if (!is_array($options) || !array_is_list($options)) {
        fail(400, sprintf('Question %d "options" must be an array.', $index));
    }
    $clean = [];
    foreach ($options as $option) {
        if (!is_string($option)) {
            fail(400, sprintf('Question %d has a non-string option.', $index));
        }
        $option = trim($option);
        if ($option === '') {
            fail(400, sprintf('Question %d has an empty option.', $index));
        }
        if (strlen($option) > 128) {
            fail(400, sprintf('Question %d has an option longer than 128 bytes.', $index));
        }
        $clean[] = $option;
    }
    if (count($clean) > 32) {
        fail(400, sprintf('Question %d has more than 32 options.', $index));
    }
    if ($type === 'choice' || $type === 'score') {
        if (count($clean) < 2) {
            fail(400, sprintf('Question %d needs 2 to 32 options.', $index));
        }
    } elseif ($clean !== []) {
        fail(400, sprintf('Question %d type "%s" does not accept options.', $index, $type));
    }
    $questions[] = ['type' => $type, 'text' => $text, 'options' => $clean];
}

// Small per-IP limiter. The demo is single-process anyway, but a public
// deployment should also have a rate limit at the web server or proxy.
$rateLimit = (int) ($config['rate'] ?? 30);
if ($rateLimit > 0) {
    $ip = (string) ($_SERVER['REMOTE_ADDR'] ?? 'unknown');
    $dir = sys_get_temp_dir() . DIRECTORY_SEPARATOR . 'decidora-demo-rate';
    if (!is_dir($dir)) {
        @mkdir($dir, 0700, true);
    }
    $file = $dir . DIRECTORY_SEPARATOR . sha1($ip) . '.json';
    $handle = @fopen($file, 'c+');
    if ($handle !== false) {
        if (flock($handle, LOCK_EX)) {
            $stored = json_decode((string) stream_get_contents($handle), true);
            $now = time();
            $hits = [];
            foreach (is_array($stored) ? $stored : [] as $hit) {
                if (is_int($hit) && $hit > $now - 60) {
                    $hits[] = $hit;
                }
            }
            if (count($hits) >= $rateLimit) {
                flock($handle, LOCK_UN);
                fclose($handle);
                header('Retry-After: 60');
                fail(429, 'Rate limit reached. Try again in a minute.');
            }
            $hits[] = $now;
            rewind($handle);
            ftruncate($handle, 0);
            fwrite($handle, json_encode($hits));
            fflush($handle);
            flock($handle, LOCK_UN);
        }
        fclose($handle);
    }
}

$bundle = (string) $config['bundle'];
$port = (string) $config['port'];
$bundleReady = (bool) ($config['bundle_ready'] ?? false);
$cacheStarted = microtime(true);

// Known demo samples are precomputed. This keeps the public demo instant on
// hosts where OPcache JIT is disabled, which makes pure-PHP Decidora take
// tens of seconds per request. It also lets the demo answer its samples with
// no weights installed at all.
$precomputedPath = __DIR__ . DIRECTORY_SEPARATOR . 'precomputed.json';
if (is_file($precomputedPath)) {
    $precomputed = json_decode((string) file_get_contents($precomputedPath), true);
    if (is_array($precomputed)
        && ($precomputed['format'] ?? '') === 'decidora-demo-cache'
        && isset($precomputed['entries'])
        && is_array($precomputed['entries'])) {
        $precomputedBytes = (int) ($precomputed['model_bytes'] ?? 0);
        $modelBytes = $bundleReady
            ? (int) filesize($bundle . DIRECTORY_SEPARATOR . 'model.bin')
            : $precomputedBytes;
        if ($modelBytes <= 0 || ($bundleReady && $precomputedBytes !== $modelBytes)) {
            $modelBytes = 0;
        }
        $cacheKey = demoCacheKey($state, $questions, $modelBytes);
        foreach ($precomputed['entries'] as $entry) {
            if (!is_array($entry) || !isset($entry['state'], $entry['question'], $entry['answers'])) {
                continue;
            }
            if (demoCacheKey((string) $entry['state'], [$entry['question']], $modelBytes) !== $cacheKey) {
                continue;
            }
            $answers = array_values($entry['answers']);
            if ($bundleReady) {
                $answers = demoApplyPolicy($answers, $bundle);
            }
            demoCachedResponse($answers, 'precomputed', (microtime(true) - $cacheStarted) * 1000.0);
        }
    }
}

if (!$bundleReady) {
    fail(503, 'This demo runs on its precomputed samples. Choose a predefined sample, or install a bundle in demo/models/.');
}

$docRoot = realpath((string) ($_SERVER['DOCUMENT_ROOT'] ?? ''));
$bundleReal = realpath($bundle);
if ($docRoot !== false && $bundleReal !== false
    && str_starts_with($bundleReal, rtrim($docRoot, '/\\') . DIRECTORY_SEPARATOR)) {
    fail(500, 'Bundle is inside the web root and would be downloadable. Move it outside the web root.');
}

if (!is_file($port)) {
    fail(500, 'PHP port is not available. Check DECIDORA_PHP_PORT or api/config.php.');
}

$modelBytes = (int) filesize($bundle . DIRECTORY_SEPARATOR . 'model.bin');
$cacheKey = demoCacheKey($state, $questions, $modelBytes);

// Runtime cache for user text and non-sample questions.
$cacheDir = sys_get_temp_dir() . DIRECTORY_SEPARATOR . 'decidora-demo-cache';
$cacheFile = $cacheDir . DIRECTORY_SEPARATOR . $cacheKey . '.json';
if (!empty($config['readonly'])) {
    fail(403, 'This demo is read-only. Choose one of the predefined samples.');
}
if (is_file($cacheFile)) {
    $stored = json_decode((string) file_get_contents($cacheFile), true);
    if (is_array($stored)
        && (int) ($stored['expires'] ?? 0) > time()
        && isset($stored['answers'])
        && is_array($stored['answers'])) {
        demoCachedResponse(array_values($stored['answers']), 'disk', (microtime(true) - $cacheStarted) * 1000.0);
    }
}

// demo is the pure-PHP path by definition.
putenv('DECIDORA_BLAS=none');
putenv('DECIDORA_KERNEL=none');

require_once $port;

try {
    $loadStarted = microtime(true);
    $model = Decidora::load($bundle);
    $loadMs = (microtime(true) - $loadStarted) * 1000.0;

    $started = microtime(true);
    $answers = $model->answer($state, $questions);
    $inferMs = (microtime(true) - $started) * 1000.0;
} catch (InvalidArgumentException $error) {
    fail(400, $error->getMessage());
} catch (Throwable $error) {
    error_log('demo inference: ' . $error->getMessage());
    fail(500, 'Inference failed.');
}

$answers = demoApplyPolicy($answers, $bundle);

if (!is_dir($cacheDir)) {
    @mkdir($cacheDir, 0700, true);
}
if (is_dir($cacheDir)) {
    @file_put_contents(
        $cacheFile,
        json_encode(
            ['expires' => time() + 3600, 'answers' => $answers],
            JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES,
        ),
        LOCK_EX,
    );
}

$kernel = $model->kernel();
$blas = $model->blas();

respond(200, [
    'answer' => $answers[0],
    'answers' => $answers,
    'ms' => round($inferMs, 1),
    'load_ms' => round($loadMs, 1),
    'total_ms' => round($loadMs + $inferMs, 1),
    'engine' => [
        'runtime' => 'php',
        'version' => PHP_VERSION,
        'kernel' => $kernel !== null,
        'blas' => $blas !== null,
    ],
]);
