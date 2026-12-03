<?php
declare(strict_types=1);

/**
 * Server-side Guard inference for demo.
 *
 * The 8 MB float32 Guard bundle stays in demo/models; the browser receives
 * only the calibrated answer. Pure PHP, no C kernel, no BLAS, no torch.
 */

ini_set('display_errors', '0');
ini_set('log_errors', '1');

header('Content-Type: application/json; charset=utf-8');
header('Cache-Control: no-store');
header('X-Content-Type-Options: nosniff');

/**
 * @param array<string, mixed> $payload
 */
function guardRespond(int $status, array $payload): void
{
    http_response_code($status);
    echo json_encode($payload, JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES);
    exit;
}

function guardFail(int $status, string $message): void
{
    guardRespond($status, ['error' => $message]);
}

$config = require __DIR__ . DIRECTORY_SEPARATOR . 'config.php';

if (($_SERVER['REQUEST_METHOD'] ?? 'GET') !== 'POST') {
    header('Allow: POST');
    guardFail(405, 'Use POST with a JSON body.');
}

$limitBytes = 2097152;
$declared = (int) ($_SERVER['CONTENT_LENGTH'] ?? 0);
if ($declared > $limitBytes) {
    guardFail(413, 'Request body is too large.');
}
$raw = file_get_contents('php://input', false, null, 0, $limitBytes + 1);
if ($raw === false || $raw === '' || strlen($raw) > $limitBytes) {
    guardFail(400, 'Empty or oversized request body.');
}
try {
    $payload = json_decode($raw, true, 64, JSON_THROW_ON_ERROR);
} catch (JsonException) {
    guardFail(400, 'Body is not valid JSON.');
}
if (!is_array($payload)) {
    guardFail(400, 'Body must be a JSON object.');
}

$text = $payload['text'] ?? null;
if (!is_string($text) || trim($text) === '') {
    guardFail(400, 'Field "text" must be a non-empty string.');
}
$lang = $payload['lang'] ?? 'auto';
if (!is_string($lang)) {
    guardFail(400, 'Field "lang" must be a string.');
}
$lang = mb_strtolower(trim($lang), 'UTF-8');
if ($lang === '' || strlen($lang) > 16) {
    $lang = 'auto';
}

$rateLimit = (int) ($config['rate'] ?? 30);
if ($rateLimit > 0) {
    $ip = (string) ($_SERVER['REMOTE_ADDR'] ?? 'unknown');
    $dir = sys_get_temp_dir() . DIRECTORY_SEPARATOR . 'decidora-demo-rate';
    if (!is_dir($dir)) {
        @mkdir($dir, 0700, true);
    }
    $file = $dir . DIRECTORY_SEPARATOR . sha1('guard:' . $ip) . '.json';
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
                guardFail(429, 'Rate limit reached. Try again in a minute.');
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

$guardDir = (string) ($config['guard'] ?? '');
$guardReady = (bool) ($config['guard_ready'] ?? false);

// Precomputed Guard samples let the public demo work with no weights installed.
$precomputedPath = __DIR__ . DIRECTORY_SEPARATOR . 'precomputed_guard.json';
if (is_file($precomputedPath)) {
    $precomputed = json_decode((string) file_get_contents($precomputedPath), true);
    if (is_array($precomputed)
        && ($precomputed['format'] ?? '') === 'decidora-demo-guard-cache'
        && isset($precomputed['entries'])
        && is_array($precomputed['entries'])) {
        foreach ($precomputed['entries'] as $entry) {
            if (!is_array($entry) || !isset($entry['text'], $entry['result'])) {
                continue;
            }
            $entryLang = (string) ($entry['lang'] ?? 'auto');
            if ((string) $entry['text'] !== $text || $entryLang !== $lang) {
                continue;
            }
            $result = (array) $entry['result'];
            $result['ms'] = 0.1;
            $result['cached'] = true;
            $result['cache'] = 'precomputed';
            $result['engine'] = [
                'runtime' => 'php',
                'guard' => true,
                'intl' => class_exists('Normalizer'),
                'kernel' => false,
                'blas' => false,
            ];
            guardRespond(200, $result);
        }
    }
}

if (!$guardReady) {
    guardFail(503, 'Guard weights are not installed. Use a predefined sample or add the Guard bundle.');
}

$docRoot = realpath((string) ($_SERVER['DOCUMENT_ROOT'] ?? ''));
$guardReal = $guardDir !== '' ? realpath($guardDir) : false;
if ($docRoot !== false && $guardReal !== false
    && str_starts_with($guardReal, rtrim($docRoot, '/\\') . DIRECTORY_SEPARATOR)) {
    guardFail(500, 'Guard bundle is inside the web root and would be downloadable. Move it outside.');
}
$required = ['meta.json', 'model.bin'];
foreach ($required as $name) {
    if ($guardDir === '' || !is_file($guardDir . DIRECTORY_SEPARATOR . $name)) {
        guardFail(500, 'Guard bundle is not available. Check models/ and api/config.php.');
    }
}
if (!class_exists('Normalizer')) {
    guardFail(500, 'Guard needs ext-intl for NFKC normalization.');
}

require_once __DIR__ . DIRECTORY_SEPARATOR . 'lib' . DIRECTORY_SEPARATOR . 'Guard.php';

try {
    $started = microtime(true);
    $guard = DecidoraGuard::load($guardDir);
    $result = $guard->predict($text, $lang);
    $ms = (microtime(true) - $started) * 1000.0;
} catch (Throwable $error) {
    error_log('demo guard: ' . $error->getMessage());
    guardFail(500, 'Guard inference failed.');
}

$result['ms'] = round($ms, 1);
$result['engine'] = [
    'runtime' => 'php',
    'guard' => true,
    'intl' => true,
    'kernel' => false,
    'blas' => false,
];
guardRespond(200, $result);
