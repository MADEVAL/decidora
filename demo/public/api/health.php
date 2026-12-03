<?php
declare(strict_types=1);

/**
 * Lightweight health check for the demo. Does not load the model.
 * Reachable directly as api/health.php; no rewrite required.
 */

ini_set('display_errors', '0');

header('Content-Type: application/json; charset=utf-8');
header('Cache-Control: no-store');
header('X-Content-Type-Options: nosniff');

if (!in_array(($_SERVER['REQUEST_METHOD'] ?? 'GET'), ['GET', 'HEAD'], true)) {
    http_response_code(405);
    header('Allow: GET, HEAD');
    echo json_encode(['error' => 'Use GET.']);
    exit;
}

$config = require __DIR__ . DIRECTORY_SEPARATOR . 'config.php';
$bundle = (string) $config['bundle'];
$guardDir = (string) ($config['guard'] ?? '');

$files = [];
foreach (['meta.json', 'model.bin', 'tokenizer.json', 'temperatures.json'] as $name) {
    $files[$name] = is_file($bundle . DIRECTORY_SEPARATOR . $name);
}

$bundleOk = (bool) ($config['bundle_ready'] ?? false);
$precomputed = is_file(__DIR__ . DIRECTORY_SEPARATOR . 'precomputed.json');
$guardPrecomputed = is_file(__DIR__ . DIRECTORY_SEPARATOR . 'precomputed_guard.json');
$ok = $bundleOk || $precomputed;

$guardFiles = [
    'meta.json' => $guardDir !== '' && is_file($guardDir . DIRECTORY_SEPARATOR . 'meta.json'),
    'model.bin' => $guardDir !== '' && is_file($guardDir . DIRECTORY_SEPARATOR . 'model.bin'),
];
$guardOk = (bool) ($config['guard_ready'] ?? false) && class_exists('Normalizer');

$docRoot = realpath((string) ($_SERVER['DOCUMENT_ROOT'] ?? ''));
$bundleReal = realpath($bundle);
$guardReal = $guardDir !== '' ? realpath($guardDir) : false;
$prefix = $docRoot !== false ? rtrim($docRoot, '/\\') . DIRECTORY_SEPARATOR : null;
$exposed = $prefix !== null && (
    ($bundleReal !== false && str_starts_with($bundleReal, $prefix))
    || ($guardReal !== false && str_starts_with($guardReal, $prefix))
);
if ($exposed) {
    $ok = false;
}

$status = function_exists('opcache_get_status') ? @opcache_get_status(false) : null;
$jitOn = is_array($status) && !empty($status['jit']['on']);

echo json_encode([
    'ok' => $ok,
    'exposed' => $exposed,
    'engine' => 'php',
    'kernel' => false,
    'blas' => false,
    'php' => PHP_VERSION,
    'jit' => ini_get('opcache.jit'),
    'jit_buffer' => ini_get('opcache.jit_buffer_size'),
    'jit_on' => $jitOn,
    'bundle' => basename($bundle),
    'files' => $files,
    'bundle_ready' => $bundleOk,
    'mode' => $bundleOk ? 'live' : ($precomputed ? 'precomputed' : 'missing'),
    'guard' => $guardOk || $guardPrecomputed,
    'guard_ready' => $guardOk,
    'guard_precomputed' => $guardPrecomputed,
    'guard_files' => $guardFiles,
    'intl' => class_exists('Normalizer'),
    'readonly' => (bool) ($config['readonly'] ?? true),
    'precomputed' => $precomputed,
], JSON_UNESCAPED_SLASHES);
