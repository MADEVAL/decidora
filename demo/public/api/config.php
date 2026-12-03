<?php
declare(strict_types=1);

/**
 * Deployment paths for the Decidora demo.
 *
 * public/ is the web root. Model bundles live above it, in ../models/, so the
 * weights are never reachable over HTTP.
 *
 *   demo/
 *     public/                  <- DOCUMENT_ROOT
 *       index.html
 *       api/answer.php
 *       api/lib/Decidora.php
 *     models/
 *       decidora-13.8m-stage18/int8/
 *         meta.json
 *         model.bin
 *         tokenizer.json
 *
 * This repository does not ship weights. Without a bundle the demo serves the
 * precomputed samples in public/api/precomputed.json. Override the paths with
 * DECIDORA_BUNDLE, DECIDORA_GUARD or DECIDORA_PHP_PORT.
 */

$docRoot = $_SERVER['DOCUMENT_ROOT'] ?? '';
$root = is_string($docRoot) && $docRoot !== ''
    ? dirname(rtrim($docRoot, '/\\'))
    : dirname(__DIR__, 2);

$bundle = getenv('DECIDORA_BUNDLE');
if (!is_string($bundle) || $bundle === '') {
    $candidates = [
        $root . DIRECTORY_SEPARATOR . 'models' . DIRECTORY_SEPARATOR
            . 'decidora-13.8m-stage18' . DIRECTORY_SEPARATOR . 'int8',
        $root . DIRECTORY_SEPARATOR . 'models' . DIRECTORY_SEPARATOR . 'int8',
    ];
    $bundle = $candidates[0];
    foreach ($candidates as $candidate) {
        if (is_dir($candidate)) {
            $bundle = $candidate;
            break;
        }
    }
}

$port = getenv('DECIDORA_PHP_PORT');
if (!is_string($port) || $port === '') {
    $port = __DIR__ . DIRECTORY_SEPARATOR . 'lib' . DIRECTORY_SEPARATOR . 'Decidora.php';
}

$models = $root . DIRECTORY_SEPARATOR . 'models';
$guard = getenv('DECIDORA_GUARD');
if (!is_string($guard) || $guard === '') {
    $guardCandidates = [
        $models . DIRECTORY_SEPARATOR . 'decidora-13.8m-stage18' . DIRECTORY_SEPARATOR . 'guard',
        $models . DIRECTORY_SEPARATOR . 'guard',
    ];
    $guard = $guardCandidates[0];
    foreach ($guardCandidates as $candidate) {
        if (is_dir($candidate)) {
            $guard = $candidate;
            break;
        }
    }
}

$readonly = getenv('DECIDORA_DEMO_READONLY');
if ($readonly === false || $readonly === '') {
    $readonly = '1';
}
$rate = getenv('DECIDORA_DEMO_RATE');
$rate = $rate === false || $rate === '' ? 30 : (int) $rate;

$bundleReady = true;
foreach (['meta.json', 'model.bin', 'tokenizer.json'] as $name) {
    if (!is_file($bundle . DIRECTORY_SEPARATOR . $name)) {
        $bundleReady = false;
        break;
    }
}
$guardReady = true;
foreach (['meta.json', 'model.bin'] as $name) {
    if (!is_file($guard . DIRECTORY_SEPARATOR . $name)) {
        $guardReady = false;
        break;
    }
}

return [
    'bundle' => rtrim($bundle, '/\\'),
    'port' => $port,
    'guard' => rtrim($guard, '/\\'),
    'rate' => $rate,
    'readonly' => !in_array(strtolower((string) $readonly), ['0', 'false', 'off'], true),
    'bundle_ready' => $bundleReady,
    'guard_ready' => $guardReady,
];
