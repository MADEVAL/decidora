<?php
declare(strict_types=1);

/**
 * Rebuild public/api/precomputed_guard.json from tools/guard_cases.json.
 *
 *   php demo/tools/build_precomputed_guard.php
 */

$root = dirname(__DIR__);
require_once $root . DIRECTORY_SEPARATOR . 'public' . DIRECTORY_SEPARATOR . 'api'
    . DIRECTORY_SEPARATOR . 'lib' . DIRECTORY_SEPARATOR . 'Guard.php';

$bundle = $argv[1] ?? $root . DIRECTORY_SEPARATOR . 'models' . DIRECTORY_SEPARATOR
    . 'decidora-13.8m-stage18' . DIRECTORY_SEPARATOR . 'guard';
$casesPath = __DIR__ . DIRECTORY_SEPARATOR . 'guard_cases.json';
$outPath = $root . DIRECTORY_SEPARATOR . 'public' . DIRECTORY_SEPARATOR . 'api'
    . DIRECTORY_SEPARATOR . 'precomputed_guard.json';

$cases = json_decode((string) file_get_contents($casesPath), true, 512, JSON_THROW_ON_ERROR);
if (!is_array($cases)) {
    throw new RuntimeException('guard_cases.json must contain an array.');
}

$guard = DecidoraGuard::load($bundle);
$entries = [];
foreach ($cases as $case) {
    $text = (string) ($case['text'] ?? '');
    $lang = (string) ($case['lang'] ?? 'auto');
    if ($text === '') {
        throw new RuntimeException('Guard case is missing text.');
    }
    $result = $guard->predict($text, $lang);
    unset($result['ms']);
    $entries[] = [
        'id' => $case['id'] ?? null,
        'lang' => $lang,
        'text' => $text,
        'result' => $result,
    ];
}

$payload = [
    'format' => 'decidora-demo-guard-cache',
    'version' => 1,
    'generated_by' => 'demo/tools/build_precomputed_guard.php',
    'entries' => $entries,
];
file_put_contents(
    $outPath,
    json_encode($payload, JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES | JSON_PRETTY_PRINT) . "\n",
    LOCK_EX,
);
echo 'wrote ' . count($entries) . ' entries to ' . $outPath . PHP_EOL;
