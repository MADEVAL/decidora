<?php
declare(strict_types=1);

/**
 * Rebuild public/api/precomputed.json from tools/cases.json.
 *
 * Run with JIT so regeneration is fast:
 *
 *   php -d opcache.enable_cli=1 -d opcache.jit_buffer_size=64M -d opcache.jit=1255 \
 *       demo/tools/build_precomputed.php
 */

$root = dirname(__DIR__);
require_once $root . DIRECTORY_SEPARATOR . 'public' . DIRECTORY_SEPARATOR . 'api'
    . DIRECTORY_SEPARATOR . 'lib' . DIRECTORY_SEPARATOR . 'Decidora.php';

$bundle = $argv[1] ?? $root . DIRECTORY_SEPARATOR . 'models' . DIRECTORY_SEPARATOR
    . 'decidora-13.8m-stage18' . DIRECTORY_SEPARATOR . 'int8';
$casesPath = __DIR__ . DIRECTORY_SEPARATOR . 'cases.json';
$outPath = $root . DIRECTORY_SEPARATOR . 'public' . DIRECTORY_SEPARATOR . 'api'
    . DIRECTORY_SEPARATOR . 'precomputed.json';

$cases = json_decode((string) file_get_contents($casesPath), true, 512, JSON_THROW_ON_ERROR);
if (!is_array($cases)) {
    throw new RuntimeException('cases.json must contain an array.');
}

$model = Decidora::load($bundle);
$entries = [];
foreach ($cases as $case) {
    $answers = $model->answer((string) $case['state'], [$case['question']]);
    $entries[] = [
        'id' => $case['id'] ?? null,
        'state' => $case['state'],
        'question' => $case['question'],
        'answer' => $answers[0],
        'answers' => $answers,
    ];
}

$payload = [
    'format' => 'decidora-demo-cache',
    'version' => 1,
    'model_bytes' => filesize($bundle . DIRECTORY_SEPARATOR . 'model.bin'),
    'generated_by' => 'demo/tools/build_precomputed.php',
    'entries' => $entries,
];
file_put_contents(
    $outPath,
    json_encode($payload, JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES | JSON_PRETTY_PRINT) . "\n",
    LOCK_EX,
);
echo 'wrote ' . count($entries) . ' entries to ' . $outPath . PHP_EOL;
