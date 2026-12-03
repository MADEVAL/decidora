<?php
declare(strict_types=1);

/**
 * PHP e2e benchmark over noul cases.
 *   php bench.php <bundle> <cases.jsonl> <iters>
 * Prints one JSON object per case: {"p": float, "ms": [..]}.
 */

require_once __DIR__ . '/Decidora.php';

$bundle = $argv[1] ?? '';
$casesPath = $argv[2] ?? '';
$iters = isset($argv[3]) ? max(1, (int) $argv[3]) : 10;
if ($bundle === '' || $casesPath === '') {
    fwrite(STDERR, "usage: php bench.php <bundle> <cases.jsonl> <iters>\n");
    exit(2);
}

$started = microtime(true);
$model = Decidora::load($bundle);
$loadMs = (microtime(true) - $started) * 1000.0;

$lines = file($casesPath, FILE_IGNORE_NEW_LINES | FILE_SKIP_EMPTY_LINES) ?: [];
foreach ($lines as $line) {
    $case = json_decode($line, true);
    if (!is_array($case)) {
        continue;
    }
    $state = (string) ($case['state'] ?? '');
    $question = [[
        'type' => 'noul',
        'text' => (string) ($case['text'] ?? 'This message is spam.'),
        'options' => [],
    ]];
    $model->answer($state, $question);
    $times = [];
    $probability = 0.0;
    for ($i = 0; $i < $iters; $i++) {
        $start = microtime(true);
        $answer = $model->answer($state, $question)[0];
        $times[] = (microtime(true) - $start) * 1000.0;
        $probability = (float) $answer['p'];
    }
    echo json_encode(['p' => $probability, 'ms' => $times], JSON_UNESCAPED_UNICODE), "\n";
}
fwrite(STDERR, json_encode(['load_ms' => $loadMs]) . "\n");
