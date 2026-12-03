<?php
declare(strict_types=1);

/**
 * Decidora PHP port: load a bundle and answer one example per task plus a
 * multi-question request over one state.
 */

require_once __DIR__ . '/Decidora.php';

$bundle = $argv[1] ?? dirname(__DIR__, 2) . DIRECTORY_SEPARATOR . 'fixtures' . DIRECTORY_SEPARATOR . 'toy';
$tasksPath = $argv[2] ?? dirname(__DIR__, 2) . DIRECTORY_SEPARATOR . 'tests' . DIRECTORY_SEPARATOR . 'data' . DIRECTORY_SEPARATOR . 'tasks.jsonl';

$started = microtime(true);
$model = Decidora::load($bundle);
$loadMs = (microtime(true) - $started) * 1000.0;

$lines = is_file($tasksPath) ? file($tasksPath, FILE_IGNORE_NEW_LINES | FILE_SKIP_EMPTY_LINES) : [];
$picked = [];
foreach ($lines ?: [] as $line) {
    $example = json_decode($line, true);
    if (!is_array($example)) {
        continue;
    }
    $task = $example['task'] ?? '';
    if (!isset($picked[$task])) {
        $picked[$task] = $example;
    }
}
if ($picked === []) {
    $picked = [
        'choice' => [
            'state' => 'Book a table for 4 at an Italian place near the station on Friday at 7:30',
            'task' => 'choice',
            'text' => 'Which app should handle this?',
            'options' => ['calendar', 'reminders', 'music', 'weather', 'restaurants', 'messages', 'notes', 'search'],
        ],
        'noul' => [
            'state' => 'Congratulations! You won a $1000 gift card. Click here to claim now!!!',
            'task' => 'noul',
            'text' => 'This message is spam.',
            'options' => [],
        ],
        'score' => [
            'state' => 'Hi, your invoice for March is attached. Please review it by Friday.',
            'task' => 'score',
            'text' => 'How urgent is this message?',
            'options' => ['low', 'medium', 'high', 'critical'],
        ],
        'span' => [
            'state' => "Let's meet at 3:45pm in the lobby.",
            'task' => 'span',
            'text' => 'Extract the time.',
            'options' => [],
        ],
    ];
}

$results = [];
foreach (['choice', 'noul', 'score', 'span'] as $task) {
    if (!isset($picked[$task])) {
        continue;
    }
    $example = $picked[$task];
    $question = [
        'type' => $task,
        'text' => $example['text'],
        'options' => $example['options'] ?? [],
    ];
    $t0 = microtime(true);
    $answer = $model->predict((string) $example['state'], $question);
    $results[] = [
        'state' => $example['state'],
        'question' => $question,
        'ms' => round((microtime(true) - $t0) * 1000.0, 3),
        'answer' => $answer,
    ];
}

$multiState = (string) ($picked['choice']['state'] ?? $picked['span']['state']);
$multiQuestions = [];
foreach (['choice', 'noul', 'score', 'span'] as $task) {
    if (isset($picked[$task])) {
        $multiQuestions[] = [
            'type' => $task,
            'text' => $picked[$task]['text'],
            'options' => $picked[$task]['options'] ?? [],
        ];
    }
}
$t0 = microtime(true);
$multi = $model->answer($multiState, $multiQuestions);
$multiMs = (microtime(true) - $t0) * 1000.0;

echo json_encode([
    'bundle' => $bundle,
    'blas' => $model->blas() !== null,
    'load_ms' => round($loadMs, 3),
    'single' => $results,
    'multi' => [
        'state' => $multiState,
        'ms' => round($multiMs, 3),
        'answers' => $multi,
    ],
], JSON_PRETTY_PRINT | JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES), "\n";
