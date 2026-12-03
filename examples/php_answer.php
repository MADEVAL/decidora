<?php
declare(strict_types=1);

/**
 * Answer typed questions with the PHP port.
 *   php examples/php_answer.php [bundle]
 */

require_once __DIR__ . '/../ports/php/Decidora.php';

$bundle = $argv[1] ?? dirname(__DIR__) . DIRECTORY_SEPARATOR . 'fixtures' . DIRECTORY_SEPARATOR . 'toy';
$model = Decidora::load($bundle);

$answers = $model->answer('Meet at 6pm in the lobby', [
    ['type' => 'span', 'text' => 'Extract the time.', 'options' => []],
    ['type' => 'noul', 'text' => 'This is a meeting.', 'options' => []],
    [
        'type' => 'choice',
        'text' => 'Which app should handle this?',
        'options' => ['calendar', 'reminders', 'music', 'notes'],
    ],
]);

echo json_encode($answers, JSON_UNESCAPED_UNICODE | JSON_PRETTY_PRINT), PHP_EOL;
