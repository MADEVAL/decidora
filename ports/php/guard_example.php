<?php
declare(strict_types=1);

/**
 * Decidora Guard PHP example.
 *
 *   php ports/php/guard_example.php models/decidora-13.8m-stage18/guard \
 *       "Выиграйте 100000 рублей" ru
 */

require_once __DIR__ . DIRECTORY_SEPARATOR . 'Guard.php';

$root = dirname(__DIR__, 2);
$bundle = $argv[1] ?? $root . DIRECTORY_SEPARATOR . 'release'
    . DIRECTORY_SEPARATOR . 'decidora-13.8m-stage18' . DIRECTORY_SEPARATOR . 'guard';
$text = $argv[2] ?? 'Congratulations! You won a $1000 gift card. Click here to claim now!!!';
$lang = $argv[3] ?? 'auto';

$guard = DecidoraGuard::load($bundle);
$result = $guard->predict($text, $lang);

echo json_encode($result, JSON_PRETTY_PRINT | JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES), "\n";
