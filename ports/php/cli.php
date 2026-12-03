<?php
declare(strict_types=1);

require_once __DIR__ . '/Decidora.php';

if ($argc < 2) {
    fwrite(STDERR, "usage: php cli.php <bundle-dir>\n");
    exit(2);
}
$model = Decidora::load($argv[1]);
while (($line = fgets(STDIN)) !== false) {
    $line = trim($line);
    if ($line === '') {
        continue;
    }
    $row = json_decode($line, true, 512, JSON_THROW_ON_ERROR);
    $answers = $model->answer((string) $row['state'], $row['questions']);
    echo json_encode($answers, JSON_UNESCAPED_UNICODE), "\n";
}
