<?php
declare(strict_types=1);

/**
 * Optional CBLAS accelerator for the Decidora PHP port.
 *
 * It calls OpenBLAS through ext-ffi. Weights are cached as C float arrays and
 * activations are packed per call. Without a BLAS library the engine keeps
 * working through its pure-PHP matmul.
 *
 * Tested with the OpenBLAS build shipped by numpy on Windows and Linux.
 */
final class DecidoraBlas
{
    private FFI $ffi;
    private string $symbol;
    /** @var array<string, FFI\CData> */
    private array $weights = [];
    /** @var array<string, FFI\CData> */
    private array $buffers = [];

    private function __construct(FFI $ffi, string $symbol)
    {
        $this->ffi = $ffi;
        $this->symbol = $symbol;
    }

    public static function find(): ?string
    {
        if (!extension_loaded('ffi')) {
            return null;
        }
        $env = getenv('DECIDORA_BLAS');
        if ($env === 'none') {
            return null;
        }
        if (is_string($env) && $env !== '' && is_file($env)) {
            return $env;
        }

        $patterns = [];
        if (PHP_OS_FAMILY === 'Windows') {
            $local = getenv('LOCALAPPDATA');
            if ($local) {
                $patterns[] = $local . '/Programs/Python/Python*/Lib/site-packages/numpy.libs/libscipy_openblas*.dll';
            }
            $venv = dirname(__DIR__, 2) . '/.venv/Lib/site-packages/numpy.libs/libscipy_openblas*.dll';
            $patterns[] = $venv;
        } else {
            $patterns = [
                '/usr/lib/*/libopenblas*.so*',
                '/usr/lib/libopenblas*.so*',
                '/usr/local/lib/libopenblas*.so*',
            ];
        }
        foreach ($patterns as $pattern) {
            foreach (glob($pattern) ?: [] as $path) {
                if (is_file($path)) {
                    return $path;
                }
            }
        }
        return null;
    }

    public static function create(?string $library = null): ?self
    {
        $library ??= self::find();
        if ($library === null) {
            return null;
        }
        $errors = [];
        foreach ([
            ['scipy_cblas_sgemm64_', 'long long'],
            ['cblas_sgemm64_', 'long long'],
            ['cblas_sgemm', 'int'],
        ] as [$symbol, $intType]) {
            try {
                $ffi = FFI::cdef(
                    "typedef $intType blasint;" .
                    "void $symbol(int Order, int TransA, int TransB," .
                    ' blasint M, blasint N, blasint K, float alpha,' .
                    ' const float *A, blasint lda, const float *B, blasint ldb,' .
                    ' float beta, float *C, blasint ldc);',
                    $library,
                );
                return new self($ffi, $symbol);
            } catch (Throwable $e) {
                $errors[] = $symbol . ': ' . $e->getMessage();
            }
        }
        throw new RuntimeException('No supported CBLAS sgemm symbol: ' . implode('; ', $errors));
    }

    /**
     * y = x @ W^T + bias, all matrices row-major.
     *
     * @param list<float> $x M x K flat
     * @param list<float> $w N x K flat
     * @param list<float>|null $bias
     * @return list<float> M x N flat
     */
    public function linear(
        array $x,
        int $m,
        int $k,
        string $name,
        array $w,
        int $n,
        ?array $bias,
    ): array {
        if (!isset($this->weights[$name])) {
            $this->weights[$name] = $this->toC($w);
        }
        $a = $this->buffer('a' . $m * $k, $m * $k);
        FFI::memcpy($a, $this->pack($x), $m * $k * 4);
        $c = $this->buffer('c' . $m * $n, $m * $n);
        $this->ffi->{$this->symbol}(
            101, 111, 112,
            $m, $n, $k,
            1.0, $a, $k, $this->weights[$name], $k,
            0.0, $c, $n,
        );
        /** @var list<float> $out */
        $out = array_values(unpack('g*', FFI::string($c, $m * $n * 4)));
        if ($bias !== null) {
            for ($i = 0; $i < $m; $i++) {
                $base = $i * $n;
                for ($j = 0; $j < $n; $j++) {
                    $out[$base + $j] += $bias[$j];
                }
            }
        }
        return $out;
    }

    /** @param list<float> $flat */
    private function toC(array $flat): FFI\CData
    {
        $count = count($flat);
        $c = $this->ffi->new('float[' . $count . ']');
        FFI::memcpy($c, $this->pack($flat), $count * 4);
        return $c;
    }

    private function buffer(string $key, int $n): FFI\CData
    {
        if (!isset($this->buffers[$key])) {
            $this->buffers[$key] = $this->ffi->new('float[' . $n . ']');
        }
        return $this->buffers[$key];
    }

    /** @param list<float> $flat */
    private function pack(array $flat): string
    {
        $s = '';
        foreach (array_chunk($flat, 8192) as $chunk) {
            $s .= pack('g*', ...$chunk);
        }
        return $s;
    }
}
